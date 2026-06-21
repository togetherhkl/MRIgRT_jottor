from typing import Literal

import jittor as jt
from jittor import nn

try:
    from .jittor_mamba import Mamba
except ImportError:
    from jittor_mamba import Mamba


def _norm3d(c: int, kind: str = "in") -> nn.Module:
    if kind == "bn":
        return nn.BatchNorm3d(c)
    if kind == "gn":
        g = 8 if c >= 8 else 1
        return nn.GroupNorm(g, c)
    return nn.InstanceNorm3d(c, affine=True)


class SpatialMambaBlock(nn.Module):
    """
    Run Mamba scanning along one 3D axis.
    Input (B, C, D, H, W) -> (K, L, C) -> Mamba -> reshape back.
    """

    def __init__(
        self,
        dim: int,
        scan_axis: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.dim = dim
        self.scan_axis = scan_axis

        self.norm = nn.LayerNorm(dim)
        self.mamba_fwd = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.proj = nn.Linear(dim * 2, dim)

    def execute(self, x: jt.Var) -> jt.Var:
        B, C, D, H, W = x.shape
        identity = x

        if self.scan_axis == 2:
            x_perm = x.permute(0, 3, 4, 2, 1).contiguous()
            L = D
            K = B * H * W
        elif self.scan_axis == 3:
            x_perm = x.permute(0, 2, 4, 3, 1).contiguous()
            L = H
            K = B * D * W
        elif self.scan_axis == 4:
            x_perm = x.permute(0, 2, 3, 4, 1).contiguous()
            L = W
            K = B * D * H
        else:
            raise ValueError("scan_axis must be 2(D), 3(H), or 4(W)")

        x_in = x_perm.view(K, L, C)
        x_in = self.norm(x_in)

        out_fwd = self.mamba_fwd(x_in)
        out_bwd = self.mamba_bwd(jt.flip(x_in, [1]))
        out_bwd = jt.flip(out_bwd, [1])

        out = jt.concat([out_fwd, out_bwd], dim=-1)
        out = self.proj(out)

        if self.scan_axis == 2:
            out = out.view(B, H, W, D, C).permute(0, 4, 3, 1, 2)
        elif self.scan_axis == 3:
            out = out.view(B, D, W, H, C).permute(0, 4, 1, 3, 2)
        elif self.scan_axis == 4:
            out = out.view(B, D, H, W, C).permute(0, 4, 1, 2, 3)

        return identity + out


class CrossScanMambaFusion(nn.Module):
    """
    Cross-scan Mamba fusion over ref + broadcasted coronal/sagittal features.
    """

    def __init__(self, c: int = 256, norm: str = "in", use_planes: str = "both"):
        super().__init__()
        self.use_planes = use_planes

        if use_planes == "both":
            in_ch = 3 * c
        elif use_planes in ["coronal", "sagittal"]:
            in_ch = 2 * c
        else:
            raise ValueError(f"Unknown use_planes: {use_planes}")

        self.in_proj = nn.Sequential(
            nn.Conv3d(in_ch, c, kernel_size=1, bias=False),
            _norm3d(c, norm),
            nn.SiLU(),
        )

        self.scan_d = SpatialMambaBlock(dim=c, scan_axis=2)
        self.scan_h = SpatialMambaBlock(dim=c, scan_axis=3)
        self.scan_w = SpatialMambaBlock(dim=c, scan_axis=4)

        self.out_proj = nn.Sequential(
            nn.Conv3d(c, c, kernel_size=3, padding=1, bias=False),
            _norm3d(c, norm),
            nn.SiLU(),
        )

    def execute(self, ref_s8, g_cor, g_sag, m_cor=None, m_sag=None):
        if self.use_planes == "both":
            x = jt.concat([ref_s8, g_cor, g_sag], dim=1)
        elif self.use_planes == "coronal":
            x = jt.concat([ref_s8, g_cor], dim=1)
        elif self.use_planes == "sagittal":
            x = jt.concat([ref_s8, g_sag], dim=1)
        else:
            raise ValueError(f"Unknown use_planes: {self.use_planes}")

        x = self.in_proj(x)
        x = self.scan_d(x)
        x = self.scan_h(x)
        x = self.scan_w(x)
        return self.out_proj(x)


class PlaneScatterTo24(nn.Module):
    def __init__(self, grid: int = 24, thickness: int = 1, full_fill: bool = False):
        super().__init__()
        self.G = grid
        self.thickness = thickness
        self.full_fill = full_fill

    def _idx24_band(self, idx24: jt.Var) -> jt.Var:
        idx24 = idx24.clamp(0, self.G - 1)
        if self.thickness <= 0:
            return idx24[:, None]
        offsets = jt.arange(-self.thickness, self.thickness + 1).int64()
        band = idx24[:, None] + offsets[None, :]
        return band.clamp(0, self.G - 1)

    def execute(
        self,
        f_cor2d: jt.Var,
        f_sag2d: jt.Var,
        sagittal_idx: jt.Var,
        coronal_idx: jt.Var,
        down: int = 8,
    ):
        B, C, H, W = f_cor2d.shape
        assert (H, W) == (self.G, self.G), f"Expect {self.G}x{self.G}, got {(H, W)}"

        if self.full_fill:
            g_cor = f_cor2d.unsqueeze(3).expand(-1, -1, -1, self.G, -1)
            g_sag = f_sag2d.unsqueeze(4).expand(-1, -1, -1, -1, self.G)
            return g_cor, g_sag, None, None

        x24 = (sagittal_idx // down).int64()
        y24 = (coronal_idx // down).int64()
        x_band = self._idx24_band(x24)
        y_band = self._idx24_band(y24)

        g_cor = jt.zeros((B, C, self.G, self.G, self.G), dtype=f_cor2d.dtype)
        g_sag = jt.zeros((B, C, self.G, self.G, self.G), dtype=f_sag2d.dtype)
        m_cor = jt.zeros((B, 1, self.G, self.G, self.G), dtype=f_cor2d.dtype)
        m_sag = jt.zeros((B, 1, self.G, self.G, self.G), dtype=f_sag2d.dtype)

        band_width = x_band.shape[1]
        for b in range(B):
            for j in range(band_width):
                yi = int(y_band[b, j].item())
                g_cor[b, :, :, yi, :] = f_cor2d[b]
                m_cor[b, :, :, yi, :] = 1.0

        for b in range(B):
            for j in range(band_width):
                xi = int(x_band[b, j].item())
                g_sag[b, :, :, :, xi] = f_sag2d[b]
                m_sag[b, :, :, :, xi] = 1.0

        return g_cor, g_sag, m_cor, m_sag


class Fuse3DConcatConv(nn.Module):
    def __init__(self, c: int = 256, norm: str = "in", use_planes: str = "both", use_mask: bool = True):
        super().__init__()
        self.use_planes = use_planes
        self.use_mask = use_mask
        mask_ch = 1 if use_mask else 0
        if use_planes == "both":
            in_ch = c + (c + mask_ch) + (c + mask_ch)
        else:
            in_ch = c + (c + mask_ch)
        self.fuse = nn.Sequential(
            nn.Conv3d(in_ch, 2 * c, kernel_size=3, padding=1, bias=False),
            _norm3d(2 * c, norm),
            nn.SiLU(),
            nn.Conv3d(2 * c, c, kernel_size=3, padding=1, bias=False),
            _norm3d(c, norm),
            nn.SiLU(),
        )

    def execute(self, ref_s8, g_cor, g_sag, m_cor=None, m_sag=None):
        if self.use_planes == "both":
            feats = [ref_s8, g_cor]
            if self.use_mask:
                feats.append(m_cor)
            feats.append(g_sag)
            if self.use_mask:
                feats.append(m_sag)
            x = jt.concat(feats, dim=1)
        elif self.use_planes == "coronal":
            feats = [ref_s8, g_cor]
            if self.use_mask:
                feats.append(m_cor)
            x = jt.concat(feats, dim=1)
        elif self.use_planes == "sagittal":
            feats = [ref_s8, g_sag]
            if self.use_mask:
                feats.append(m_sag)
            x = jt.concat(feats, dim=1)
        else:
            raise ValueError(f"Unknown use_planes: {self.use_planes}")
        return self.fuse(x)


class Fuse3DGated(nn.Module):
    def __init__(self, c: int = 256, norm: str = "in", use_mask: bool = True):
        super().__init__()
        self.use_mask = use_mask
        mask_ch = 1 if use_mask else 0
        in_ch_gate = c + (c + mask_ch) + (c + mask_ch)
        self.gate_net = nn.Sequential(
            nn.Conv3d(in_ch_gate, c, kernel_size=1, bias=False),
            _norm3d(c, norm),
            nn.SiLU(),
            nn.Conv3d(c, 2, kernel_size=1, bias=True),
        )
        self.post = nn.Sequential(
            nn.Conv3d(c, c, kernel_size=3, padding=1, bias=False),
            _norm3d(c, norm),
            nn.SiLU(),
        )

    def execute(self, ref_s8, g_cor, g_sag, m_cor=None, m_sag=None):
        feats = [ref_s8, g_cor]
        if self.use_mask:
            feats.append(m_cor)
        feats.append(g_sag)
        if self.use_mask:
            feats.append(m_sag)
        x_for_gate = jt.concat(feats, dim=1)
        gates = jt.sigmoid(self.gate_net(x_for_gate))
        w_cor = gates[:, 0:1]
        w_sag = gates[:, 1:2]
        fused = ref_s8 + w_cor * g_cor + w_sag * g_sag
        return self.post(fused)


class Fuse2DTemporalWithRef3D(nn.Module):
    def __init__(
        self,
        c: int = 256,
        grid: int = 24,
        thickness: int = 1,
        norm: str = "in",
        fusion: Literal["concat", "gated", "mamba_cross_scan"] = "gated",
        use_planes: Literal["both", "coronal", "sagittal"] = "both",
        full_fill: bool = False,
    ):
        super().__init__()
        self.use_planes = use_planes
        self.fusion_mode = fusion

        if fusion == "mamba_cross_scan":
            full_fill = True

        use_mask = not full_fill
        self.scatter = PlaneScatterTo24(grid=grid, thickness=thickness, full_fill=full_fill)

        if fusion == "concat":
            self.fuser = Fuse3DConcatConv(c=c, norm=norm, use_planes=use_planes, use_mask=use_mask)
        elif fusion == "gated":
            if use_planes != "both":
                raise ValueError("Gated fusion only supports use_planes='both'")
            self.fuser = Fuse3DGated(c=c, norm=norm, use_mask=use_mask)
        elif fusion == "mamba_cross_scan":
            self.fuser = CrossScanMambaFusion(c=c, norm=norm)
        else:
            raise ValueError(f"Unknown fusion mode: {fusion}")

    def execute(
        self,
        ref_s8: jt.Var,
        f_cor2d: jt.Var,
        f_sag2d: jt.Var,
        sagittal_idx: jt.Var,
        coronal_idx: jt.Var,
        down: int = 8,
    ) -> jt.Var:
        g_cor, g_sag, m_cor, m_sag = self.scatter(f_cor2d, f_sag2d, sagittal_idx, coronal_idx, down=down)
        fused = self.fuser(ref_s8, g_cor, g_sag, m_cor, m_sag)
        return fused


if __name__ == "__main__":
    B = 2
    c = 256

    ref_s8 = jt.randn(B, c, 24, 24, 24)
    f_cor2d = jt.randn(B, c, 24, 24)
    f_sag2d = jt.randn(B, c, 24, 24)
    sagittal_idx = jt.randint(0, 100, (B,))
    coronal_idx = jt.randint(0, 100, (B,))

    model = Fuse2DTemporalWithRef3D(c=c, grid=24, thickness=1, norm="in", fusion="gated")
    fused = model(ref_s8, f_cor2d, f_sag2d, sagittal_idx, coronal_idx, down=8)
    print("fused:", fused.shape)
