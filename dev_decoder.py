from dataclasses import dataclass

import jittor as jt
from jittor import nn


def _norm3d(c: int, kind: str = "in") -> nn.Module:
    if kind == "bn":
        return nn.BatchNorm3d(c)
    if kind == "gn":
        g = 8 if c >= 8 else 1
        return nn.GroupNorm(g, c)
    return nn.InstanceNorm3d(c, affine=True)


def _normalized_axis(out_size: int, align_corners: bool) -> jt.Var:
    if align_corners:
        if out_size == 1:
            return jt.zeros((1,))
        return jt.linspace(-1.0, 1.0, out_size)
    return (jt.arange(out_size).float32() + 0.5) * (2.0 / out_size) - 1.0


class UpsampleTrilinear3D(nn.Module):
    """PyTorch-compatible 5D trilinear upsampling through Jittor grid_sample."""

    def __init__(self, scale_factor: int = 2, align_corners: bool = False):
        super().__init__()
        self.scale_factor = scale_factor
        self.align_corners = align_corners

    def execute(self, x: jt.Var) -> jt.Var:
        B, _, D, H, W = x.shape
        out_d = int(D * self.scale_factor)
        out_h = int(H * self.scale_factor)
        out_w = int(W * self.scale_factor)

        z = _normalized_axis(out_d, self.align_corners)
        y = _normalized_axis(out_h, self.align_corners)
        x_axis = _normalized_axis(out_w, self.align_corners)
        zz, yy, xx = jt.meshgrid(z, y, x_axis)
        grid = jt.stack([xx, yy, zz], dim=-1).unsqueeze(0)
        grid = grid.expand(B, out_d, out_h, out_w, 3)
        return nn.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=self.align_corners)


class ConvBlock3D(nn.Module):
    """(Conv3d -> Norm -> Act) * 2"""

    def __init__(self, in_ch: int, out_ch: int, norm: str = "in"):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            _norm3d(out_ch, norm),
            nn.SiLU(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            _norm3d(out_ch, norm),
            nn.SiLU(),
        )

    def execute(self, x: jt.Var) -> jt.Var:
        return self.block(x)


class Up3D(nn.Module):
    """
    Upsample x by factor 2, concat skip, then ConvBlock.
    Uses trilinear upsample + 1x1 conv to match channels.
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, norm: str = "in"):
        super().__init__()
        self.up = UpsampleTrilinear3D(scale_factor=2, align_corners=False)
        self.reduce = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        self.conv = ConvBlock3D(out_ch + skip_ch, out_ch, norm=norm)

    def execute(self, x: jt.Var, skip: jt.Var) -> jt.Var:
        x = self.up(x)
        x = self.reduce(x)

        if x.shape[-3:] != skip.shape[-3:]:
            dx = (x.shape[-3] - skip.shape[-3]) // 2
            dy = (x.shape[-2] - skip.shape[-2]) // 2
            dz = (x.shape[-1] - skip.shape[-1]) // 2
            x = x[:, :, dx : dx + skip.shape[-3], dy : dy + skip.shape[-2], dz : dz + skip.shape[-1]]

        x = jt.concat([x, skip], dim=1)
        return self.conv(x)


@dataclass
class Ref3DEncoder:
    s1: jt.Var
    s2: jt.Var
    s4: jt.Var
    s8: jt.Var
    s16: jt.Var


class DVFDecoder(nn.Module):
    """
    UNet-like decoder with skip connections, output DVF (B,3,192,192,192).
    """

    def __init__(
        self,
        norm: str = "in",
        temporal_ch: int = 256,
        dvf_ch: int = 3,
        base_ch: int = 32,
    ):
        super().__init__()

        self.skip24_fuse = nn.Sequential(
            nn.Conv3d(256 + temporal_ch, 256, kernel_size=1, bias=False),
            _norm3d(256, norm),
            nn.SiLU(),
        )

        self.up16_to_8 = Up3D(in_ch=512, skip_ch=256, out_ch=256, norm=norm)
        self.up8_to_4 = Up3D(in_ch=256, skip_ch=128, out_ch=128, norm=norm)
        self.up4_to_2 = Up3D(in_ch=128, skip_ch=64, out_ch=64, norm=norm)
        self.up2_to_1 = Up3D(in_ch=64, skip_ch=base_ch, out_ch=32, norm=norm)

        self.head = nn.Conv3d(32, dvf_ch, kernel_size=3, padding=1, bias=True)
        self.head.weight.assign(jt.zeros_like(self.head.weight))
        self.head.bias.assign(jt.zeros_like(self.head.bias))

    def execute(self, ref_feats: Ref3DEncoder, temporal_24: jt.Var) -> jt.Var:
        assert temporal_24.shape[-3:] == (24, 24, 24), f"temporal_24 must be 24^3, got {temporal_24.shape}"

        skip24 = jt.concat([ref_feats.s8, temporal_24], dim=1)
        skip24 = self.skip24_fuse(skip24)

        x = self.up16_to_8(ref_feats.s16, skip24)
        x = self.up8_to_4(x, ref_feats.s4)
        x = self.up4_to_2(x, ref_feats.s2)
        x = self.up2_to_1(x, ref_feats.s1)

        dvf = self.head(x)
        return dvf


if __name__ == "__main__":
    B = 1

    ref_feats = Ref3DEncoder(
        s1=jt.randn(B, 32, 192, 192, 192),
        s2=jt.randn(B, 64, 96, 96, 96),
        s4=jt.randn(B, 128, 48, 48, 48),
        s8=jt.randn(B, 256, 24, 24, 24),
        s16=jt.randn(B, 512, 12, 12, 12),
    )
    temporal_24 = jt.randn(B, 256, 24, 24, 24)

    model = DVFDecoder(norm="in", temporal_ch=256, dvf_ch=3, base_ch=32)

    dvf = model(ref_feats, temporal_24)
    print("dvf:", dvf.shape)
