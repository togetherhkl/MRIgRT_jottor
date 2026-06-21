from dataclasses import dataclass
from typing import Optional

import jittor as jt
from jittor import nn


def _norm3d(c: int, kind: str = "in") -> nn.Module:
    if kind == "bn":
        return nn.BatchNorm3d(c)
    if kind == "gn":
        g = 8 if c >= 8 else 1
        return nn.GroupNorm(g, c)
    return nn.InstanceNorm3d(c, affine=True)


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


class Down3D(nn.Module):
    """Stride-2 downsample + ConvBlock3D."""

    def __init__(self, in_ch: int, out_ch: int, norm: str = "in"):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            _norm3d(out_ch, norm),
            nn.SiLU(),
        )
        self.conv = ConvBlock3D(out_ch, out_ch, norm=norm)

    def execute(self, x: jt.Var) -> jt.Var:
        x = self.down(x)
        x = self.conv(x)
        return x


@dataclass
class EncoderOutput:
    """Generic output container to avoid hardcoding sizes like 96/48."""

    s1: jt.Var
    s2: jt.Var
    s4: jt.Var
    s8: jt.Var
    s16: jt.Var


class Ref3DUNetEncoder(nn.Module):
    def __init__(
        self,
        in_ch: int = 1,
        base_ch: int = 32,
        norm: str = "in",
        use_ref_seg: bool = False,
        out_align_ch: int = 256,
    ):
        super().__init__()
        self.use_ref_seg = use_ref_seg

        enc_in = in_ch + (1 if use_ref_seg else 0)

        self.stem = ConvBlock3D(enc_in, base_ch, norm=norm)
        self.down1 = Down3D(base_ch, base_ch * 2, norm=norm)
        self.down2 = Down3D(base_ch * 2, base_ch * 4, norm=norm)
        self.down3 = Down3D(base_ch * 4, base_ch * 8, norm=norm)
        self.down4 = Down3D(base_ch * 8, base_ch * 16, norm=norm)

        self.s8_proj = (
            nn.Identity()
            if base_ch * 8 == out_align_ch
            else nn.Conv3d(base_ch * 8, out_align_ch, kernel_size=1, bias=False)
        )

    def execute(self, x: jt.Var, seg: Optional[jt.Var] = None) -> EncoderOutput:
        if self.use_ref_seg:
            if seg is None:
                raise ValueError("Model initialized with use_ref_seg=True, but no segmentation provided.")
            x = jt.concat([x, seg], dim=1)

        x0 = self.stem(x)
        s1 = x0
        s2 = self.down1(x0)
        s4 = self.down2(s2)
        s8 = self.down3(s4)
        s16 = self.down4(s8)

        s8_aligned = self.s8_proj(s8)
        return EncoderOutput(s1=s1, s2=s2, s4=s4, s8=s8_aligned, s16=s16)


if __name__ == "__main__":
    B = 2
    ref = jt.randn(B, 1, 192, 192, 192)
    enc = Ref3DUNetEncoder(in_ch=1, base_ch=32, out_align_ch=256, use_ref_seg=False)
    out = enc(ref)
    print("s1 :", out.s1.shape)
    print("s2 :", out.s2.shape)
    print("s4 :", out.s4.shape)
    print("s8 :", out.s8.shape)
    print("s16:", out.s16.shape)
