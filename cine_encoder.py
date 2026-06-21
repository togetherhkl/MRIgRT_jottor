from typing import Literal, Tuple

import jittor as jt
from jittor import nn

try:
    from .jittor_mamba import Mamba
except ImportError:
    from jittor_mamba import Mamba


class ConvBlock(nn.Module):
    """
    Conv(3x3)-BN-ReLU-Conv(3x3)-BN-ReLU then MaxPool2d(2).
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.down = nn.MaxPool2d(2)

    def execute(self, x: jt.Var) -> jt.Var:
        x = self.block(x)
        x = self.down(x)
        return x


class FrameCNN2D(nn.Module):
    """
    Per-frame 2D CNN feature extractor.

    Input : (B*T, 1, 192, 192)
    Output: (B*T, C, H', W')
    """

    def __init__(
        self,
        in_ch: int = 1,
        channels: Tuple[int, ...] = (32, 64, 128),
        out_ch: int = 256,
    ):
        super().__init__()
        assert len(channels) >= 1

        blocks = []
        prev = in_ch
        for ch in channels:
            blocks.append(ConvBlock(prev, ch))
            prev = ch
        self.encoder = nn.Sequential(*blocks)

        self.proj = nn.Identity() if prev == out_ch else nn.Conv2d(prev, out_ch, kernel_size=1, bias=False)

    def execute(self, x: jt.Var) -> jt.Var:
        x = self.encoder(x)
        x = self.proj(x)
        return x


class TemporalMambaBlock(nn.Module):
    """
    Temporal modeling along T for each spatial location.

    Input : (B, T, C, H, W)
    Output: (B, T, C, H, W)
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.bidirectional = bidirectional

        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.mamba_fwd = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = (
            Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
            if bidirectional
            else None
        )

    def execute(self, x: jt.Var) -> jt.Var:
        B, T, C, H, W = x.shape
        assert C == self.dim

        res = x

        xt = x.permute(0, 3, 4, 1, 2).contiguous().view(B * H * W, T, C)
        xt = self.norm(xt)

        y_fwd = self.mamba_fwd(xt)

        if self.bidirectional:
            y_bwd = self.mamba_bwd(jt.flip(xt, [1]))
            y_bwd = jt.flip(y_bwd, [1])
            y = 0.5 * (y_fwd + y_bwd)
        else:
            y = y_fwd

        y = self.drop(y)
        y = y.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).contiguous()

        return res + y


class Cine2DCNNMambaEncoder(nn.Module):
    """
    Full module: 2D CNN per frame + Temporal Mamba.

    Input : (B, T, 1, 192, 192)
    Output:
      seq_feat: (B, T, C, H', W')
      fused   : (B, C, H', W')  (last or mean)
    """

    def __init__(
        self,
        in_ch: int = 1,
        channels: Tuple[int, ...] = (32, 64, 128),
        out_ch: int = 256,
        mamba_layers: int = 3,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.0,
        fuse: Literal["last", "mean"] = "mean",
    ):
        super().__init__()
        self.fuse = fuse

        self.cnn = FrameCNN2D(in_ch=in_ch, channels=channels, out_ch=out_ch)
        self.temporal = nn.Sequential(
            *[
                TemporalMambaBlock(
                    dim=out_ch,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dropout=dropout,
                    bidirectional=bidirectional,
                )
                for _ in range(mamba_layers)
            ]
        )

    def execute(self, x: jt.Var):
        B, T, C, H, W = x.shape
        assert C == 1, f"Expected (B,T,1,H,W), got channel={C}"

        x_bt = x.view(B * T, C, H, W)
        f_bt = self.cnn(x_bt)
        _, C2, H2, W2 = f_bt.shape

        f = f_bt.view(B, T, C2, H2, W2)
        f = self.temporal(f)

        if self.fuse == "last":
            fused = f[:, -1]
        elif self.fuse == "mean":
            fused = f.mean(dim=1)
        else:
            raise ValueError(f"Unknown fuse={self.fuse}")

        return f, fused


if __name__ == "__main__":
    jt.set_global_seed(0)
    B, T = 2, 10
    x = jt.randn(B, T, 1, 192, 192)

    model = Cine2DCNNMambaEncoder(
        channels=(32, 64, 128),
        out_ch=256,
        mamba_layers=3,
        bidirectional=True,
        fuse="mean",
    )

    seq, fused = model(x)
    print("seq  :", seq.shape)
    print("fused:", fused.shape)
