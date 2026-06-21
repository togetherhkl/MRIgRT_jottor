"""
TemporalMambaDVF: fuse a 3D reference volume and 2D temporal Cine sequences
to predict a dense displacement vector field.

Inputs:
  - ref_vol:      (B, 1, 192, 192, 192)
  - coronals:     (B, T, 1, 192, 192)
  - sagittals:    (B, T, 1, 192, 192)
  - sagittal_idx: (B,)
  - coronal_idx:  (B,)

Outputs:
  - dvf:          (B, 3, 192, 192, 192)
  - velocity:     (B, 3, 192, 192, 192)
"""

from dataclasses import dataclass
from typing import Optional

import jittor as jt
from jittor import nn

try:
    from .cine_encoder import Cine2DCNNMambaEncoder
    from .dev_decoder import DVFDecoder, Ref3DEncoder
    from .fusion_mamba import Fuse2DTemporalWithRef3D
    from .refvol_encoder import EncoderOutput, Ref3DUNetEncoder
    from .spatial_transformer import VecInt
except ImportError:
    from cine_encoder import Cine2DCNNMambaEncoder
    from dev_decoder import DVFDecoder, Ref3DEncoder
    from fusion_mamba import Fuse2DTemporalWithRef3D
    from refvol_encoder import EncoderOutput, Ref3DUNetEncoder
    from spatial_transformer import VecInt


@dataclass
class ModelOutput:
    """Model output container."""

    dvf: jt.Var
    cor_seq: Optional[jt.Var] = None
    sag_seq: Optional[jt.Var] = None
    cor_fused: Optional[jt.Var] = None
    sag_fused: Optional[jt.Var] = None


class TemporalMambaDVF(nn.Module):
    """
    Complete temporal Mamba DVF model.

    Architecture:
      1. Ref3DUNetEncoder: 3D reference volume -> multiscale features
      2. Cine2DCNNMambaEncoder x 2: 2D temporal features
      3. Fuse2DTemporalWithRef3D: lift/fuse 2D temporal features with 3D ref
      4. DVFDecoder: UNet decoder predicts velocity
      5. VecInt: scaling-and-squaring integration predicts smooth DVF
    """

    def __init__(
        self,
        refvol_encoder: nn.Module,
        cine_encoder: nn.Module,
        fusion: nn.Module,
        dvf_decoder: nn.Module,
        integration_layer: Optional[nn.Module] = None,
        share_cine_encoder: bool = False,
    ):
        super().__init__()

        self.model_name_temporal_mamba = "temporal_mamba_v1"
        self.share_cine_encoder = share_cine_encoder

        self.ref_encoder = refvol_encoder
        self.cor_encoder = cine_encoder
        if share_cine_encoder:
            self.sag_encoder = self.cor_encoder
        else:
            self.sag_encoder = cine_encoder
        self.fusion = fusion
        self.decoder = dvf_decoder
        self.integration_layer = integration_layer or VecInt(inshape=(192, 192, 192), nsteps=7)

    def execute(
        self,
        ref_vol: jt.Var,
        coronals: jt.Var,
        sagittals: jt.Var,
        sagittal_idx: jt.Var,
        coronal_idx: jt.Var,
        ref_seg: Optional[jt.Var] = None,
        return_intermediates: bool = False,
    ):
        ref_feats: EncoderOutput = self.ref_encoder(ref_vol, seg=ref_seg)

        ref_feats_for_decoder = Ref3DEncoder(
            s1=ref_feats.s1,
            s2=ref_feats.s2,
            s4=ref_feats.s4,
            s8=ref_feats.s8,
            s16=ref_feats.s16,
        )

        cor_seq, cor_fused = self.cor_encoder(coronals)
        sag_seq, sag_fused = self.sag_encoder(sagittals)

        fused_24 = self.fusion(
            ref_s8=ref_feats.s8,
            f_cor2d=cor_fused,
            f_sag2d=sag_fused,
            sagittal_idx=sagittal_idx,
            coronal_idx=coronal_idx,
            down=8,
        )

        velocity = self.decoder(ref_feats_for_decoder, fused_24)
        dvf = self.integration_layer(velocity)

        return dvf, velocity


if __name__ == "__main__":
    jt.set_global_seed(42)

    B, T = 2, 10
    ref_vol = jt.randn(B, 1, 192, 192, 192)
    coronals = jt.randn(B, T, 1, 192, 192)
    sagittals = jt.randn(B, T, 1, 192, 192)
    x_idx_192 = jt.randint(0, 192, (B,))
    y_idx_192 = jt.randint(0, 192, (B,))

    refvol_encoder = Ref3DUNetEncoder(in_ch=1, base_ch=32, norm="in", use_ref_seg=False, out_align_ch=256)
    cine_encoder = Cine2DCNNMambaEncoder(
        in_ch=1,
        channels=(32, 64, 128),
        out_ch=256,
        mamba_layers=3,
        d_state=16,
        d_conv=4,
        expand=2,
        bidirectional=True,
        dropout=0.0,
        fuse="mean",
    )
    fusion = Fuse2DTemporalWithRef3D(c=256, grid=24, thickness=1, norm="in", fusion="gated")
    dvf_decoder = DVFDecoder(norm="in", temporal_ch=256, dvf_ch=3, base_ch=32)

    model = TemporalMambaDVF(
        refvol_encoder=refvol_encoder,
        cine_encoder=cine_encoder,
        fusion=fusion,
        dvf_decoder=dvf_decoder,
        share_cine_encoder=False,
    )

    output = model(
        ref_vol=ref_vol,
        coronals=coronals,
        sagittals=sagittals,
        sagittal_idx=x_idx_192,
        coronal_idx=y_idx_192,
        return_intermediates=True,
    )

    print(f"DVF shape: {output[0].shape}")
    print(f"Velocity shape: {output[1].shape}")
