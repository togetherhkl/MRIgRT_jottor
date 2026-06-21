# TemporalMambaDVF Jittor 版本


## 文件说明

- `model.py`: Jittor 版 `TemporalMambaDVF` 总模型。
- `cine_encoder.py`: 2D Cine CNN + temporal Mamba 编码器。
- `refvol_encoder.py`: 3D reference volume UNet encoder。
- `fusion_mamba.py`: 2D temporal feature 到 3D reference feature 的 scatter/broadcast/fusion 模块。
- `dev_decoder.py`: 3D UNet-like DVF decoder。
- `jittor_mamba.py`: 本地 Jittor 版 `mamba_ssm.Mamba`，按官方 Mamba block 和 `selective_scan_ref` 路径实现。
- `spatial_transformer.py`: 本地 Jittor 版 `SpatialTransformer` 和 `VecInt`。



## 运行示例

```bash
cd /root/workspace/jittor
nvcc_path='' python - <<'PY'
import jittor as jt
from cine_encoder import Cine2DCNNMambaEncoder

model = Cine2DCNNMambaEncoder(out_ch=32, mamba_layers=1)
x = jt.randn(1, 2, 1, 192, 192)
seq, fused = model(x)
print(seq.shape, fused.shape)
PY
```

