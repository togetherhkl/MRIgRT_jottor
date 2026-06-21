import math
from typing import Optional

import numpy as np

import jittor as jt
from jittor import nn


def _assign_uniform(var: jt.Var, low: float, high: float) -> None:
    var.assign(jt.rand(var.shape) * (high - low) + low)


def _softplus(x: jt.Var) -> jt.Var:
    return nn.softplus(x)


def selective_scan_ref(
    u: jt.Var,
    delta: jt.Var,
    A: jt.Var,
    B: jt.Var,
    C: jt.Var,
    D: Optional[jt.Var] = None,
    z: Optional[jt.Var] = None,
    delta_bias: Optional[jt.Var] = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
):
    """
    Jittor implementation of mamba_ssm.ops.selective_scan_interface.selective_scan_ref.

    Shapes:
      u, delta: (batch, dim, length)
      A:        (dim, d_state)
      B, C:     (batch, d_state, length) for the Mamba block used here
      D:        (dim,)
      z:        (batch, dim, length)
    """

    if delta_bias is not None:
        delta = delta + delta_bias.reshape(1, -1, 1).float()
    if delta_softplus:
        delta = _softplus(delta)

    batch, dim, length = u.shape
    d_state = A.shape[1]
    state = jt.zeros((batch, dim, d_state), dtype=u.dtype)
    ys = []

    A_b = A.unsqueeze(0)
    for i in range(length):
        delta_i = delta[:, :, i]
        u_i = u[:, :, i]

        delta_a = jt.exp(delta_i.unsqueeze(-1) * A_b)
        delta_b_u = delta_i.unsqueeze(-1) * B[:, :, i].unsqueeze(1) * u_i.unsqueeze(-1)
        state = delta_a * state + delta_b_u

        y = (state * C[:, :, i].unsqueeze(1)).sum(dim=-1)
        ys.append(y)

    out = jt.stack(ys, dim=2)
    if D is not None:
        out = out + u * D.reshape(1, -1, 1)
    if z is not None:
        out = out * nn.silu(z)

    if return_last_state:
        return out, state
    return out


class Mamba(nn.Module):
    """
    Jittor version of mamba_ssm.Mamba for full-sequence forward passes.

    This follows the public mamba_ssm Mamba block: input projection, depthwise
    causal conv, input-dependent B/C/delta projections, selective scan, and
    output projection. Fused CUDA kernels and autoregressive cache stepping are
    intentionally not required by this DVF model.
    """

    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=True,
        layer_idx=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=conv_bias,
        )
        self.activation = "silu"
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            self.dt_proj.weight.assign(jt.ones(self.dt_proj.weight.shape) * dt_init_std)
        elif dt_init == "random":
            _assign_uniform(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError(f"Unsupported dt_init={dt_init}")

        dt = np.exp(np.random.rand(self.d_inner).astype("float32") * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = np.maximum(dt, dt_init_floor)
        inv_dt = dt + np.log(-np.expm1(-dt))
        self.dt_proj.bias.assign(jt.array(inv_dt.astype("float32")))

        A = np.tile(np.arange(1, self.d_state + 1, dtype=np.float32), (self.d_inner, 1))
        self.A_log = jt.log(jt.array(A))
        self.D = jt.ones((self.d_inner,))

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

    def execute(self, hidden_states: jt.Var, inference_params=None):
        if inference_params is not None:
            raise NotImplementedError("Jittor Mamba implements the full-sequence path used by this model.")

        batch, seqlen, _ = hidden_states.shape

        xz = self.in_proj(hidden_states).permute(0, 2, 1).contiguous()
        x, z = jt.chunk(xz, 2, dim=1)

        x = self.act(self.conv1d(x)[:, :, :seqlen])

        x_dbl = self.x_proj(x.permute(0, 2, 1).contiguous().view(batch * seqlen, self.d_inner))
        dt, B, C = jt.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)

        dt = jt.matmul(dt, self.dt_proj.weight.transpose(1, 0))
        dt = dt.view(batch, seqlen, self.d_inner).permute(0, 2, 1).contiguous()
        B = B.view(batch, seqlen, self.d_state).permute(0, 2, 1).contiguous()
        C = C.view(batch, seqlen, self.d_state).permute(0, 2, 1).contiguous()

        A = -jt.exp(self.A_log.float())
        y = selective_scan_ref(
            x,
            dt,
            A,
            B,
            C,
            self.D.float(),
            z=z,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
        )
        y = y.permute(0, 2, 1).contiguous()
        out = self.out_proj(y)
        return out
