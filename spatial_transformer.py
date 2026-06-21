from typing import Sequence, Tuple

import jittor as jt
from jittor import nn


def _make_grid(size: Sequence[int]) -> jt.Var:
    vectors = [jt.arange(0, s).float32() for s in size]
    grids = jt.meshgrid(*vectors)
    grid = jt.stack(grids, dim=0).unsqueeze(0)
    return grid


class SpatialTransformer(nn.Module):
    """
    N-D dense spatial transformer for 3D volumes.

    The flow convention follows the common VoxelMorph implementation:
    flow channels are ordered as (D, H, W), then reordered to (x, y, z) for
    grid_sample.
    """

    def __init__(self, size: Tuple[int, int, int], mode: str = "bilinear"):
        super().__init__()
        self.size = tuple(size)
        self.mode = mode
        self._grid = _make_grid(self.size).stop_grad()

    def execute(self, src: jt.Var, flow: jt.Var) -> jt.Var:
        new_locs = self._grid + flow
        locs = []
        for i, dim in enumerate(self.size):
            if dim > 1:
                loc = 2.0 * (new_locs[:, i] / (dim - 1) - 0.5)
            else:
                loc = new_locs[:, i] * 0.0
            locs.append(loc)

        grid = jt.stack([locs[2], locs[1], locs[0]], dim=-1)
        return nn.grid_sample(src, grid, mode=self.mode, padding_mode="border", align_corners=True)


class VecInt(nn.Module):
    """Scaling-and-squaring vector field integration."""

    def __init__(self, inshape: Tuple[int, int, int], nsteps: int):
        super().__init__()
        assert nsteps >= 0, "nsteps must be non-negative"
        self.nsteps = nsteps
        self.scale = 1.0 / (2**nsteps)
        self.transformer = SpatialTransformer(inshape)

    def execute(self, vec: jt.Var) -> jt.Var:
        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)
        return vec
