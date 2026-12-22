"""Reconstructed TFM slice through the part."""

import numpy as np
from pydantic import Field, model_validator

from aerosafe.contracts.base import Contract, Float32Array2D, Float64Array1D


class SliceImage(Contract):
    """TFM amplitude map of one cross-section.

    ``amplitudes[iz, ix]`` is the amplitude at depth ``z_grid_mm[iz]`` and lateral
    position ``x_grid_mm[ix]``. ``position_index`` is the array position along the
    scan path, used to stitch neighbouring slices.
    """

    amplitudes: Float32Array2D
    x_grid_mm: Float64Array1D
    z_grid_mm: Float64Array1D
    position_index: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_grid(self) -> "SliceImage":
        expected_shape = (self.z_grid_mm.size, self.x_grid_mm.size)
        if self.amplitudes.shape != expected_shape:
            raise ValueError(
                f"amplitudes shape {self.amplitudes.shape} does not match "
                f"(len(z_grid_mm), len(x_grid_mm)) = {expected_shape}"
            )
        for name, grid_mm in (("x_grid_mm", self.x_grid_mm), ("z_grid_mm", self.z_grid_mm)):
            if grid_mm.size > 1 and not np.all(np.diff(grid_mm) > 0):
                raise ValueError(f"{name} must be strictly increasing")
        return self
