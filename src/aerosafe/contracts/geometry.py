"""Geometry of the linear piezoelectric array."""

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from aerosafe.contracts.base import Contract


class ArrayGeometry(Contract):
    """Linear array of ``n_elements`` point elements spaced by ``pitch_mm``.

    Coordinates: x along the array, centred on zero; z points down into the metal.
    All elements lie on the surface, z = 0.
    """

    n_elements: int = Field(ge=1)
    pitch_mm: float = Field(gt=0.0)

    @property
    def element_x_mm(self) -> NDArray[np.float64]:
        """Read-only x coordinates of element centres, e.g. 4 x 5 mm: -7.5, -2.5, 2.5, 7.5."""
        offsets = np.arange(self.n_elements, dtype=np.float64) - (self.n_elements - 1) / 2.0
        element_x_mm = offsets * self.pitch_mm
        element_x_mm.setflags(write=False)
        return element_x_mm
