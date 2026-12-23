"""Simulated thermal camera (U9): synthetic frames until the real MLX90640 arrives.

The real camera will replace this driver behind the same ``ThermalCamera`` interface.
Every frame produced here is synthetic.
"""

import logging
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np

from aerosafe.config import ThermalSettings
from aerosafe.contracts.thermal import ThermalFrame
from aerosafe.hal.base import ThermalCamera

logger = logging.getLogger(__name__)

SPOT_SIGMA_PX = 2.0


class SimThermalCamera(ThermalCamera):
    """Synthetic frame: air temperature plus noise, one Gaussian bump per hot spot.

    ``hot_spots`` are ``(x_mm, delta_c)`` pairs: the bump of height ``delta_c`` over the air
    has a sigma of 2 px and sits at the column of ``x_mm`` (``ThermalSettings.x_mm_to_col``)
    on the middle row. The surface has no depth, so the spot has none either. Frames are
    deterministic for a given ``seed``: the same seed gives the same noise.
    """

    def __init__(
        self,
        settings: ThermalSettings,
        *,
        hot_spots: Sequence[tuple[float, float]] = (),
        ambient_temp_c: float = 22.0,
        noise_std_c: float = 0.1,
        seed: int = 0,
    ) -> None:
        if noise_std_c < 0.0:
            raise ValueError(f"noise_std_c must not be negative, got {noise_std_c}")
        self.settings = settings
        self.hot_spots = [(float(x_mm), float(delta_c)) for x_mm, delta_c in hot_spots]
        self.ambient_temp_c = ambient_temp_c
        self.noise_std_c = noise_std_c
        self.seed = seed

    def capture_frame(self) -> ThermalFrame:
        height_px = self.settings.frame_height_px
        width_px = self.settings.frame_width_px
        rng = np.random.default_rng(self.seed)
        temps_c = self.ambient_temp_c + rng.normal(0.0, self.noise_std_c, (height_px, width_px))
        rows, cols = np.mgrid[0:height_px, 0:width_px].astype(np.float64)
        centre_row = (height_px - 1) / 2.0
        for x_mm, delta_c in self.hot_spots:
            centre_col = self.settings.x_mm_to_col(x_mm)
            distance2 = (cols - centre_col) ** 2 + (rows - centre_row) ** 2
            temps_c += delta_c * np.exp(-distance2 / (2.0 * SPOT_SIGMA_PX**2))
        logger.debug("simulated thermal frame, %d hot spots", len(self.hot_spots))
        return ThermalFrame(
            temps_c=temps_c.astype(np.float32),
            captured_at=datetime.now(UTC),
            ambient_temp_c=self.ambient_temp_c,
        )
