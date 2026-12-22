"""Thermal camera channel: raw frames and analysis results."""

from pydantic import AwareDatetime, Field

from aerosafe.contracts.base import ABSOLUTE_ZERO_C, Contract, Float32Array2D


class ThermalFrame(Contract):
    """Temperature map in degrees Celsius, ``temps_c[row, col]`` in sensor pixels."""

    temps_c: Float32Array2D
    captured_at: AwareDatetime
    ambient_temp_c: float | None = Field(default=None, gt=ABSOLUTE_ZERO_C)


class HotZone(Contract):
    """Axis-aligned pixel bounding box of an anomalous thermal region."""

    row_px: int = Field(ge=0)
    col_px: int = Field(ge=0)
    height_px: int = Field(ge=1)
    width_px: int = Field(ge=1)
    max_temp_c: float = Field(gt=ABSOLUTE_ZERO_C)


class ThermalResult(Contract):
    """Thermal analysis; ``channels_agree`` is True when it confirms the ultrasonic finding."""

    hot_zones: list[HotZone]
    overlay_path: str | None = None
    channels_agree: bool
