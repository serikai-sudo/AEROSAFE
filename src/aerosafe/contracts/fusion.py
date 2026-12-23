"""U9: hot zones of a thermal frame in part coordinates and their fusion with ultrasound.

The thermal camera sees the surface only and resolves no depth: a zone has an x position
on the part and no depth, and the channels are compared along x only. Temperatures are
excesses over the air (``*_delta_c``), never absolute values.
"""

from pydantic import Field

from aerosafe.contracts.base import ABSOLUTE_ZERO_C, Contract
from aerosafe.contracts.thermal import ThermalFrame, ThermalResult


class ThermalZone(Contract):
    """Connected hot region of a frame: pixel box, excess over the air, centre x on the part.

    ``x_mm`` is the delta-weighted centroid column mapped through ``ThermalSettings``.
    ``max_temp_c`` is kept only to fill ``HotZone`` of the existing contract; comparisons
    use ``max_delta_c``.
    """

    row_px: int = Field(ge=0)
    col_px: int = Field(ge=0)
    height_px: int = Field(ge=1)
    width_px: int = Field(ge=1)
    n_px: int = Field(ge=1)
    max_delta_c: float
    max_temp_c: float = Field(gt=ABSOLUTE_ZERO_C)
    x_mm: float


class DefectThermalCheck(Contract):
    """Whether a hot zone lies within ``agree_radius_mm`` of the defect along x.

    ``nearest_zone_mm`` is the x distance to the nearest zone, ``None`` without zones.
    """

    defect_id: str = Field(min_length=1)
    confirmed: bool
    nearest_zone_mm: float | None = Field(default=None, ge=0.0)


class ThermalFusion(Contract):
    """Fusion of one thermal frame with one ultrasonic detection.

    ``result.channels_agree`` follows ``platform.thermal.fuse_channels``; ``checks`` has one
    entry per defect of the detection, in its order. ``scale_mm_per_px`` and
    ``offset_x_mm`` are the camera mapping the zone positions were computed with.
    """

    result: ThermalResult
    zones: list[ThermalZone]
    checks: list[DefectThermalCheck]
    scale_mm_per_px: float = Field(gt=0.0)
    offset_x_mm: float
    agree_radius_mm: float = Field(gt=0.0)


class StoredThermal(Contract):
    """Thermal data of one stored scan: the frame and its fusion with the detection."""

    frame: ThermalFrame
    fusion: ThermalFusion
