"""Ultrasound calibration result (stage U3)."""

from pydantic import AwareDatetime, Field

from aerosafe.contracts.base import Contract


class CalibrationParams(Contract):
    """Parameters measured on a reference block, applied to every later scan.

    ``repeatability_cv`` is the coefficient of variation of repeated measurements;
    ``None`` until it has been measured. ``source`` names the reference block and the
    conditions (temperature, couplant, operator).
    """

    sound_speed_m_s: float = Field(gt=0.0)
    electronics_delay_s: float = Field(ge=0.0)
    detection_threshold: float = Field(gt=0.0)
    repeatability_cv: float | None = Field(default=None, ge=0.0)
    calibrated_at: AwareDatetime
    source: str = Field(min_length=1)
