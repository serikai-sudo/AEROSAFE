"""Runtime settings, overridable via environment variables with the AEROSAFE_ prefix."""

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global AEROSAFE configuration.

    Example override: ``AEROSAFE_SOUND_SPEED_M_S=6420 pytest``.
    """

    model_config = SettingsConfigDict(env_prefix="AEROSAFE_", frozen=True)

    data_dir: Path = Path("data")
    db_path: Path = Path("data/aerosafe.db")
    piezo_center_freq_hz: float = Field(default=1.7e6, gt=0.0)
    sound_speed_m_s: float = Field(
        default=6320.0,
        gt=0.0,
        description="Longitudinal speed of sound, default for aluminium alloys.",
    )

    bandpass_low_frac: float = Field(
        default=0.5, gt=0.0, description="Lower band edge as a fraction of the centre frequency."
    )
    bandpass_high_frac: float = Field(
        default=1.5, gt=0.0, description="Upper band edge as a fraction of the centre frequency."
    )
    bandpass_order: int = Field(default=4, ge=1)
    tgc_enabled: bool = True
    tgc_reference_leg_mm: float = Field(
        default=5.0,
        gt=0.0,
        description="One-way depth with unit TGC gain; equals REFERENCE_PATH_MM / 2 of the "
        "synthetic generator.",
    )

    @model_validator(mode="after")
    def _check_band(self) -> "Settings":
        if self.bandpass_low_frac >= self.bandpass_high_frac:
            raise ValueError("bandpass_low_frac must be below bandpass_high_frac")
        return self
