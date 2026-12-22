"""Runtime settings, overridable via environment variables with the AEROSAFE_ prefix."""

from pathlib import Path

from pydantic import Field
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
