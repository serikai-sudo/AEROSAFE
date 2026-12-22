"""Runtime settings, overridable via environment variables with the AEROSAFE_ prefix."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global AEROSAFE configuration.

    Example override: ``AEROSAFE_DB_PATH=/tmp/test.db pytest``.
    """

    model_config = SettingsConfigDict(env_prefix="AEROSAFE_", frozen=True)

    data_dir: Path = Path("data")
    db_path: Path = Path("data/aerosafe.db")
