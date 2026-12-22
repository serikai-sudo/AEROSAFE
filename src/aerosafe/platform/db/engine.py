"""Engine and sessions for the history database at ``settings.db_path``."""

import logging

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from aerosafe.config import Settings
from aerosafe.platform.db.models import Base

logger = logging.getLogger(__name__)


def make_engine(settings: Settings) -> Engine:
    """SQLite engine on ``settings.db_path``; the parent directory is created."""
    db_path = settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create the ultrasound tables if they do not exist yet."""
    Base.metadata.create_all(engine)
    logger.info("history database ready at %s", engine.url)
