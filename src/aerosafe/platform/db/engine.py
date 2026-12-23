"""Engine and sessions for the history database at ``settings.db_path``."""

import logging

from sqlalchemy import Engine, create_engine, text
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
    """Create the ultrasound tables if they do not exist yet and add missing columns."""
    Base.metadata.create_all(engine)
    _add_missing_columns(engine)
    logger.info("history database ready at %s", engine.url)


def _add_missing_columns(engine: Engine) -> None:
    """Light migration of database files made by earlier stages.

    ``create_all`` never touches an existing table, so columns added later (U9 thermal
    columns) are appended with ``ALTER TABLE ... ADD COLUMN``. Only nullable columns can
    be added this way: old rows get NULL, which means "no data", never a guessed value.
    """
    with engine.begin() as connection:
        for table in Base.metadata.sorted_tables:
            rows = connection.execute(text(f'PRAGMA table_info("{table.name}")'))
            present = {row[1] for row in rows}
            for column in table.columns:
                if column.name in present:
                    continue
                if not column.nullable:
                    raise RuntimeError(
                        f"cannot add non-nullable column {table.name}.{column.name} "
                        "to an existing database"
                    )
                column_type = column.type.compile(dialect=engine.dialect)
                connection.execute(
                    text(f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {column_type}')
                )
                logger.info("database migrated: added column %s.%s", table.name, column.name)
