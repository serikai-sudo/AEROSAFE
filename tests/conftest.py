"""Shared test helpers."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.platform.db.engine import init_db, make_engine, make_session_factory


@contextmanager
def open_history_db(settings: Settings) -> Iterator[Session]:
    """Open the history database and release it completely on exit.

    ``session.close()`` only returns the connection to the pool; ``engine.dispose()``
    closes the pooled sqlite3 connections, otherwise they live until garbage collection.
    """
    engine = make_engine(settings)
    session: Session | None = None
    try:
        init_db(engine)
        session = make_session_factory(engine)()
        yield session
    finally:
        if session is not None:
            session.close()
        engine.dispose()


HistoryOpener = Callable[[Settings], AbstractContextManager[Session]]


@pytest.fixture
def open_history() -> HistoryOpener:
    """``open_history_db`` for tests that open the database more than once (restart)."""
    return open_history_db


@pytest.fixture
def history(tmp_path: Path) -> Iterator[tuple[Settings, Session]]:
    """Isolated settings and a session; teardown closes the session and disposes the engine."""
    settings = Settings(data_dir=tmp_path / "data", db_path=tmp_path / "db" / "aerosafe.db")
    with open_history_db(settings) as session:
        yield settings, session
