"""FastAPI application of the ultrasound history.

Every error answers ``{"error": {"code": ..., "message": ...}}`` (400, 404, 409, 422).
"""

import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session, sessionmaker

from aerosafe.config import Settings
from aerosafe.platform.db.engine import init_db, make_engine, make_session_factory

logger = logging.getLogger(__name__)


class ApiError(HTTPException):
    """HTTP error with a machine-readable code."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(status_code=status_code, detail=message)
        self.code = code


def error_body(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}


def get_session(request: Request) -> Iterator[Session]:
    factory: sessionmaker[Session] = request.app.state.session_factory
    with factory() as session:
        yield session


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def create_app(settings: Settings) -> FastAPI:
    from aerosafe.server.routes_growth import router as growth_router
    from aerosafe.server.routes_parts import router as parts_router
    from aerosafe.server.routes_scans import router as scans_router
    from aerosafe.server.routes_ui import router as ui_router
    from aerosafe.server.simulation import JobRegistry

    engine = make_engine(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        init_db(engine)
        yield
        engine.dispose()

    app = FastAPI(title="AEROSAFE ultrasound history", lifespan=lifespan)
    app.state.settings = settings
    app.state.session_factory = make_session_factory(engine)
    app.state.scan_jobs = JobRegistry()

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code = exc.code if isinstance(exc, ApiError) else f"http_{exc.status_code}"
        return JSONResponse(status_code=exc.status_code, content=error_body(code, str(exc.detail)))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        return JSONResponse(status_code=422, content=error_body("validation_error", problems))

    app.include_router(parts_router)
    app.include_router(scans_router)
    app.include_router(growth_router)
    app.include_router(ui_router)
    return app


def create_default_app() -> FastAPI:
    """Application with settings from the environment, for
    ``uvicorn --factory aerosafe.server.app:create_default_app``."""
    return create_app(Settings())
