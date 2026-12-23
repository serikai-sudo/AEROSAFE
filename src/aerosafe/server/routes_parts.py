"""Parts: register and list inspected parts; PDF report of a part."""

import re
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.scan import PartInfo
from aerosafe.platform import reporting
from aerosafe.platform.db import repository
from aerosafe.server.app import ApiError, get_session, get_settings

router = APIRouter(tags=["parts"])
SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.post("/parts", status_code=status.HTTP_201_CREATED)
def create_part(part: PartInfo, session: SessionDep) -> PartInfo:
    try:
        return repository.create_part(session, part)
    except repository.PartExistsError as exc:
        raise ApiError(status.HTTP_409_CONFLICT, "part_exists", str(exc)) from exc


@router.get("/parts")
def list_parts(session: SessionDep) -> list[PartInfo]:
    return repository.list_parts(session)


@router.get("/parts/{part_id}")
def get_part(part_id: str, session: SessionDep) -> PartInfo:
    part = repository.get_part(session, part_id)
    if part is None:
        raise ApiError(status.HTTP_404_NOT_FOUND, "part_not_found", f"part '{part_id}' not found")
    return part


def report_filename(part_id: str, day: datetime) -> str:
    """ASCII-safe file name: every character outside ``[A-Za-z0-9_-]`` becomes ``_``."""
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", part_id)
    return f"AEROSAFE_{safe_id}_{day.astimezone(UTC):%Y-%m-%d}.pdf"


@router.get(
    "/parts/{part_id}/report.pdf",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}}},
)
def get_part_report(part_id: str, session: SessionDep, settings: SettingsDep) -> Response:
    """PDF report of the part, opened inline in a browser tab."""
    generated_at = datetime.now(UTC)
    try:
        pdf = reporting.build_part_report(session, settings, part_id, generated_at=generated_at)
    except repository.NotFoundError as exc:
        raise ApiError(status.HTTP_404_NOT_FOUND, "part_not_found", str(exc.args[0])) from exc
    except reporting.NoScansError as exc:
        raise ApiError(status.HTTP_409_CONFLICT, "no_scans", str(exc)) from exc
    filename = report_filename(part_id, generated_at)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )
