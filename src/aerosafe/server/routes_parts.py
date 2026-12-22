"""Parts: register and list inspected parts."""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from aerosafe.contracts.scan import PartInfo
from aerosafe.platform.db import repository
from aerosafe.server.app import ApiError, get_session

router = APIRouter(tags=["parts"])
SessionDep = Annotated[Session, Depends(get_session)]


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
