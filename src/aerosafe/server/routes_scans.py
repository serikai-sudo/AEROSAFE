"""Scans: store, list and read scans of a part; operator choice of the baseline.

The raw FMC matrix is not accepted over HTTP in U7: it is written only by the local
pipeline through ``repository.save_scan``. The API carries the slice image, the detection
and the calibration.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.base import ABSOLUTE_ZERO_C
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.defect import DetectionResult
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.recording import RecordingSource
from aerosafe.contracts.scan import StoredScan
from aerosafe.platform.db import repository
from aerosafe.server.app import ApiError, get_session, get_settings

router = APIRouter(tags=["scans"])
SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


class ScanUpload(BaseModel):
    """Body of ``POST /scans``. Arrays of the slice travel as lists."""

    model_config = ConfigDict(extra="forbid")

    part_id: str = Field(min_length=1)
    scanned_at: AwareDatetime
    position_index: int = Field(ge=0)
    source: RecordingSource
    ambient_temp_c: float | None = Field(default=None, gt=ABSOLUTE_ZERO_C)
    notes: str = ""
    detection: DetectionResult
    slice: SliceImage
    calibration: CalibrationParams


class ScanCreated(BaseModel):
    scan_id: str


def _not_found(exc: repository.NotFoundError) -> ApiError:
    return ApiError(status.HTTP_404_NOT_FOUND, "not_found", str(exc.args[0]))


@router.post("/scans", status_code=status.HTTP_201_CREATED)
def create_scan(body: ScanUpload, session: SessionDep, settings: SettingsDep) -> ScanCreated:
    try:
        scan_id = repository.save_scan(
            session,
            settings,
            part_id=body.part_id,
            scanned_at=body.scanned_at,
            image=body.slice,
            detection=body.detection,
            calibration=body.calibration,
            source=body.source,
            position_index=body.position_index,
            ambient_temp_c=body.ambient_temp_c,
            notes=body.notes,
        )
    except repository.NotFoundError as exc:
        raise _not_found(exc) from exc
    return ScanCreated(scan_id=scan_id)


@router.get("/parts/{part_id}/scans")
def list_part_scans(part_id: str, session: SessionDep) -> list[StoredScan]:
    """Metadata and defects of this part's scans, newest first, without arrays."""
    if repository.get_part(session, part_id) is None:
        raise ApiError(status.HTTP_404_NOT_FOUND, "not_found", f"part '{part_id}' not found")
    return repository.list_scans(session, part_id)


@router.get("/scans/{scan_id}")
def get_scan(scan_id: str, session: SessionDep) -> StoredScan:
    try:
        return repository.get_scan(session, scan_id)
    except repository.NotFoundError as exc:
        raise _not_found(exc) from exc


@router.get("/scans/{scan_id}/slice")
def get_scan_slice(scan_id: str, session: SessionDep, settings: SettingsDep) -> SliceImage:
    try:
        return repository.load_slice(session, settings, scan_id)
    except repository.NotFoundError as exc:
        raise _not_found(exc) from exc


@router.put("/parts/{part_id}/baseline/{scan_id}")
def set_baseline(part_id: str, scan_id: str, session: SessionDep) -> StoredScan:
    """Operator choice of the reference scan; the previous baseline is cleared."""
    try:
        return repository.set_baseline(session, part_id, scan_id)
    except repository.NotFoundError as exc:
        raise _not_found(exc) from exc
    except ValueError as exc:
        raise ApiError(status.HTTP_400_BAD_REQUEST, "scan_not_in_part", str(exc)) from exc
