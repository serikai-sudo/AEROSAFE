"""U8: comparison with the operator's baseline and the growth track of one defect."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.growth import ComparisonReport, GrowthForecast, TrackPoint
from aerosafe.platform import growth
from aerosafe.platform.db import repository
from aerosafe.server.app import ApiError, get_session, get_settings

router = APIRouter(tags=["growth"])
SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


class TrackResponse(BaseModel):
    """Track of the defect near the requested point and the forecast built from it."""

    points: list[TrackPoint]
    forecast: GrowthForecast


@router.get("/parts/{part_id}/comparison/{scan_id}")
def get_comparison(
    part_id: str, scan_id: str, session: SessionDep, settings: SettingsDep
) -> ComparisonReport:
    """Scan ``scan_id`` against the baseline the operator chose for ``part_id``."""
    try:
        return growth.compare_scans(session, settings, part_id, current_scan_id=scan_id)
    except repository.NotFoundError as exc:
        raise ApiError(status.HTTP_404_NOT_FOUND, "not_found", str(exc.args[0])) from exc
    except growth.BaselineMissingError as exc:
        raise ApiError(status.HTTP_409_CONFLICT, "baseline_missing", str(exc)) from exc
    except growth.ScanNotInPartError as exc:
        raise ApiError(status.HTTP_400_BAD_REQUEST, "scan_not_in_part", str(exc)) from exc
    except growth.GridMismatchError as exc:
        raise ApiError(status.HTTP_400_BAD_REQUEST, "grid_mismatch", str(exc)) from exc


@router.get("/parts/{part_id}/track")
def get_track(
    part_id: str,
    session: SessionDep,
    settings: SettingsDep,
    x_mm: Annotated[float, Query()],
    depth_mm: Annotated[float, Query(ge=0.0)],
) -> TrackResponse:
    """Size history of the defect near ``(x_mm, depth_mm)`` in this part, oldest first."""
    try:
        points = growth.build_track(
            session, settings, part_id, around_x_mm=x_mm, around_depth_mm=depth_mm
        )
    except repository.NotFoundError as exc:
        raise ApiError(status.HTTP_404_NOT_FOUND, "not_found", str(exc.args[0])) from exc
    return TrackResponse(points=points, forecast=growth.forecast(points, settings))
