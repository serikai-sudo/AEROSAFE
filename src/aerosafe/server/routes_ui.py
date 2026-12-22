"""Routes for the operator screen (U11): simulated scans, calibration, settings and overviews.

Overviews aggregate the existing repository and ``platform.growth`` functions so that each
screen needs one request. Simulated scans and calibration run on synthetic data and are
marked as such.
"""

from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel
from sqlalchemy.orm import Session, sessionmaker

from aerosafe.config import Settings
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.growth import (
    ComparisonReport,
    ComparisonVerdict,
    GrowthForecast,
    TrackPoint,
)
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.scan import PartInfo, StoredScan
from aerosafe.platform import growth
from aerosafe.platform.db import repository
from aerosafe.server import simulation
from aerosafe.server.app import ApiError, get_session, get_settings

router = APIRouter(tags=["operator"])
SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]

ComparisonIssue = Literal["no_scans", "baseline_missing", "grid_mismatch"]


def _not_found(message: str) -> ApiError:
    return ApiError(status.HTTP_404_NOT_FOUND, "not_found", message)


def _calibration_missing(exc: simulation.CalibrationMissingError) -> ApiError:
    return ApiError(status.HTTP_409_CONFLICT, "calibration_missing", str(exc.args[0]))


def _registry(request: Request) -> simulation.JobRegistry:
    registry: simulation.JobRegistry = request.app.state.scan_jobs
    return registry


def _session_factory(request: Request) -> sessionmaker[Session]:
    factory: sessionmaker[Session] = request.app.state.session_factory
    return factory


# --- settings ------------------------------------------------------------------------------


class GrowthSettings(BaseModel):
    """Numbers the screen shows next to the comparison; the backend is their only source."""

    critical_size_mm: float
    growth_min_delta_mm: float
    growth_significance_factor: float
    forecast_min_points: int
    max_match_distance_mm: float


@router.get("/settings/ultrasound")
def get_growth_settings(settings: SettingsDep) -> GrowthSettings:
    us = settings.ultrasound
    return GrowthSettings(
        critical_size_mm=us.critical_size_mm,
        growth_min_delta_mm=us.growth_min_delta_mm,
        growth_significance_factor=us.growth_significance_factor,
        forecast_min_points=us.forecast_min_points,
        max_match_distance_mm=us.max_match_distance_mm,
    )


# --- calibration ---------------------------------------------------------------------------


@router.get("/calibration")
def get_calibration(settings: SettingsDep) -> CalibrationParams:
    try:
        return simulation.current_calibration(settings)
    except simulation.CalibrationMissingError as exc:
        raise ApiError(status.HTTP_404_NOT_FOUND, "calibration_missing", str(exc)) from exc


@router.post("/calibration/two-plates")
def run_two_plates(settings: SettingsDep) -> CalibrationParams:
    return simulation.calibrate_speed_and_delay(settings)


@router.post("/calibration/threshold")
def run_threshold(settings: SettingsDep) -> CalibrationParams:
    try:
        return simulation.calibrate_threshold(settings)
    except simulation.CalibrationMissingError as exc:
        raise _calibration_missing(exc) from exc


@router.post("/calibration/repeatability")
def run_repeatability(settings: SettingsDep) -> CalibrationParams:
    try:
        return simulation.calibrate_repeatability(settings)
    except simulation.CalibrationMissingError as exc:
        raise _calibration_missing(exc) from exc


@router.get("/calibration/depth-check")
def get_depth_check(settings: SettingsDep) -> simulation.DepthCheck:
    try:
        return simulation.check_depth(settings)
    except simulation.CalibrationMissingError as exc:
        raise ApiError(status.HTTP_404_NOT_FOUND, "calibration_missing", str(exc)) from exc


# --- simulated scans ----------------------------------------------------------------------


@router.post("/parts/{part_id}/scan-sim", status_code=status.HTTP_202_ACCEPTED)
def start_scan_sim(
    part_id: str,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    body: simulation.ScanSimRequest | None = None,
) -> simulation.ScanJobState:
    """Start a simulated scan; poll ``GET /scan-jobs/{job_id}`` for progress and scan_id."""
    try:
        job = simulation.new_scan_job(
            session, settings, part_id, body or simulation.ScanSimRequest()
        )
    except repository.NotFoundError as exc:
        raise _not_found(str(exc.args[0])) from exc
    except simulation.CalibrationMissingError as exc:
        raise _calibration_missing(exc) from exc
    simulation.start_scan_job(job, _registry(request), settings, _session_factory(request))
    return job.state()


def _job(request: Request, job_id: str) -> simulation.ScanJob:
    job = _registry(request).get(job_id)
    if job is None:
        raise _not_found(f"scan job '{job_id}' not found")
    return job


@router.get("/scan-jobs/{job_id}")
def get_scan_job(job_id: str, request: Request) -> simulation.ScanJobState:
    return _job(request, job_id).state()


@router.get("/scan-jobs/{job_id}/slice")
def get_scan_job_slice(job_id: str, request: Request) -> SliceImage:
    """Live slice of the job, available once TFM is done."""
    job = _job(request, job_id)
    with job.lock:
        image = job.live_slice
    if image is None:
        raise ApiError(status.HTTP_409_CONFLICT, "slice_not_ready", "срез ещё не построен")
    return image


@router.post("/scan-jobs/{job_id}/cancel")
def cancel_scan_job(job_id: str, request: Request) -> simulation.ScanJobState:
    """Stop the job before its next stage; a finished job is left as it is."""
    job = _job(request, job_id)
    job.cancel_requested.set()
    return job.state()


# --- overviews -----------------------------------------------------------------------------


class PartRow(BaseModel):
    part: PartInfo
    scan_count: int
    last_scan_at: datetime | None
    last_defect_count: int | None
    baseline_scanned_at: datetime | None
    verdict: ComparisonVerdict | None
    comparison_issue: ComparisonIssue | None


class ScanRow(BaseModel):
    scan: StoredScan
    defect_count: int
    max_risk: float
    verdict: ComparisonVerdict | None


class FocusDefect(BaseModel):
    """Defect with the highest risk in the latest scan: its track and forecast are shown."""

    x_mm: float
    depth_mm: float
    points: list[TrackPoint]
    forecast: GrowthForecast


class PartOverview(BaseModel):
    part: PartInfo
    scans: list[ScanRow]
    baseline_scan_id: str | None
    latest_comparison: ComparisonReport | None
    comparison_issue: ComparisonIssue | None
    comparison_message: str | None
    growth_since_baseline_mm: float | None
    focus: FocusDefect | None


def _compare(
    session: Session, settings: Settings, part_id: str, scan_id: str
) -> tuple[ComparisonReport | None, ComparisonIssue | None, str | None]:
    try:
        return growth.compare_scans(session, settings, part_id, current_scan_id=scan_id), None, None
    except growth.BaselineMissingError as exc:
        return None, "baseline_missing", str(exc)
    except growth.GridMismatchError as exc:
        return None, "grid_mismatch", str(exc)


def _max_growth_mm(report: ComparisonReport) -> float | None:
    deltas = [
        match.current_defect.size_mm - match.baseline_defect.size_mm
        for match in report.matches
        if match.current_defect is not None and match.baseline_defect is not None
    ]
    return max(deltas) if deltas else None


@router.get("/parts-overview")
def parts_overview(session: SessionDep, settings: SettingsDep) -> list[PartRow]:
    """Every part with its latest scan and the verdict of that scan against the baseline."""
    rows: list[PartRow] = []
    for part in repository.list_parts(session):
        scans = repository.list_scans(session, part.part_id)
        baseline = repository.get_baseline(session, part.part_id)
        latest = scans[0] if scans else None
        verdict: ComparisonVerdict | None = None
        issue: ComparisonIssue | None = "no_scans" if latest is None else None
        if latest is not None:
            report, issue, _ = _compare(session, settings, part.part_id, latest.scan_id)
            verdict = None if report is None else report.verdict
        rows.append(
            PartRow(
                part=part,
                scan_count=len(scans),
                last_scan_at=None if latest is None else latest.scanned_at,
                last_defect_count=None if latest is None else len(latest.detection.defects),
                baseline_scanned_at=None if baseline is None else baseline.scanned_at,
                verdict=verdict,
                comparison_issue=issue,
            )
        )
    return rows


@router.get("/parts/{part_id}/overview")
def part_overview(part_id: str, session: SessionDep, settings: SettingsDep) -> PartOverview:
    """Part card: scans with their verdicts, latest comparison, growth and forecast."""
    part = repository.get_part(session, part_id)
    if part is None:
        raise _not_found(f"part '{part_id}' not found")
    scans = repository.list_scans(session, part_id)
    baseline = repository.get_baseline(session, part_id)

    rows: list[ScanRow] = []
    latest_report: ComparisonReport | None = None
    issue: ComparisonIssue | None = "no_scans" if not scans else None
    message: str | None = None
    for index, scan in enumerate(scans):
        verdict: ComparisonVerdict | None = None
        if baseline is not None:
            report, scan_issue, scan_message = _compare(session, settings, part_id, scan.scan_id)
            verdict = None if report is None else report.verdict
            if index == 0:
                latest_report, issue, message = report, scan_issue, scan_message
        elif index == 0:
            _, issue, message = _compare(session, settings, part_id, scan.scan_id)
        defects = scan.detection.defects
        rows.append(
            ScanRow(
                scan=scan,
                defect_count=len(defects),
                max_risk=max((d.risk_score for d in defects), default=0.0),
                verdict=verdict,
            )
        )

    focus: FocusDefect | None = None
    if scans and scans[0].detection.defects:
        top = max(scans[0].detection.defects, key=lambda d: d.risk_score)
        points = growth.build_track(
            session, settings, part_id, around_x_mm=top.x_mm, around_depth_mm=top.depth_mm
        )
        focus = FocusDefect(
            x_mm=top.x_mm,
            depth_mm=top.depth_mm,
            points=points,
            forecast=growth.forecast(points, settings),
        )
    return PartOverview(
        part=part,
        scans=rows,
        baseline_scan_id=None if baseline is None else baseline.scan_id,
        latest_comparison=latest_report,
        comparison_issue=issue,
        comparison_message=message,
        growth_since_baseline_mm=None if latest_report is None else _max_growth_mm(latest_report),
        focus=focus,
    )
