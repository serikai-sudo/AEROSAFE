"""Demo instrument for the operator screen: simulated scans and simulated calibration.

Everything here runs on synthetic data (``source="sim"``) through the real pipeline: the
simulator feeds ``reconstruct_for_detection`` and ``detect_defects`` (together exactly
``detect_from_fmc``), and the result is stored through the repository. The calibration steps
run the U3/U6 calibration functions on simulated reference plates.
"""

import logging
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session, sessionmaker

from aerosafe.config import Settings
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.recording import UltrasoundRecording
from aerosafe.hal.thermal_sim import SimThermalCamera
from aerosafe.platform.db import repository
from aerosafe.platform.thermal import analyse_frame
from aerosafe.ultrasound.calibration import (
    build_calibration,
    calibrate_two_references,
    depth_mm,
    find_backwall_time_s,
    load_calibration,
    measure_repeatability,
    save_calibration,
)
from aerosafe.ultrasound.detection import (
    calibrate_detection_threshold,
    detect_defects,
    reconstruct_for_detection,
)
from aerosafe.ultrasound.imaging import make_image_grid
from aerosafe.ultrasound.sim import (
    PointScatterer,
    SyntheticFMCSource,
    SyntheticScene,
    synthesize_recording,
)

logger = logging.getLogger(__name__)

# Demo scene and slice: the part is 30 mm thick, the slice grid is 0.2 mm.
BACKWALL_MM = 30.0
PIXEL_MM = 0.2
FMC_SAMPLES = 2048
FMC_SNR_DB = 30.0
CRACK_X_MM = 3.0
CRACK_DEPTH_MM = 14.0
CRACK_REFLECTIVITY = 0.2
CRACK_MAX_POINTS = 8
# Reference plates of the simulated calibration.
THIN_PLATE_MM = 10.0
THICK_PLATE_MM = 30.0
CHECK_PLATE_MM = 35.0
DEPTH_CHECK_TOLERANCE_MM = 0.2
THRESHOLD_SCANS = 3
REPEATABILITY_SCANS = 5
PLATE_BANG_DECAY_S = 0.5e-6
SIM_SOURCE_NOTE = "имитация"
# Simulated thermal frame of a scan: hot spot over the first crack scatterer, air 22 C
SIM_AMBIENT_C = 22.0
SIM_HOT_SPOT_DELTA_C = 3.0

STAGES = ("acquire", "tfm", "detect", "save")
JobStatus = Literal["running", "done", "cancelled", "failed"]
JobStage = Literal["queued", "acquire", "tfm", "detect", "save", "finished"]


class CalibrationMissingError(LookupError):
    """No calibration file yet: the instrument must be calibrated before scanning."""


def current_calibration(settings: Settings) -> CalibrationParams:
    try:
        return load_calibration(settings)
    except FileNotFoundError as exc:
        raise CalibrationMissingError(
            "калибровка не выполнена, запустите шаг по двум пластинам"
        ) from exc


def demo_geometry(settings: Settings) -> ArrayGeometry:
    us = settings.ultrasound
    return ArrayGeometry(n_elements=us.n_elements, pitch_mm=us.element_pitch_mm)


def demo_grid(settings: Settings) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return make_image_grid(
        demo_geometry(settings), z_min_mm=0.0, z_max_mm=BACKWALL_MM, pixel_mm=PIXEL_MM
    )


def crack_scene(n_points: int) -> list[PointScatterer]:
    """Synthetic crack: ``n_points`` scatterers 1 mm apart, centred on ``CRACK_X_MM``."""
    start_mm = CRACK_X_MM - (n_points - 1) / 2.0
    return [
        PointScatterer(x_mm=start_mm + k, z_mm=CRACK_DEPTH_MM, reflectivity=CRACK_REFLECTIVITY)
        for k in range(n_points)
    ]


def _fmc_source(
    settings: Settings, scatterers: list[PointScatterer], seed: int
) -> SyntheticFMCSource:
    return SyntheticFMCSource(
        demo_geometry(settings),
        SyntheticScene(scatterers=scatterers, backwall_depth_mm=BACKWALL_MM),
        sample_rate_hz=settings.ultrasound.adc_sample_rate_hz,
        n_samples=FMC_SAMPLES,
        noise_snr_db=FMC_SNR_DB,
        seed=seed,
    )


# --- scan jobs ----------------------------------------------------------------------------


class ScanSimRequest(BaseModel):
    """Optional scene of a simulated scan. Without ``crack_points`` the demo crack has
    1 + (scans already stored for the part) points, so repeated scans show growth."""

    model_config = ConfigDict(extra="forbid")

    crack_points: int | None = Field(default=None, ge=1, le=CRACK_MAX_POINTS)
    seed: int | None = Field(default=None, ge=0)


class ScanJobState(BaseModel):
    """Progress of one simulated scan, polled by the operator screen."""

    job_id: str
    part_id: str
    status: JobStatus
    stage: JobStage
    stages_done: int
    stages_total: int
    scan_id: str | None
    has_live_slice: bool
    crack_points: int
    calibrated_at: datetime
    started_at: datetime
    error: str | None


@dataclass
class ScanJob:
    """Mutable state of a running job inside the server process; not a contract, it never
    leaves this module except as ``ScanJobState``. ``scanned_at`` None means "now"."""

    job_id: str
    part_id: str
    crack_points: int
    seed: int
    calibration: CalibrationParams
    started_at: datetime
    scanned_at: datetime | None = None
    status: JobStatus = "running"
    stage: JobStage = "queued"
    stages_done: int = 0
    scan_id: str | None = None
    live_slice: SliceImage | None = None
    error: str | None = None
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def state(self) -> ScanJobState:
        with self.lock:
            return ScanJobState(
                job_id=self.job_id,
                part_id=self.part_id,
                status=self.status,
                stage=self.stage,
                stages_done=self.stages_done,
                stages_total=len(STAGES),
                scan_id=self.scan_id,
                has_live_slice=self.live_slice is not None,
                crack_points=self.crack_points,
                calibrated_at=self.calibration.calibrated_at,
                started_at=self.started_at,
                error=self.error,
            )


class JobRegistry:
    """In-memory registry of scan jobs of one application (lost on restart, by design)."""

    def __init__(self) -> None:
        self._jobs: dict[str, ScanJob] = {}
        self._lock = threading.Lock()

    def add(self, job: ScanJob) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> ScanJob | None:
        with self._lock:
            return self._jobs.get(job_id)


def new_scan_job(
    session: Session, settings: Settings, part_id: str, request: ScanSimRequest
) -> ScanJob:
    """Validate the part and the calibration and describe the job; ``run_scan_job`` runs it."""
    if repository.get_part(session, part_id) is None:
        raise repository.NotFoundError(f"part '{part_id}' not found")
    calibration = current_calibration(settings)
    n_scans = len(repository.list_scans(session, part_id))
    crack_points = request.crack_points or min(1 + n_scans, CRACK_MAX_POINTS)
    seed = request.seed if request.seed is not None else n_scans
    return ScanJob(
        job_id=uuid4().hex,
        part_id=part_id,
        crack_points=crack_points,
        seed=seed,
        calibration=calibration,
        started_at=datetime.now(UTC),
    )


def _enter(job: ScanJob, stage: JobStage) -> bool:
    """Move to ``stage`` unless cancelled; returns False when the job must stop."""
    with job.lock:
        if job.cancel_requested.is_set():
            job.status = "cancelled"
            job.stage = "finished"
            return False
        job.stage = stage
        return True


def _done(job: ScanJob) -> None:
    with job.lock:
        job.stages_done += 1


def run_scan_job(job: ScanJob, settings: Settings, session_factory: sessionmaker[Session]) -> None:
    """Acquire, reconstruct, detect and store one simulated scan, stage by stage.

    The thermal frame is simulated with the ultrasound one (stage ``acquire``) and fused
    with the detection (stage ``detect``); both are stored with the scan.
    """
    try:
        x_grid_mm, z_grid_mm = demo_grid(settings)
        geometry = demo_geometry(settings)
        if not _enter(job, "acquire"):
            return
        scatterers = crack_scene(job.crack_points)
        fmc = _fmc_source(settings, scatterers, job.seed).acquire_fmc()
        thermal_frame = SimThermalCamera(
            settings.thermal,
            hot_spots=[(scatterers[0].x_mm, SIM_HOT_SPOT_DELTA_C)],
            ambient_temp_c=SIM_AMBIENT_C,
            seed=job.seed,
        ).capture_frame()
        _done(job)

        if not _enter(job, "tfm"):
            return
        image = reconstruct_for_detection(
            fmc,
            geometry,
            job.calibration,
            settings,
            backwall_depth_mm=BACKWALL_MM,
            x_grid_mm=x_grid_mm,
            z_grid_mm=z_grid_mm,
        )
        with job.lock:
            job.live_slice = image
        _done(job)

        if not _enter(job, "detect"):
            return
        detection = detect_defects(
            image,
            job.calibration,
            settings,
            backwall_depth_mm=BACKWALL_MM,
            image_ref=f"sim-{job.job_id}",
        )
        thermal = analyse_frame(thermal_frame, detection, settings)
        _done(job)

        if not _enter(job, "save"):
            return
        with session_factory() as session:
            scan_id = repository.save_scan(
                session,
                settings,
                part_id=job.part_id,
                scanned_at=job.scanned_at or datetime.now(UTC),
                image=image,
                detection=detection,
                calibration=job.calibration,
                source="sim",
                position_index=image.position_index,
                notes=f"синтетика: трещина из {job.crack_points} точек, seed {job.seed}",
                thermal_frame=thermal_frame,
                thermal=thermal,
            )
        with job.lock:
            job.scan_id = scan_id
            job.stages_done += 1
            job.stage = "finished"
            job.status = "done"
        logger.info("simulated scan %s of part %s stored", scan_id, job.part_id)
    except Exception as exc:  # the job thread must report every failure to the screen
        logger.exception("simulated scan job %s failed", job.job_id)
        with job.lock:
            job.status = "failed"
            job.stage = "finished"
            job.error = str(exc)


def start_scan_job(
    job: ScanJob, registry: JobRegistry, settings: Settings, session_factory: sessionmaker[Session]
) -> None:
    registry.add(job)
    threading.Thread(
        target=run_scan_job, args=(job, settings, session_factory), daemon=True
    ).start()


# --- simulated calibration ----------------------------------------------------------------


class DepthCheck(BaseModel):
    """Back wall of a reference plate measured with the current calibration."""

    reference_mm: float
    measured_mm: float
    error_mm: float
    tolerance_mm: float
    passed: bool
    calibrated_at: datetime


def _plate(settings: Settings, thickness_mm: float, seed: int) -> UltrasoundRecording:
    return synthesize_recording(
        settings,
        specimen_thickness_mm=thickness_mm,
        initial_bang_decay_s=PLATE_BANG_DECAY_S,
        seed=seed,
    )


def _existing(settings: Settings) -> CalibrationParams | None:
    try:
        return load_calibration(settings)
    except FileNotFoundError:
        return None


def calibrate_speed_and_delay(settings: Settings) -> CalibrationParams:
    """Step 1: two plates of known thickness give the sound speed and the delay at once.

    A threshold and a repeatability already measured are kept.
    """
    speed_m_s, delay_s = calibrate_two_references(
        _plate(settings, THIN_PLATE_MM, seed=1),
        THIN_PLATE_MM,
        _plate(settings, THICK_PLATE_MM, seed=2),
        THICK_PLATE_MM,
        settings,
    )
    previous = _existing(settings)
    params = build_calibration(
        sound_speed_m_s=speed_m_s,
        electronics_delay_s=delay_s,
        source=f"{SIM_SOURCE_NOTE}: две пластины, {THIN_PLATE_MM:.0f} и {THICK_PLATE_MM:.0f} мм",
        settings=settings,
        detection_threshold=None if previous is None else previous.detection_threshold,
    )
    if previous is not None:
        params = params.model_copy(update={"repeatability_cv": previous.repeatability_cv})
    save_calibration(params, settings)
    return params


def calibrate_threshold(settings: Settings) -> CalibrationParams:
    """Step 2: three scans of a clean reference set the defect threshold."""
    params = current_calibration(settings)
    x_grid_mm, z_grid_mm = demo_grid(settings)
    geometry = demo_geometry(settings)
    clean = [
        reconstruct_for_detection(
            _fmc_source(settings, [], seed=100 + k).acquire_fmc(),
            geometry,
            params,
            settings,
            backwall_depth_mm=BACKWALL_MM,
            x_grid_mm=x_grid_mm,
            z_grid_mm=z_grid_mm,
        )
        for k in range(THRESHOLD_SCANS)
    ]
    threshold = calibrate_detection_threshold(
        clean, backwall_depth_mm=BACKWALL_MM, settings=settings, params=params
    )
    updated = params.model_copy(
        update={"detection_threshold": threshold, "calibrated_at": datetime.now(UTC)}
    )
    save_calibration(updated, settings)
    return updated


def calibrate_repeatability(settings: Settings) -> CalibrationParams:
    """Step 3: five recordings of one plate measure the spread used for growth significance."""
    params = current_calibration(settings)
    recordings = [
        _plate(settings, THICK_PLATE_MM, seed=200 + k) for k in range(REPEATABILITY_SCANS)
    ]
    updated = params.model_copy(
        update={
            "repeatability_cv": measure_repeatability(recordings, settings),
            "calibrated_at": datetime.now(UTC),
        }
    )
    save_calibration(updated, settings)
    return updated


def check_depth(settings: Settings) -> DepthCheck:
    """Measure the back wall of a simulated control plate with the current calibration."""
    params = current_calibration(settings)
    measured_mm = depth_mm(
        find_backwall_time_s(_plate(settings, CHECK_PLATE_MM, 300), settings), params
    )
    error_mm = measured_mm - CHECK_PLATE_MM
    return DepthCheck(
        reference_mm=CHECK_PLATE_MM,
        measured_mm=measured_mm,
        error_mm=error_mm,
        tolerance_mm=DEPTH_CHECK_TOLERANCE_MM,
        passed=abs(error_mm) <= DEPTH_CHECK_TOLERANCE_MM,
        calibrated_at=params.calibrated_at,
    )
