"""U7 repository: part history in, contracts out.

Metadata goes to SQLite, arrays to ``data_dir/scans/<part_id>/<scan_id>/*.npz``; the database
keeps the paths relative to ``data_dir``. Everything reopens after a restart without the
instrument. The baseline is chosen by an operator through ``set_baseline``, never on save.
There is no delete.
"""

import logging
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.ascan import AScan, FMCMatrix
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.defect import Defect, DetectionResult
from aerosafe.contracts.fusion import StoredThermal, ThermalFusion
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.recording import RecordingSource
from aerosafe.contracts.scan import PartInfo, StoredScan
from aerosafe.contracts.thermal import ThermalFrame
from aerosafe.platform.db.models import PartRow, ScanDefectRow, UltrasoundScanRow

logger = logging.getLogger(__name__)

SCANS_DIR_NAME = "scans"
SLICE_FILE_NAME = "slice.npz"
FMC_FILE_NAME = "fmc.npz"
THERMAL_FILE_NAME = "thermal.npz"


class NotFoundError(LookupError):
    """A part or a scan does not exist."""


class PartExistsError(ValueError):
    """A part with this part_id is already registered."""


# --- parts --------------------------------------------------------------------------------


def _part_info(row: PartRow) -> PartInfo:
    return PartInfo(part_id=row.part_id, description=row.description, created_at=row.created_at)


def create_part(session: Session, part: PartInfo) -> PartInfo:
    if session.get(PartRow, part.part_id) is not None:
        raise PartExistsError(f"part '{part.part_id}' already exists")
    session.add(
        PartRow(part_id=part.part_id, description=part.description, created_at=part.created_at)
    )
    session.commit()
    logger.info("part %s created", part.part_id)
    return part


def get_part(session: Session, part_id: str) -> PartInfo | None:
    row = session.get(PartRow, part_id)
    return None if row is None else _part_info(row)


def list_parts(session: Session) -> list[PartInfo]:
    rows = session.scalars(select(PartRow).order_by(PartRow.part_id))
    return [_part_info(row) for row in rows]


# --- arrays on disk -----------------------------------------------------------------------


def _scan_dir(settings: Settings, part_id: str, scan_id: str) -> Path:
    return settings.data_dir / SCANS_DIR_NAME / part_id / scan_id


def _relative(settings: Settings, path: Path) -> str:
    return path.relative_to(settings.data_dir).as_posix()


def _write_slice(path: Path, image: SliceImage) -> None:
    np.savez(
        path,
        amplitudes=image.amplitudes,
        x_grid_mm=image.x_grid_mm,
        z_grid_mm=image.z_grid_mm,
        position_index=np.int64(image.position_index),
    )


def _write_fmc(path: Path, fmc: FMCMatrix) -> None:
    np.savez(
        path,
        n_elements=np.int64(fmc.n_elements),
        element_tx=np.array([a.element_tx for a in fmc.ascans], dtype=np.int64),
        element_rx=np.array([a.element_rx for a in fmc.ascans], dtype=np.int64),
        samples=np.stack([a.samples for a in fmc.ascans]).astype(np.float32),
        sample_rate_hz=np.float64(fmc.sample_rate_hz),
        timestamps=np.array([a.timestamp.isoformat() for a in fmc.ascans], dtype=np.str_),
    )


def _write_thermal(path: Path, frame: ThermalFrame, fusion: ThermalFusion) -> None:
    """Frame and its fusion as plain arrays and a JSON string, no pickle."""
    np.savez(
        path,
        temps_c=frame.temps_c,
        captured_at=np.str_(frame.captured_at.isoformat()),
        ambient_temp_c=np.float64(np.nan if frame.ambient_temp_c is None else frame.ambient_temp_c),
        fusion_json=np.str_(fusion.model_dump_json()),
    )


# --- scans --------------------------------------------------------------------------------


def save_scan(
    session: Session,
    settings: Settings,
    *,
    part_id: str,
    scanned_at: datetime,
    image: SliceImage,
    detection: DetectionResult,
    calibration: CalibrationParams,
    source: RecordingSource,
    position_index: int,
    fmc: FMCMatrix | None = None,
    ambient_temp_c: float | None = None,
    notes: str = "",
    thermal_frame: ThermalFrame | None = None,
    thermal: ThermalFusion | None = None,
) -> str:
    """Store one scan and return its ``scan_id``. Never marks it as baseline.

    ``thermal_frame`` and ``thermal`` (its fusion with ``detection``) come together or not
    at all; without them the scan is stored with no thermal data (columns stay NULL).
    """
    if session.get(PartRow, part_id) is None:
        raise NotFoundError(f"part '{part_id}' not found")
    if (thermal_frame is None) != (thermal is None):
        raise ValueError("thermal_frame and thermal are stored together or not at all")
    confirms: dict[str, bool] = {}
    if thermal is not None:
        confirms = {check.defect_id: check.confirmed for check in thermal.checks}
        if set(confirms) != {defect.id for defect in detection.defects}:
            raise ValueError("thermal fusion does not match the defects of this detection")
        if ambient_temp_c is None and thermal_frame is not None:
            ambient_temp_c = thermal_frame.ambient_temp_c
    scan_id = uuid4().hex
    scan_dir = _scan_dir(settings, part_id, scan_id)
    scan_dir.mkdir(parents=True, exist_ok=False)
    slice_path = scan_dir / SLICE_FILE_NAME
    _write_slice(slice_path, image)
    fmc_path: Path | None = None
    if fmc is not None:
        fmc_path = scan_dir / FMC_FILE_NAME
        _write_fmc(fmc_path, fmc)
    thermal_path: Path | None = None
    if thermal_frame is not None and thermal is not None:
        thermal_path = scan_dir / THERMAL_FILE_NAME
        _write_thermal(thermal_path, thermal_frame, thermal)

    row = UltrasoundScanRow(
        id=scan_id,
        part_id=part_id,
        scanned_at=scanned_at,
        position_index=position_index,
        source=source,
        ambient_temp_c=ambient_temp_c,
        is_baseline=False,
        fmc_npz_path=None if fmc_path is None else _relative(settings, fmc_path),
        slice_npz_path=_relative(settings, slice_path),
        calibration_json=calibration.model_dump_json(),
        processing_json=settings.ultrasound.model_dump_json(),
        notes=notes,
        detection_image_ref=detection.image_ref,
        detected_at=detection.detected_at,
        thermal_npz_path=None if thermal_path is None else _relative(settings, thermal_path),
        channels_agree=None if thermal is None else thermal.result.channels_agree,
    )
    row.defects = [
        ScanDefectRow(
            defect_id=defect.id,
            rank=rank,
            x_mm=defect.x_mm,
            depth_mm=defect.depth_mm,
            size_mm=defect.size_mm,
            peak_amplitude=defect.peak_amplitude,
            risk_score=defect.risk_score,
            thermal_confirms=confirms.get(defect.id),
        )
        for rank, defect in enumerate(detection.defects)
    ]
    session.add(row)
    session.commit()
    logger.info("scan %s of part %s saved, %d defects", scan_id, part_id, len(row.defects))
    return scan_id


def _stored_scan(row: UltrasoundScanRow) -> StoredScan:
    detection = DetectionResult(
        defects=[
            Defect(
                id=defect.defect_id,
                x_mm=defect.x_mm,
                depth_mm=defect.depth_mm,
                size_mm=defect.size_mm,
                peak_amplitude=defect.peak_amplitude,
                risk_score=defect.risk_score,
            )
            for defect in row.defects
        ],
        image_ref=row.detection_image_ref,
        detected_at=row.detected_at,
    )
    return StoredScan.model_validate(
        {
            "scan_id": row.id,
            "part_id": row.part_id,
            "scanned_at": row.scanned_at,
            "position_index": row.position_index,
            "source": row.source,
            "ambient_temp_c": row.ambient_temp_c,
            "is_baseline": row.is_baseline,
            "notes": row.notes,
            "detection": detection,
            "calibration": CalibrationParams.model_validate_json(row.calibration_json),
            "processing_json": row.processing_json,
            "has_fmc": row.fmc_npz_path is not None,
            "has_thermal": row.thermal_npz_path is not None,
            "channels_agree": row.channels_agree,
            "thermal_confirms": None
            if row.thermal_npz_path is None
            else {
                defect.defect_id: defect.thermal_confirms
                for defect in row.defects
                if defect.thermal_confirms is not None
            },
        }
    )


def _scan_row(session: Session, scan_id: str) -> UltrasoundScanRow:
    row = session.get(UltrasoundScanRow, scan_id)
    if row is None:
        raise NotFoundError(f"scan '{scan_id}' not found")
    return row


def get_scan(session: Session, scan_id: str) -> StoredScan:
    return _stored_scan(_scan_row(session, scan_id))


def list_scans(session: Session, part_id: str) -> list[StoredScan]:
    """Scans of this part only, newest first."""
    rows = session.scalars(
        select(UltrasoundScanRow)
        .where(UltrasoundScanRow.part_id == part_id)
        .order_by(UltrasoundScanRow.scanned_at.desc(), UltrasoundScanRow.id)
    )
    return [_stored_scan(row) for row in rows]


def load_slice(session: Session, settings: Settings, scan_id: str) -> SliceImage:
    row = _scan_row(session, scan_id)
    with np.load(settings.data_dir / row.slice_npz_path, allow_pickle=False) as data:
        return SliceImage(
            amplitudes=data["amplitudes"],
            x_grid_mm=data["x_grid_mm"],
            z_grid_mm=data["z_grid_mm"],
            position_index=int(data["position_index"]),
        )


def load_fmc(session: Session, settings: Settings, scan_id: str) -> FMCMatrix | None:
    """Raw FMC of the scan, or ``None`` when it was not stored."""
    row = _scan_row(session, scan_id)
    if row.fmc_npz_path is None:
        return None
    with np.load(settings.data_dir / row.fmc_npz_path, allow_pickle=False) as data:
        sample_rate_hz = float(data["sample_rate_hz"])
        ascans = [
            AScan(
                element_tx=int(tx),
                element_rx=int(rx),
                samples=samples,
                sample_rate_hz=sample_rate_hz,
                timestamp=datetime.fromisoformat(str(timestamp)),
            )
            for tx, rx, samples, timestamp in zip(
                data["element_tx"],
                data["element_rx"],
                data["samples"],
                data["timestamps"],
                strict=True,
            )
        ]
        return FMCMatrix(n_elements=int(data["n_elements"]), ascans=ascans)


def load_thermal(session: Session, settings: Settings, scan_id: str) -> StoredThermal | None:
    """Thermal frame and fusion of the scan, or ``None`` when it has no thermal data."""
    row = _scan_row(session, scan_id)
    if row.thermal_npz_path is None:
        return None
    with np.load(settings.data_dir / row.thermal_npz_path, allow_pickle=False) as data:
        ambient_temp_c = float(data["ambient_temp_c"])
        frame = ThermalFrame(
            temps_c=data["temps_c"],
            captured_at=datetime.fromisoformat(str(data["captured_at"])),
            ambient_temp_c=None if np.isnan(ambient_temp_c) else ambient_temp_c,
        )
        return StoredThermal(
            frame=frame, fusion=ThermalFusion.model_validate_json(str(data["fusion_json"]))
        )


# --- baseline -----------------------------------------------------------------------------


def set_baseline(session: Session, part_id: str, scan_id: str) -> StoredScan:
    """Operator choice: make ``scan_id`` the only baseline of ``part_id``."""
    if session.get(PartRow, part_id) is None:
        raise NotFoundError(f"part '{part_id}' not found")
    row = _scan_row(session, scan_id)
    if row.part_id != part_id:
        raise ValueError(f"scan '{scan_id}' belongs to part '{row.part_id}', not '{part_id}'")
    for scan in session.scalars(
        select(UltrasoundScanRow).where(
            UltrasoundScanRow.part_id == part_id, UltrasoundScanRow.is_baseline.is_(True)
        )
    ):
        scan.is_baseline = False
    row.is_baseline = True
    session.commit()
    logger.info("baseline of part %s set to scan %s", part_id, scan_id)
    return _stored_scan(row)


def get_baseline(session: Session, part_id: str) -> StoredScan | None:
    row = session.scalars(
        select(UltrasoundScanRow).where(
            UltrasoundScanRow.part_id == part_id, UltrasoundScanRow.is_baseline.is_(True)
        )
    ).one_or_none()
    return None if row is None else _stored_scan(row)
