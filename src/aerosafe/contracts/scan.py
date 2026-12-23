"""Scan history records, the unit stored per inspection of a part."""

from pydantic import AwareDatetime, Field

from aerosafe.contracts.base import ABSOLUTE_ZERO_C, Contract
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.defect import DetectionResult
from aerosafe.contracts.recording import RecordingSource


class PartInfo(Contract):
    """Inspected aircraft part, e.g. a wing spar fitting."""

    part_id: str = Field(min_length=1)
    description: str
    created_at: AwareDatetime


class ScanRecord(Contract):
    """One inspection of a part. ``is_baseline`` marks the reference scan for trend tracking."""

    part_id: str = Field(min_length=1)
    scanned_at: AwareDatetime
    is_baseline: bool
    ambient_temp_c: float | None = Field(default=None, gt=ABSOLUTE_ZERO_C)
    detection: DetectionResult
    notes: str = ""


class StoredScan(Contract):
    """One scan as kept in the part history (U7): metadata, detection and calibration.

    Arrays (slice image, raw FMC) stay in NPZ files on disk and are loaded separately.
    ``processing_json`` is the snapshot of the ultrasound settings used for processing.
    ``is_baseline`` is set only by an operator choice, never automatically.

    U9 thermal channel: ``has_thermal`` tells whether a thermal frame is stored;
    ``channels_agree`` and ``thermal_confirms`` (defect id to confirmation, along x only)
    are ``None`` for scans without one.
    """

    scan_id: str = Field(min_length=1)
    part_id: str = Field(min_length=1)
    scanned_at: AwareDatetime
    position_index: int = Field(ge=0)
    source: RecordingSource
    ambient_temp_c: float | None = Field(default=None, gt=ABSOLUTE_ZERO_C)
    is_baseline: bool
    notes: str = ""
    detection: DetectionResult
    calibration: CalibrationParams
    processing_json: str
    has_fmc: bool
    has_thermal: bool = False
    channels_agree: bool | None = None
    thermal_confirms: dict[str, bool] | None = None
