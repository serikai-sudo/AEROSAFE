"""Scan history records, the unit stored per inspection of a part."""

from pydantic import AwareDatetime, Field

from aerosafe.contracts.base import ABSOLUTE_ZERO_C, Contract
from aerosafe.contracts.defect import DetectionResult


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
