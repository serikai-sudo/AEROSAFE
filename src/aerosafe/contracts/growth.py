"""U8: comparison of a scan with the operator's baseline, growth track and forecast."""

from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from aerosafe.contracts.base import Contract
from aerosafe.contracts.defect import Defect

MatchStatus = Literal["stable", "growing", "new", "gone"]
ComparisonVerdict = Literal["ok", "watch", "stop"]


class MatchedDefect(Contract):
    """One defect of the baseline paired with one of the current scan, or left unpaired.

    ``new``: only in the current scan; ``gone``: only in the baseline; ``stable`` and
    ``growing``: in both, ``distance_mm`` after registration.
    """

    baseline_defect: Defect | None
    current_defect: Defect | None
    distance_mm: float | None = Field(ge=0.0)
    status: MatchStatus

    @model_validator(mode="after")
    def _check_status(self) -> "MatchedDefect":
        has_baseline = self.baseline_defect is not None
        has_current = self.current_defect is not None
        if self.status == "new":
            ok = has_current and not has_baseline and self.distance_mm is None
        elif self.status == "gone":
            ok = has_baseline and not has_current and self.distance_mm is None
        else:
            ok = has_baseline and has_current and self.distance_mm is not None
        if not ok:
            raise ValueError(
                f"status '{self.status}' does not match the defects present "
                f"(baseline: {has_baseline}, current: {has_current}, "
                f"distance: {self.distance_mm is not None})"
            )
        return self


class TrackPoint(Contract):
    """One scan of a defect's history. The spot width is the growth measure; amplitude and
    risk are for reference only (absolute amplitudes of different scans are not compared)."""

    scan_id: str = Field(min_length=1)
    scanned_at: AwareDatetime
    size_mm: float = Field(gt=0.0)
    peak_amplitude: float = Field(ge=0.0)
    risk_score: float = Field(ge=0.0, le=100.0)


class GrowthForecast(Contract):
    """Linear forecast of the spot width; ``reason`` says in one line why there is a number
    or why there is none."""

    slope_mm_per_scan: float
    scans_to_critical: int | None = Field(ge=0)
    n_points: int = Field(ge=0)
    reason: str = Field(min_length=1)


class ComparisonReport(Contract):
    """Current scan against the baseline chosen by the operator, same part only.

    Verdict rule:

    * ``stop``: a growing defect with ``size_mm >= critical_size_mm`` or ``risk_score == 100``;
    * ``watch``: otherwise any ``new`` or ``growing`` defect;
    * ``ok``: everything else (no defects, only ``stable`` and ``gone``). A stable defect is
      already in the baseline the operator accepted.

    ``registration_applied`` is false when one of the slices has no defects: the shift is then
    meaningless and set to 0.
    """

    part_id: str = Field(min_length=1)
    baseline_scan_id: str = Field(min_length=1)
    current_scan_id: str = Field(min_length=1)
    shift_x_mm: float
    shift_z_mm: float
    registration_applied: bool
    matches: list[MatchedDefect]
    verdict: ComparisonVerdict
