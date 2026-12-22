"""U8: comparison of a scan with the operator's baseline, growth track and forecast.

The spot width ``size_mm`` is the growth measure. Peak amplitude and risk are reported for
reference only: absolute amplitudes of different scans are not a growth criterion, because
the coupling of each scan is not known.
"""

import logging
import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.defect import Defect, DetectionResult
from aerosafe.contracts.growth import (
    ComparisonReport,
    ComparisonVerdict,
    GrowthForecast,
    MatchedDefect,
    TrackPoint,
)
from aerosafe.contracts.image import SliceImage
from aerosafe.platform.db import repository

logger = logging.getLogger(__name__)

RISK_MAX = 100.0


class BaselineMissingError(ValueError):
    """The operator has not chosen a baseline for the part; it is never chosen automatically."""


class ScanNotInPartError(ValueError):
    """The scan belongs to another part: scans of other parts are never compared."""


class GridMismatchError(ValueError):
    """The two slices are not on the same grid, the shift between them is undefined."""


# --- registration -------------------------------------------------------------------------


def _grid_step_mm(grid_mm: NDArray[np.float64], name: str) -> float:
    if grid_mm.size < 2:
        return 0.0
    steps = np.diff(grid_mm)
    step = float(steps[0])
    if not np.allclose(steps, step, rtol=1e-6, atol=1e-9):
        raise GridMismatchError(f"{name} is not uniform, phase correlation needs a uniform grid")
    return step


def _foreground(amplitudes: NDArray[np.float32], floor_frac: float) -> NDArray[np.float64]:
    image = amplitudes.astype(np.float64)
    peak = float(image.max())
    if peak <= 0.0:
        raise ValueError("slice has no positive amplitude, nothing to register")
    foreground = np.maximum(image - floor_frac * peak, 0.0)
    if not np.any(foreground > 0.0):
        raise ValueError("slice is flat, nothing to register")
    return foreground


def _subpixel(values: tuple[float, float, float]) -> float:
    """Vertex of the parabola through three equally spaced points, relative to the middle."""
    left, centre, right = values
    denominator = left - 2.0 * centre + right
    if denominator == 0.0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))


def register_images(
    current: SliceImage, baseline: SliceImage, settings: Settings
) -> tuple[float, float]:
    """Shift of ``current`` relative to ``baseline``: ``(shift_x_mm, shift_z_mm)``.

    Phase correlation on the bright indications: each slice keeps ``max(a - f * max, 0)``
    with ``f = registration_floor_frac`` (the static background would otherwise dominate
    the whitened spectrum), then the normalised cross-spectrum is inverted and its peak is
    refined by a three-point parabola on each axis. The grids must be identical.
    """
    if current.amplitudes.shape != baseline.amplitudes.shape:
        raise GridMismatchError(
            f"slice shapes differ: {current.amplitudes.shape} vs {baseline.amplitudes.shape}"
        )
    for name, grid_a, grid_b in (
        ("x_grid_mm", current.x_grid_mm, baseline.x_grid_mm),
        ("z_grid_mm", current.z_grid_mm, baseline.z_grid_mm),
    ):
        if not np.allclose(grid_a, grid_b, rtol=0.0, atol=1e-9):
            raise GridMismatchError(f"{name} of the two slices differ")
    step_x_mm = _grid_step_mm(current.x_grid_mm, "x_grid_mm")
    step_z_mm = _grid_step_mm(current.z_grid_mm, "z_grid_mm")

    floor_frac = settings.ultrasound.registration_floor_frac
    spectrum_current = np.fft.fft2(_foreground(current.amplitudes, floor_frac))
    spectrum_baseline = np.fft.fft2(_foreground(baseline.amplitudes, floor_frac))
    cross = spectrum_current * np.conj(spectrum_baseline)
    magnitude = np.abs(cross)
    cross = cross / np.maximum(magnitude, 1e-12 * float(magnitude.max()))
    correlation = np.real(np.fft.ifft2(cross))

    n_z, n_x = correlation.shape
    iz, ix = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    offset_z = _subpixel(
        (
            float(correlation[(iz - 1) % n_z, ix]),
            float(correlation[iz, ix]),
            float(correlation[(iz + 1) % n_z, ix]),
        )
    )
    offset_x = _subpixel(
        (
            float(correlation[iz, (ix - 1) % n_x]),
            float(correlation[iz, ix]),
            float(correlation[iz, (ix + 1) % n_x]),
        )
    )
    shift_z = iz + offset_z
    shift_x = ix + offset_x
    if shift_z > n_z / 2:
        shift_z -= n_z
    if shift_x > n_x / 2:
        shift_x -= n_x
    return float(shift_x * step_x_mm), float(shift_z * step_z_mm)


# --- matching and significance -----------------------------------------------------------


def significant_growth(
    baseline_size_mm: float,
    current_size_mm: float,
    repeatability_cv: float | None,
    settings: Settings,
) -> bool:
    """Growth is real only above ``max(growth_min_delta_mm, k * cv * baseline_size)``.

    ``repeatability_cv = None`` (not measured) counts as 0: the absolute floor remains.
    """
    us = settings.ultrasound
    spread_mm = us.growth_significance_factor * (repeatability_cv or 0.0) * baseline_size_mm
    return current_size_mm - baseline_size_mm > max(us.growth_min_delta_mm, spread_mm)


def match_defects(
    baseline: DetectionResult,
    current: DetectionResult,
    *,
    shift: tuple[float, float],
    settings: Settings,
    repeatability_cv: float | None = None,
) -> list[MatchedDefect]:
    """Pair defects of two scans of the same part.

    Current positions are first moved back by the registration ``shift`` (x, z); then the
    closest pairs within ``max_match_distance_mm`` are taken greedily. Order of the result:
    pairs (by distance), then ``new``, then ``gone``.
    """
    shift_x_mm, shift_z_mm = shift
    max_distance_mm = settings.ultrasound.max_match_distance_mm
    candidates: list[tuple[float, int, int]] = []
    for i_base, base_defect in enumerate(baseline.defects):
        for i_cur, cur_defect in enumerate(current.defects):
            distance_mm = math.hypot(
                cur_defect.x_mm - shift_x_mm - base_defect.x_mm,
                cur_defect.depth_mm - shift_z_mm - base_defect.depth_mm,
            )
            if distance_mm <= max_distance_mm:
                candidates.append((distance_mm, i_base, i_cur))
    candidates.sort()

    used_base: set[int] = set()
    used_cur: set[int] = set()
    matches: list[MatchedDefect] = []
    for distance_mm, i_base, i_cur in candidates:
        if i_base in used_base or i_cur in used_cur:
            continue
        used_base.add(i_base)
        used_cur.add(i_cur)
        base_defect = baseline.defects[i_base]
        cur_defect = current.defects[i_cur]
        growing = significant_growth(
            base_defect.size_mm, cur_defect.size_mm, repeatability_cv, settings
        )
        matches.append(
            MatchedDefect(
                baseline_defect=base_defect,
                current_defect=cur_defect,
                distance_mm=distance_mm,
                status="growing" if growing else "stable",
            )
        )
    matches.extend(
        MatchedDefect(baseline_defect=None, current_defect=defect, distance_mm=None, status="new")
        for i_cur, defect in enumerate(current.defects)
        if i_cur not in used_cur
    )
    matches.extend(
        MatchedDefect(baseline_defect=defect, current_defect=None, distance_mm=None, status="gone")
        for i_base, defect in enumerate(baseline.defects)
        if i_base not in used_base
    )
    return matches


def comparison_verdict(matches: Sequence[MatchedDefect], settings: Settings) -> ComparisonVerdict:
    """``stop``: a growing defect at or above ``critical_size_mm`` or with risk 100;
    ``watch``: any ``new`` or ``growing``; ``ok``: everything else (stable, gone, none)."""
    critical_mm = settings.ultrasound.critical_size_mm
    for match in matches:
        defect = match.current_defect
        if (
            match.status == "growing"
            and defect is not None
            and (defect.size_mm >= critical_mm or defect.risk_score >= RISK_MAX)
        ):
            return "stop"
    if any(match.status in ("new", "growing") for match in matches):
        return "watch"
    return "ok"


# --- comparison with the baseline ---------------------------------------------------------


def compare_scans(
    session: Session, settings: Settings, part_id: str, *, current_scan_id: str
) -> ComparisonReport:
    """Current scan against the baseline the operator chose for the same part.

    Raises ``repository.NotFoundError`` for an unknown part or scan, ``ScanNotInPartError``
    for a scan of another part, ``BaselineMissingError`` when no baseline is chosen.
    Registration is applied only when both slices have defects; the repeatability spread is
    taken from the calibration of the current scan.
    """
    if repository.get_part(session, part_id) is None:
        raise repository.NotFoundError(f"part '{part_id}' not found")
    current = repository.get_scan(session, current_scan_id)
    if current.part_id != part_id:
        raise ScanNotInPartError(
            f"scan '{current_scan_id}' belongs to part '{current.part_id}', not '{part_id}'"
        )
    baseline = repository.get_baseline(session, part_id)
    if baseline is None:
        raise BaselineMissingError(
            f"оператор не выбрал эталон для детали '{part_id}', сравнение невозможно"
        )

    current_image = repository.load_slice(session, settings, current.scan_id)
    baseline_image = repository.load_slice(session, settings, baseline.scan_id)
    registration_applied = bool(current.detection.defects) and bool(baseline.detection.defects)
    if registration_applied:
        shift = register_images(current_image, baseline_image, settings)
    else:
        if current_image.amplitudes.shape != baseline_image.amplitudes.shape:
            raise GridMismatchError("slices of the two scans are on different grids")
        shift = (0.0, 0.0)

    matches = match_defects(
        baseline.detection,
        current.detection,
        shift=shift,
        settings=settings,
        repeatability_cv=current.calibration.repeatability_cv,
    )
    verdict = comparison_verdict(matches, settings)
    logger.info(
        "part %s: scan %s vs baseline %s, shift (%.2f, %.2f) mm, verdict %s",
        part_id,
        current.scan_id,
        baseline.scan_id,
        shift[0],
        shift[1],
        verdict,
    )
    return ComparisonReport(
        part_id=part_id,
        baseline_scan_id=baseline.scan_id,
        current_scan_id=current.scan_id,
        shift_x_mm=shift[0],
        shift_z_mm=shift[1],
        registration_applied=registration_applied,
        matches=matches,
        verdict=verdict,
    )


# --- growth track and forecast ------------------------------------------------------------


def _nearest(
    defects: Sequence[Defect], x_mm: float, depth_mm: float, radius_mm: float
) -> Defect | None:
    best: Defect | None = None
    best_distance_mm = radius_mm
    for defect in defects:
        distance_mm = math.hypot(defect.x_mm - x_mm, defect.depth_mm - depth_mm)
        if distance_mm <= best_distance_mm:
            best, best_distance_mm = defect, distance_mm
    return best


def build_track(
    session: Session,
    settings: Settings,
    part_id: str,
    *,
    around_x_mm: float,
    around_depth_mm: float,
) -> list[TrackPoint]:
    """History of the defect near ``(around_x_mm, around_depth_mm)``, oldest first.

    Only scans of ``part_id``; in each, the nearest defect within ``max_match_distance_mm``
    of the point (no registration: the point is in the coordinates of the part). Scans
    without such a defect give no point.
    """
    if repository.get_part(session, part_id) is None:
        raise repository.NotFoundError(f"part '{part_id}' not found")
    radius_mm = settings.ultrasound.max_match_distance_mm
    points: list[TrackPoint] = []
    for scan in sorted(repository.list_scans(session, part_id), key=lambda s: s.scanned_at):
        defect = _nearest(scan.detection.defects, around_x_mm, around_depth_mm, radius_mm)
        if defect is None:
            continue
        points.append(
            TrackPoint(
                scan_id=scan.scan_id,
                scanned_at=scan.scanned_at,
                size_mm=defect.size_mm,
                peak_amplitude=defect.peak_amplitude,
                risk_score=defect.risk_score,
            )
        )
    return points


def forecast(points: Sequence[TrackPoint], settings: Settings) -> GrowthForecast:
    """Linear regression of ``size_mm`` on the scan number; scans left to ``critical_size_mm``.

    No number from fewer than ``forecast_min_points`` scans, and none when the slope is not
    positive or the growth from the first to the last point is not significant.
    """
    us = settings.ultrasound
    n_points = len(points)
    if n_points < us.forecast_min_points:
        return GrowthForecast(
            slope_mm_per_scan=0.0,
            scans_to_critical=None,
            n_points=n_points,
            reason=f"накапливаем историю: {n_points} из {us.forecast_min_points} сканов",
        )
    sizes_mm = np.array([point.size_mm for point in points], dtype=np.float64)
    slope, _ = np.polyfit(np.arange(n_points, dtype=np.float64), sizes_mm, 1)
    slope_mm_per_scan = float(slope)
    first_mm, last_mm = float(sizes_mm[0]), float(sizes_mm[-1])
    if slope_mm_per_scan <= 0.0 or not significant_growth(first_mm, last_mm, None, settings):
        return GrowthForecast(
            slope_mm_per_scan=slope_mm_per_scan,
            scans_to_critical=None,
            n_points=n_points,
            reason=(
                f"размер стабилен: {first_mm:.1f} мм в начале, {last_mm:.1f} мм сейчас, "
                f"порог значимости {us.growth_min_delta_mm:.1f} мм"
            ),
        )
    scans_to_critical = max(0, math.ceil((us.critical_size_mm - last_mm) / slope_mm_per_scan))
    return GrowthForecast(
        slope_mm_per_scan=slope_mm_per_scan,
        scans_to_critical=scans_to_critical,
        n_points=n_points,
        reason=(
            f"рост {slope_mm_per_scan:.2f} мм за скан по {n_points} сканам: "
            f"{last_mm:.1f} мм сейчас, до {us.critical_size_mm:.1f} мм примерно "
            f"{scans_to_critical} сканов"
        ),
    )
