"""U8: registration, defect matching, growth significance, track and forecast."""

import itertools
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.defect import Defect, DetectionResult
from aerosafe.contracts.growth import MatchedDefect, TrackPoint
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.scan import PartInfo
from aerosafe.platform import growth
from aerosafe.platform.db import repository
from conftest import Scatterer, SyntheticPipeline

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
SETTINGS = Settings()
SECOND_DEFECT: tuple[Scatterer, ...] = ((-8.0, 20.0, 0.3),)
History = tuple[Settings, Session]


def defect(size_mm: float, *, risk: float = 40.0, x_mm: float = 0.0) -> Defect:
    return Defect(x_mm=x_mm, depth_mm=14.0, size_mm=size_mm, peak_amplitude=10.0, risk_score=risk)


def detection(*defects: Defect) -> DetectionResult:
    return DetectionResult(defects=list(defects), image_ref="unit", detected_at=T0)


def add_part(session: Session, part_id: str) -> None:
    repository.create_part(
        session, PartInfo(part_id=part_id, description="spar fitting", created_at=T0)
    )


def store(
    history: History,
    pipeline: SyntheticPipeline,
    part_id: str,
    scene: tuple[Scatterer, ...],
    *,
    seed: int = 0,
    hours: int = 0,
) -> str:
    settings, session = history
    image, result, calibration = pipeline.scan(scene, seed)
    return repository.save_scan(
        session,
        settings,
        part_id=part_id,
        scanned_at=T0 + timedelta(hours=hours),
        image=image,
        detection=result,
        calibration=calibration,
        source="sim",
        position_index=image.position_index,
        notes="synthetic",
    )


def only_pair(matches: list[MatchedDefect]) -> MatchedDefect:
    pairs = [m for m in matches if m.status in ("stable", "growing")]
    assert len(pairs) == 1, [m.status for m in matches]
    return pairs[0]


# --- registration ------------------------------------------------------------------------


def test_registration_recovers_lateral_shift(pipeline: SyntheticPipeline) -> None:
    baseline, _, _ = pipeline.scan(pipeline.crack(2), seed=1)
    current, _, _ = pipeline.scan(pipeline.crack(2, shift_x_mm=1.4), seed=2)
    shift_x_mm, shift_z_mm = growth.register_images(current, baseline, SETTINGS)
    assert shift_x_mm == pytest.approx(1.4, abs=0.3)
    assert abs(shift_z_mm) < 0.3


def test_registration_rejects_different_grids(pipeline: SyntheticPipeline) -> None:
    image, _, _ = pipeline.scan(pipeline.crack(2), seed=1)
    other = SliceImage(
        amplitudes=image.amplitudes,
        x_grid_mm=image.x_grid_mm + 0.1,
        z_grid_mm=image.z_grid_mm,
        position_index=0,
    )
    with pytest.raises(ValueError, match="x_grid_mm"):
        growth.register_images(other, image, SETTINGS)
    cropped = SliceImage(
        amplitudes=image.amplitudes[:, :-1],
        x_grid_mm=image.x_grid_mm[:-1],
        z_grid_mm=image.z_grid_mm,
        position_index=0,
    )
    with pytest.raises(ValueError, match="shapes differ"):
        growth.register_images(cropped, image, SETTINGS)


# --- matching ----------------------------------------------------------------------------


def test_shifted_defect_is_matched_not_new(pipeline: SyntheticPipeline) -> None:
    base_image, base_det, _ = pipeline.scan(pipeline.crack(2), seed=1)
    cur_image, cur_det, _ = pipeline.scan(pipeline.crack(2, shift_x_mm=1.4), seed=2)
    shift = growth.register_images(cur_image, base_image, SETTINGS)
    matches = growth.match_defects(base_det, cur_det, shift=shift, settings=SETTINGS)
    pair = only_pair(matches)
    assert pair.status == "stable"
    assert pair.distance_mm is not None
    assert pair.distance_mm < 0.5
    assert [m.status for m in matches] == ["stable"]
    assert growth.comparison_verdict(matches, SETTINGS) == "ok"


def test_added_defect_is_new_and_missing_one_is_gone(pipeline: SyntheticPipeline) -> None:
    one_image, one_det, _ = pipeline.scan(pipeline.crack(2), seed=1)
    two_image, two_det, _ = pipeline.scan(pipeline.crack(2, shift_x_mm=1.4) + SECOND_DEFECT, 2)
    assert len(one_det.defects) == 1
    assert len(two_det.defects) == 2

    shift = growth.register_images(two_image, one_image, SETTINGS)
    assert shift[0] == pytest.approx(1.4, abs=0.3)
    added = growth.match_defects(one_det, two_det, shift=shift, settings=SETTINGS)
    assert sorted(m.status for m in added) == ["new", "stable"]
    new = next(m for m in added if m.status == "new")
    assert new.current_defect is not None
    assert new.current_defect.x_mm == pytest.approx(-8.0, abs=1.0)
    assert growth.comparison_verdict(added, SETTINGS) == "watch"

    back = growth.register_images(one_image, two_image, SETTINGS)
    removed = growth.match_defects(two_det, one_det, shift=back, settings=SETTINGS)
    assert sorted(m.status for m in removed) == ["gone", "stable"]
    assert growth.comparison_verdict(removed, SETTINGS) == "ok"


def test_greedy_matching_respects_distance_threshold() -> None:
    far = growth.match_defects(
        detection(defect(2.0, x_mm=0.0)),
        detection(defect(2.0, x_mm=3.5)),
        shift=(0.0, 0.0),
        settings=SETTINGS,
    )
    assert [m.status for m in far] == ["new", "gone"]
    shifted = growth.match_defects(
        detection(defect(2.0, x_mm=0.0)),
        detection(defect(2.0, x_mm=3.5)),
        shift=(3.0, 0.0),
        settings=SETTINGS,
    )
    assert [m.status for m in shifted] == ["stable"]
    assert shifted[0].distance_mm == pytest.approx(0.5)


def test_matched_defect_status_must_fit_the_defects() -> None:
    with pytest.raises(ValidationError):
        MatchedDefect(baseline_defect=defect(1.0), current_defect=None, distance_mm=None,
                      status="new")  # fmt: skip
    with pytest.raises(ValidationError):
        MatchedDefect(baseline_defect=defect(1.0), current_defect=defect(1.0), distance_mm=None,
                      status="stable")  # fmt: skip


# --- significance and verdict ------------------------------------------------------------


def test_significant_growth_floor_and_repeatability() -> None:
    assert not growth.significant_growth(2.0, 2.4, None, SETTINGS)
    assert growth.significant_growth(2.0, 2.6, None, SETTINGS)
    # cv 0.2: spread 3 * 0.2 * 2.0 = 1.2 mm replaces the 0.5 mm floor
    assert not growth.significant_growth(2.0, 3.0, 0.2, SETTINGS)
    assert growth.significant_growth(2.0, 3.3, 0.2, SETTINGS)
    assert not growth.significant_growth(2.0, 1.0, None, SETTINGS)


def test_repeat_scan_with_other_noise_is_stable(pipeline: SyntheticPipeline) -> None:
    base_image, base_det, _ = pipeline.scan(pipeline.crack(3), seed=3)
    cur_image, cur_det, _ = pipeline.scan(pipeline.crack(3), seed=4)
    shift = growth.register_images(cur_image, base_image, SETTINGS)
    matches = growth.match_defects(base_det, cur_det, shift=shift, settings=SETTINGS)
    pair = only_pair(matches)
    assert pair.status == "stable"
    assert pair.baseline_defect is not None
    assert pair.current_defect is not None
    assert abs(pair.current_defect.size_mm - pair.baseline_defect.size_mm) < 0.5
    assert growth.comparison_verdict(matches, SETTINGS) == "ok"


def test_verdict_rule() -> None:
    def growing(current: Defect) -> MatchedDefect:
        return MatchedDefect(
            baseline_defect=defect(1.0), current_defect=current, distance_mm=0.1, status="growing"
        )

    new_risky = MatchedDefect(
        baseline_defect=None, current_defect=defect(2.0, risk=100.0), distance_mm=None, status="new"
    )
    assert growth.comparison_verdict([], SETTINGS) == "ok"
    assert growth.comparison_verdict([new_risky], SETTINGS) == "watch"
    assert growth.comparison_verdict([growing(defect(3.0))], SETTINGS) == "watch"
    assert growth.comparison_verdict([growing(defect(3.0, risk=100.0))], SETTINGS) == "stop"
    assert growth.comparison_verdict([growing(defect(10.0))], SETTINGS) == "stop"


# --- history: growth series, comparison, track, forecast ----------------------------------


def test_growing_crack_series(history: History, pipeline: SyntheticPipeline) -> None:
    settings, session = history
    add_part(session, "P-1")
    scan_ids = [
        store(history, pipeline, "P-1", pipeline.crack(n), seed=10 + n, hours=n)
        for n in (1, 2, 3, 4)
    ]
    repository.set_baseline(session, "P-1", scan_ids[0])

    report = growth.compare_scans(session, settings, "P-1", current_scan_id=scan_ids[-1])
    assert report.baseline_scan_id == scan_ids[0]
    assert report.registration_applied
    pair = only_pair(report.matches)
    assert pair.status == "growing"
    assert report.verdict == "watch"

    track = growth.build_track(session, settings, "P-1", around_x_mm=0.0, around_depth_mm=14.0)
    assert [point.scan_id for point in track] == scan_ids
    sizes_mm = [point.size_mm for point in track]
    assert all(b > a for a, b in itertools.pairwise(sizes_mm))

    result = growth.forecast(track, settings)
    slope, _ = np.polyfit(np.arange(len(sizes_mm)), sizes_mm, 1)
    expected = math.ceil((settings.ultrasound.critical_size_mm - sizes_mm[-1]) / slope)
    assert result.scans_to_critical is not None
    assert abs(result.scans_to_critical - expected) <= 1
    assert result.slope_mm_per_scan == pytest.approx(slope)
    assert result.n_points == 4
    assert "4 сканам" in result.reason

    two = growth.forecast(track[:2], settings)
    assert two.scans_to_critical is None
    assert two.reason == "накапливаем историю: 2 из 3 сканов"


def test_forecast_of_a_stable_defect_gives_no_number(
    history: History, pipeline: SyntheticPipeline
) -> None:
    settings, session = history
    add_part(session, "P-1")
    for seed in (20, 21, 22):
        store(history, pipeline, "P-1", pipeline.crack(2), seed=seed, hours=seed)
    track = growth.build_track(session, settings, "P-1", around_x_mm=0.0, around_depth_mm=14.0)
    assert len(track) == 3
    result = growth.forecast(track, settings)
    assert result.scans_to_critical is None
    assert result.reason.startswith("размер стабилен")


def test_forecast_needs_min_points_even_for_fast_growth() -> None:
    points = [
        TrackPoint(
            scan_id=f"s{k}",
            scanned_at=T0 + timedelta(days=k),
            size_mm=size,
            peak_amplitude=1.0,
            risk_score=10.0,
        )
        for k, size in enumerate((1.0, 5.0))
    ]
    result = growth.forecast(points, SETTINGS)
    assert result.scans_to_critical is None
    assert result.reason == "накапливаем историю: 2 из 3 сканов"
    assert growth.forecast([], SETTINGS).reason == "накапливаем историю: 0 из 3 сканов"


def test_track_ignores_other_parts(history: History, pipeline: SyntheticPipeline) -> None:
    settings, session = history
    add_part(session, "A")
    add_part(session, "B")
    own = store(history, pipeline, "A", pipeline.crack(1), seed=30, hours=0)
    for n in (2, 3, 4):
        store(history, pipeline, "B", pipeline.crack(n), seed=30 + n, hours=n)

    track = growth.build_track(session, settings, "A", around_x_mm=0.0, around_depth_mm=14.0)
    assert [point.scan_id for point in track] == [own]
    assert (
        len(growth.build_track(session, settings, "B", around_x_mm=0.0, around_depth_mm=14.0)) == 3
    )
    far = growth.build_track(session, settings, "A", around_x_mm=12.0, around_depth_mm=14.0)
    assert far == []
    with pytest.raises(repository.NotFoundError):
        growth.build_track(session, settings, "nope", around_x_mm=0.0, around_depth_mm=14.0)


def test_comparison_needs_operator_baseline_and_same_part(
    history: History, pipeline: SyntheticPipeline
) -> None:
    settings, session = history
    add_part(session, "A")
    add_part(session, "B")
    scan_a = store(history, pipeline, "A", pipeline.crack(2), seed=1)
    scan_b = store(history, pipeline, "B", pipeline.crack(2), seed=2)

    with pytest.raises(growth.BaselineMissingError, match="оператор не выбрал эталон"):
        growth.compare_scans(session, settings, "A", current_scan_id=scan_a)
    assert repository.get_baseline(session, "A") is None  # never chosen automatically

    repository.set_baseline(session, "A", scan_a)
    with pytest.raises(growth.ScanNotInPartError):
        growth.compare_scans(session, settings, "A", current_scan_id=scan_b)
    with pytest.raises(repository.NotFoundError):
        growth.compare_scans(session, settings, "A", current_scan_id="nope")
    with pytest.raises(repository.NotFoundError):
        growth.compare_scans(session, settings, "nope", current_scan_id=scan_a)

    same = growth.compare_scans(session, settings, "A", current_scan_id=scan_a)
    assert [m.status for m in same.matches] == ["stable"]
    assert same.verdict == "ok"
