"""U7: part history repository (SQLite metadata + NPZ arrays)."""

from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.ascan import FMCMatrix
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.defect import DetectionResult
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.scan import PartInfo
from aerosafe.platform.db import repository
from aerosafe.platform.db.engine import init_db, make_engine, make_session_factory
from aerosafe.platform.db.models import UltrasoundScanRow
from aerosafe.ultrasound.calibration import build_calibration
from aerosafe.ultrasound.detection import (
    calibrate_detection_threshold,
    detect_from_fmc,
    reconstruct_for_detection,
)
from aerosafe.ultrasound.imaging import make_image_grid
from aerosafe.ultrasound.sim import PointScatterer, SyntheticFMCSource, SyntheticScene

PIPELINE_SETTINGS = Settings()
GEOMETRY = ArrayGeometry(n_elements=8, pitch_mm=5.0)
BACKWALL_MM = 30.0
X_GRID_MM, Z_GRID_MM = make_image_grid(GEOMETRY, z_min_mm=0.0, z_max_mm=30.0, pixel_mm=0.5)
T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def acquire(scatterers: list[PointScatterer], seed: int = 0) -> FMCMatrix:
    source = SyntheticFMCSource(
        GEOMETRY,
        SyntheticScene(scatterers=scatterers, backwall_depth_mm=BACKWALL_MM),
        sample_rate_hz=PIPELINE_SETTINGS.ultrasound.adc_sample_rate_hz,
        n_samples=2048,
        noise_snr_db=30.0,
        seed=seed,
    )
    return source.acquire_fmc()


@cache
def u6_scan() -> tuple[FMCMatrix, SliceImage, DetectionResult, CalibrationParams]:
    """A real U6 pipeline result on synthetic data: one scatterer at (3, 14)."""
    base = build_calibration(
        sound_speed_m_s=PIPELINE_SETTINGS.ultrasound.sound_speed_m_s,
        electronics_delay_s=0.0,
        source="synthetic reference",
        settings=PIPELINE_SETTINGS,
    )
    clean = reconstruct_for_detection(
        acquire([], seed=100),
        GEOMETRY,
        base,
        PIPELINE_SETTINGS,
        backwall_depth_mm=BACKWALL_MM,
        x_grid_mm=X_GRID_MM,
        z_grid_mm=Z_GRID_MM,
    )
    threshold = calibrate_detection_threshold(
        [clean], backwall_depth_mm=BACKWALL_MM, settings=PIPELINE_SETTINGS, params=base
    )
    params = base.model_copy(update={"detection_threshold": threshold})
    fmc = acquire([PointScatterer(x_mm=3.0, z_mm=14.0, reflectivity=0.8)])
    image, detection = detect_from_fmc(
        fmc,
        GEOMETRY,
        params,
        PIPELINE_SETTINGS,
        backwall_depth_mm=BACKWALL_MM,
        x_grid_mm=X_GRID_MM,
        z_grid_mm=Z_GRID_MM,
        image_ref="synthetic-slice",
        position_index=2,
    )
    return fmc, image, detection, params


def store_settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", db_path=tmp_path / "db" / "aerosafe.db")


def open_session(settings: Settings) -> Session:
    engine = make_engine(settings)
    init_db(engine)
    return make_session_factory(engine)()


def add_part(session: Session, part_id: str) -> PartInfo:
    return repository.create_part(
        session, PartInfo(part_id=part_id, description=f"spar fitting {part_id}", created_at=T0)
    )


def save(
    session: Session,
    settings: Settings,
    part_id: str,
    *,
    hours: int = 0,
    with_fmc: bool = False,
) -> str:
    fmc, image, detection, calibration = u6_scan()
    return repository.save_scan(
        session,
        settings,
        part_id=part_id,
        scanned_at=T0 + timedelta(hours=hours),
        image=image,
        detection=detection,
        calibration=calibration,
        source="sim",
        position_index=image.position_index,
        fmc=fmc if with_fmc else None,
        ambient_temp_c=21.5,
        notes="synthetic scan",
    )


def test_round_trip_keeps_every_field(tmp_path: Path) -> None:
    settings = store_settings(tmp_path)
    session = open_session(settings)
    add_part(session, "P-1")
    scan_id = save(session, settings, "P-1")
    _, image, detection, calibration = u6_scan()
    assert len(detection.defects) == 1

    stored = repository.get_scan(session, scan_id)
    assert stored.scan_id == scan_id
    assert stored.part_id == "P-1"
    assert stored.scanned_at == T0
    assert stored.position_index == 2
    assert stored.source == "sim"
    assert stored.ambient_temp_c == 21.5
    assert stored.notes == "synthetic scan"
    assert stored.is_baseline is False
    assert stored.has_fmc is False
    assert stored.detection == detection
    assert stored.calibration == calibration
    assert Settings().ultrasound.model_validate_json(stored.processing_json) == (
        settings.ultrasound
    )

    loaded = repository.load_slice(session, settings, scan_id)
    np.testing.assert_array_equal(loaded.amplitudes, image.amplitudes)
    np.testing.assert_array_equal(loaded.x_grid_mm, image.x_grid_mm)
    np.testing.assert_array_equal(loaded.z_grid_mm, image.z_grid_mm)
    assert loaded.position_index == image.position_index

    row = session.get(UltrasoundScanRow, scan_id)
    assert row is not None
    assert (settings.data_dir / row.slice_npz_path).is_file()
    assert row.slice_npz_path == f"scans/P-1/{scan_id}/slice.npz"


def test_history_reopens_after_restart_without_instrument(tmp_path: Path) -> None:
    settings = store_settings(tmp_path)
    first = open_session(settings)
    add_part(first, "P-1")
    scan_id = save(first, settings, "P-1")
    repository.set_baseline(first, "P-1", scan_id)
    first.close()

    restarted = open_session(store_settings(tmp_path))
    baseline = repository.get_baseline(restarted, "P-1")
    assert baseline is not None
    assert baseline.scan_id == scan_id
    assert baseline.calibration == u6_scan()[3]
    assert repository.get_part(restarted, "P-1") is not None
    image = repository.load_slice(restarted, settings, scan_id)
    np.testing.assert_array_equal(image.amplitudes, u6_scan()[1].amplitudes)


def test_baseline_is_chosen_by_operator_only(tmp_path: Path) -> None:
    settings = store_settings(tmp_path)
    session = open_session(settings)
    add_part(session, "P-1")
    add_part(session, "P-2")
    first = save(session, settings, "P-1", hours=0)
    second = save(session, settings, "P-1", hours=1)
    foreign = save(session, settings, "P-2")
    assert repository.get_baseline(session, "P-1") is None

    assert repository.set_baseline(session, "P-1", first).is_baseline
    baseline = repository.get_baseline(session, "P-1")
    assert baseline is not None
    assert baseline.scan_id == first

    repository.set_baseline(session, "P-1", second)
    baseline = repository.get_baseline(session, "P-1")
    assert baseline is not None
    assert baseline.scan_id == second
    n_baselines = session.scalar(
        select(func.count())
        .select_from(UltrasoundScanRow)
        .where(UltrasoundScanRow.part_id == "P-1", UltrasoundScanRow.is_baseline.is_(True))
    )
    assert n_baselines == 1
    assert repository.get_scan(session, first).is_baseline is False

    with pytest.raises(ValueError, match="belongs to part 'P-2'"):
        repository.set_baseline(session, "P-1", foreign)
    with pytest.raises(repository.NotFoundError):
        repository.set_baseline(session, "P-1", "no-such-scan")
    assert repository.get_baseline(session, "P-2") is None


def test_parts_are_isolated_and_newest_first(tmp_path: Path) -> None:
    settings = store_settings(tmp_path)
    session = open_session(settings)
    add_part(session, "A")
    add_part(session, "B")
    a_old = save(session, settings, "A", hours=0)
    a_new = save(session, settings, "A", hours=5)
    b_scan = save(session, settings, "B", hours=3)
    scans_a = repository.list_scans(session, "A")
    assert [scan.scan_id for scan in scans_a] == [a_new, a_old]
    assert b_scan not in {scan.scan_id for scan in scans_a}
    assert [scan.scan_id for scan in repository.list_scans(session, "B")] == [b_scan]
    assert [part.part_id for part in repository.list_parts(session)] == ["A", "B"]


def test_fmc_npz_round_trip(tmp_path: Path) -> None:
    settings = store_settings(tmp_path)
    session = open_session(settings)
    add_part(session, "P-1")
    with_fmc = save(session, settings, "P-1", with_fmc=True)
    without_fmc = save(session, settings, "P-1")
    original = u6_scan()[0]
    restored = repository.load_fmc(session, settings, with_fmc)
    assert restored is not None
    assert repository.get_scan(session, with_fmc).has_fmc
    assert restored.n_elements == original.n_elements
    assert restored.sample_rate_hz == original.sample_rate_hz
    for before, after in zip(original.ascans, restored.ascans, strict=True):
        assert (after.element_tx, after.element_rx) == (before.element_tx, before.element_rx)
        np.testing.assert_array_equal(after.samples, before.samples)
        assert after.timestamp == before.timestamp
    assert repository.load_fmc(session, settings, without_fmc) is None


def test_duplicate_part_and_unknown_part_are_rejected(tmp_path: Path) -> None:
    settings = store_settings(tmp_path)
    session = open_session(settings)
    add_part(session, "P-1")
    with pytest.raises(repository.PartExistsError):
        add_part(session, "P-1")
    with pytest.raises(repository.NotFoundError, match="part 'nope' not found"):
        save(session, settings, "nope")
    with pytest.raises(repository.NotFoundError):
        repository.get_scan(session, "no-such-scan")
    assert repository.get_part(session, "nope") is None
