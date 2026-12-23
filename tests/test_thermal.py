"""U9: simulated thermal camera, hot zones over the air, fusion with ultrasound, migration."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.defect import Defect, DetectionResult
from aerosafe.contracts.fusion import ThermalFusion, ThermalZone
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.scan import PartInfo
from aerosafe.contracts.thermal import ThermalFrame
from aerosafe.hal import SimThermalCamera, ThermalCamera
from aerosafe.platform.db import repository
from aerosafe.platform.db.engine import make_engine
from aerosafe.platform.thermal import (
    AmbientMissingError,
    analyse_frame,
    find_hot_zones,
    fuse_channels,
)
from aerosafe.ultrasound.calibration import build_calibration
from conftest import HistoryOpener

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
SETTINGS = Settings()


def frame(
    spots: list[tuple[float, float]], *, ambient_temp_c: float = 22.0, seed: int = 1
) -> ThermalFrame:
    camera = SimThermalCamera(
        SETTINGS.thermal, hot_spots=spots, ambient_temp_c=ambient_temp_c, seed=seed
    )
    return camera.capture_frame()


def detection(*x_mm: float) -> DetectionResult:
    return DetectionResult(
        defects=[
            Defect(x_mm=x, depth_mm=14.0, size_mm=2.0, peak_amplitude=1.0, risk_score=30.0)
            for x in x_mm
        ],
        image_ref="thermal-test",
        detected_at=T0,
    )


def zone_at(x_mm: float) -> ThermalZone:
    return ThermalZone(
        row_px=10,
        col_px=15,
        height_px=3,
        width_px=3,
        n_px=9,
        max_delta_c=3.0,
        max_temp_c=25.0,
        x_mm=x_mm,
    )


# --- simulated camera ----------------------------------------------------------------------


def test_sim_camera_frame_shape_and_seed() -> None:
    camera = SimThermalCamera(SETTINGS.thermal, hot_spots=[(3.0, 3.0)], seed=5)
    assert isinstance(camera, ThermalCamera)
    first, second = camera.capture_frame(), camera.capture_frame()
    assert first.temps_c.shape == (24, 32)
    assert first.temps_c.dtype == np.float32
    assert first.ambient_temp_c == 22.0
    assert first.captured_at.tzinfo is not None
    np.testing.assert_array_equal(first.temps_c, second.temps_c)
    other = SimThermalCamera(SETTINGS.thermal, hot_spots=[(3.0, 3.0)], seed=6).capture_frame()
    assert not np.array_equal(first.temps_c, other.temps_c)
    with pytest.raises(ValueError, match="noise_std_c"):
        SimThermalCamera(SETTINGS.thermal, noise_std_c=-0.1)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_hot_spot_at_3_mm_gives_zone_centred_within_2_mm(seed: int) -> None:
    (zone,) = find_hot_zones(frame([(3.0, 3.0)], seed=seed), SETTINGS)
    assert abs(zone.x_mm - 3.0) <= 2.0
    assert zone.n_px >= SETTINGS.thermal.min_zone_px
    assert 2.0 <= zone.max_delta_c <= 3.5
    assert zone.max_temp_c == pytest.approx(22.0 + zone.max_delta_c)


def test_air_compensation_same_zones_at_5_and_25_c() -> None:
    cold = find_hot_zones(frame([(3.0, 3.0), (-20.0, 4.0)], ambient_temp_c=5.0), SETTINGS)
    warm = find_hot_zones(frame([(3.0, 3.0), (-20.0, 4.0)], ambient_temp_c=25.0), SETTINGS)
    assert len(cold) == len(warm) == 2
    for a, b in zip(cold, warm, strict=True):
        box_a = (a.row_px, a.col_px, a.height_px, a.width_px, a.n_px)
        assert box_a == (b.row_px, b.col_px, b.height_px, b.width_px, b.n_px)
        assert a.x_mm == pytest.approx(b.x_mm, abs=1e-6)
        assert a.max_delta_c == pytest.approx(b.max_delta_c, abs=1e-5)
    # the absolute temperatures differ by the air difference only
    assert warm[0].max_temp_c - cold[0].max_temp_c == pytest.approx(20.0, abs=1e-5)


@pytest.mark.parametrize("seed", range(20))
def test_noise_only_frame_has_no_zones(seed: int) -> None:
    assert find_hot_zones(frame([], seed=seed), SETTINGS) == []


def test_missing_air_temperature_is_an_error_not_zero() -> None:
    bare = ThermalFrame(
        temps_c=np.full((24, 32), 25.0, dtype=np.float32), captured_at=T0, ambient_temp_c=None
    )
    with pytest.raises(AmbientMissingError, match="ambient_temp_c"):
        find_hot_zones(bare, SETTINGS)


def test_small_zone_is_dropped() -> None:
    temps_c = np.full((24, 32), 20.0, dtype=np.float32)
    temps_c[5, 5] = temps_c[5, 6] = 30.0  # two pixels, min_zone_px is 3
    temps_c[15, 20:23] = 25.0  # three pixels
    small = ThermalFrame(temps_c=temps_c, captured_at=T0, ambient_temp_c=20.0)
    (zone,) = find_hot_zones(small, SETTINGS)
    assert (zone.row_px, zone.col_px, zone.height_px, zone.width_px) == (15, 20, 1, 3)
    assert zone.x_mm == pytest.approx(SETTINGS.thermal.col_to_x_mm(21.0))


# --- fusion ---------------------------------------------------------------------------------


def test_zone_at_defect_x_confirms_and_channels_agree() -> None:
    fusion = analyse_frame(frame([(3.0, 3.0)]), detection(3.4), SETTINGS)
    (check,) = fusion.checks
    assert check.confirmed is True
    assert check.nearest_zone_mm is not None
    assert check.nearest_zone_mm <= SETTINGS.thermal.agree_radius_mm
    assert fusion.result.channels_agree is True
    assert len(fusion.result.hot_zones) == 1
    assert fusion.result.overlay_path is None
    assert (fusion.scale_mm_per_px, fusion.offset_x_mm) == (2.5, -40.0)


def test_zone_20_mm_aside_does_not_confirm() -> None:
    fusion = analyse_frame(frame([(23.0, 3.0)]), detection(3.0), SETTINGS)
    (check,) = fusion.checks
    assert check.confirmed is False
    assert check.nearest_zone_mm == pytest.approx(20.0, abs=2.0)
    assert fusion.result.channels_agree is False


def test_one_unconfirmed_defect_breaks_agreement() -> None:
    fusion = fuse_channels(detection(3.0, 30.0), [zone_at(4.0)], SETTINGS)
    assert [check.confirmed for check in fusion.checks] == [True, False]
    assert fusion.result.channels_agree is False


def test_radius_boundary_is_inclusive_and_extra_zones_are_allowed() -> None:
    radius_mm = SETTINGS.thermal.agree_radius_mm
    fusion = fuse_channels(detection(0.0), [zone_at(radius_mm), zone_at(-30.0)], SETTINGS)
    assert fusion.checks[0].confirmed is True
    assert fusion.result.channels_agree is True


def test_empty_scene_and_empty_frame_agree() -> None:
    fusion = analyse_frame(frame([]), detection(), SETTINGS)
    assert fusion.checks == []
    assert fusion.zones == []
    assert fusion.result.channels_agree is True


def test_zone_without_defects_disagrees() -> None:
    fusion = fuse_channels(detection(), [zone_at(5.0)], SETTINGS)
    assert fusion.result.channels_agree is False


def test_no_zones_leaves_defect_unconfirmed() -> None:
    fusion = fuse_channels(detection(1.0), [], SETTINGS)
    assert fusion.checks[0].confirmed is False
    assert fusion.checks[0].nearest_zone_mm is None
    assert fusion.result.channels_agree is False


# --- storage --------------------------------------------------------------------------------


def calibration() -> CalibrationParams:
    return build_calibration(
        sound_speed_m_s=6320.0,
        electronics_delay_s=0.0,
        source="synthetic reference",
        settings=SETTINGS,
        detection_threshold=0.5,
    )


def save_demo_scan(
    session: Session,
    settings: Settings,
    found: DetectionResult,
    thermal_frame: ThermalFrame | None = None,
    fusion: ThermalFusion | None = None,
) -> str:
    if repository.get_part(session, "P-1") is None:
        repository.create_part(session, PartInfo(part_id="P-1", description="", created_at=T0))
    image = SliceImage(
        amplitudes=np.ones((3, 4), dtype=np.float32),
        x_grid_mm=np.linspace(-1.0, 1.0, 4),
        z_grid_mm=np.linspace(0.0, 2.0, 3),
        position_index=0,
    )
    return repository.save_scan(
        session,
        settings,
        part_id="P-1",
        scanned_at=T0,
        image=image,
        detection=found,
        calibration=calibration(),
        source="sim",
        position_index=0,
        thermal_frame=thermal_frame,
        thermal=fusion,
    )


def test_scan_with_thermal_roundtrip(history: tuple[Settings, Session]) -> None:
    settings, session = history
    found = detection(3.2, 25.0)
    thermal_frame = frame([(3.0, 3.0)])
    fusion = analyse_frame(thermal_frame, found, settings)
    scan_id = save_demo_scan(session, settings, found, thermal_frame, fusion)

    stored = repository.get_scan(session, scan_id)
    assert stored.has_thermal is True
    assert stored.channels_agree is False
    first, second = (defect.id for defect in found.defects)
    assert stored.thermal_confirms == {first: True, second: False}
    assert stored.ambient_temp_c == 22.0  # the air of the frame when none is given
    loaded = repository.load_thermal(session, settings, scan_id)
    assert loaded is not None
    np.testing.assert_array_equal(loaded.frame.temps_c, thermal_frame.temps_c)
    assert loaded.frame.captured_at == thermal_frame.captured_at
    assert loaded.frame.ambient_temp_c == 22.0
    assert loaded.fusion.zones == fusion.zones
    assert loaded.fusion.checks == fusion.checks
    assert loaded.fusion.result.channels_agree is False
    assert (settings.data_dir / "scans" / "P-1" / scan_id / "thermal.npz").is_file()


def test_thermal_frame_and_fusion_go_together(history: tuple[Settings, Session]) -> None:
    settings, session = history
    found = detection(3.0)
    thermal_frame = frame([(3.0, 3.0)])
    fusion = analyse_frame(thermal_frame, found, settings)
    with pytest.raises(ValueError, match="together"):
        save_demo_scan(session, settings, found, thermal_frame, None)
    with pytest.raises(ValueError, match="together"):
        save_demo_scan(session, settings, found, None, fusion)
    with pytest.raises(ValueError, match="does not match"):
        save_demo_scan(session, settings, detection(1.0), thermal_frame, fusion)


def test_scan_without_thermal_has_no_thermal_data(history: tuple[Settings, Session]) -> None:
    settings, session = history
    scan_id = save_demo_scan(session, settings, detection(3.0))
    stored = repository.get_scan(session, scan_id)
    assert stored.has_thermal is False
    assert stored.channels_agree is None
    assert stored.thermal_confirms is None
    assert repository.load_thermal(session, settings, scan_id) is None


# --- migration of a database made before U9 -------------------------------------------------

U8_SCHEMA = """
CREATE TABLE parts (
    part_id VARCHAR NOT NULL, description TEXT NOT NULL, created_at DATETIME NOT NULL,
    PRIMARY KEY (part_id)
);
CREATE TABLE ultrasound_scans (
    id VARCHAR NOT NULL, part_id VARCHAR NOT NULL, scanned_at DATETIME NOT NULL,
    position_index INTEGER NOT NULL, source VARCHAR NOT NULL, ambient_temp_c FLOAT,
    is_baseline BOOLEAN NOT NULL, fmc_npz_path VARCHAR, slice_npz_path VARCHAR NOT NULL,
    calibration_json TEXT NOT NULL, processing_json TEXT NOT NULL, notes TEXT NOT NULL,
    detection_image_ref VARCHAR NOT NULL, detected_at DATETIME NOT NULL,
    PRIMARY KEY (id), FOREIGN KEY(part_id) REFERENCES parts (part_id)
);
CREATE INDEX ix_ultrasound_scans_part_id ON ultrasound_scans (part_id);
CREATE TABLE scan_defects (
    id INTEGER NOT NULL, scan_id VARCHAR NOT NULL, defect_id VARCHAR NOT NULL,
    rank INTEGER NOT NULL, x_mm FLOAT NOT NULL, depth_mm FLOAT NOT NULL,
    size_mm FLOAT NOT NULL, peak_amplitude FLOAT NOT NULL, risk_score FLOAT NOT NULL,
    PRIMARY KEY (id), FOREIGN KEY(scan_id) REFERENCES ultrasound_scans (id)
);
CREATE INDEX ix_scan_defects_scan_id ON scan_defects (scan_id);
"""


def make_u8_database(db_path: Path) -> None:
    """Database file as U7-U8 wrote it: no thermal columns, one part, one scan, one defect."""
    db_path.parent.mkdir(parents=True)
    stamp = "2026-12-01 09:00:00.000000"
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.executescript(U8_SCHEMA)
        connection.execute("INSERT INTO parts VALUES ('OLD-1', 'old part', ?)", (stamp,))
        connection.execute(
            "INSERT INTO ultrasound_scans VALUES "
            "('scan-old', 'OLD-1', ?, 0, 'sim', 21.0, 0, NULL, 'scans/OLD-1/scan-old/slice.npz', "
            "?, '{}', '', 'old-ref', ?)",
            (stamp, calibration().model_dump_json(), stamp),
        )
        connection.execute(
            "INSERT INTO scan_defects VALUES (1, 'scan-old', 'D-old', 0, 2.0, 14.0, 1.5, 0.8, 35.0)"
        )


def test_database_without_thermal_columns_opens_and_is_extended(
    tmp_path: Path, open_history: HistoryOpener
) -> None:
    settings = Settings(data_dir=tmp_path / "data", db_path=tmp_path / "db" / "aerosafe.db")
    make_u8_database(settings.db_path)

    with open_history(settings) as session:
        stored = repository.get_scan(session, "scan-old")
        assert stored.part_id == "OLD-1"
        assert stored.detection.defects[0].id == "D-old"
        assert stored.has_thermal is False
        assert stored.channels_agree is None
        assert stored.thermal_confirms is None
        # new scans with thermal data go into the migrated file
        found = detection(3.0)
        thermal_frame = frame([(3.0, 3.0)])
        scan_id = save_demo_scan(
            session, settings, found, thermal_frame, analyse_frame(thermal_frame, found, settings)
        )
        assert repository.get_scan(session, scan_id).channels_agree is True

    engine = make_engine(settings)
    try:
        columns = inspect(engine)
        scan_columns = {column["name"] for column in columns.get_columns("ultrasound_scans")}
        defect_columns = {column["name"] for column in columns.get_columns("scan_defects")}
    finally:
        engine.dispose()
    assert {"thermal_npz_path", "channels_agree"} <= scan_columns
    assert "thermal_confirms" in defect_columns

    with open_history(settings) as session:  # a second start finds nothing to migrate
        assert len(repository.list_scans(session, "OLD-1")) == 1
