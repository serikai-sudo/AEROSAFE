"""Shared test helpers."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.ascan import FMCMatrix
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.defect import DetectionResult
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.image import SliceImage
from aerosafe.platform.db.engine import init_db, make_engine, make_session_factory
from aerosafe.ultrasound.calibration import build_calibration
from aerosafe.ultrasound.detection import (
    calibrate_detection_threshold,
    detect_from_fmc,
    reconstruct_for_detection,
)
from aerosafe.ultrasound.imaging import make_image_grid
from aerosafe.ultrasound.sim import PointScatterer, SyntheticFMCSource, SyntheticScene


@contextmanager
def open_history_db(settings: Settings) -> Iterator[Session]:
    """Open the history database and release it completely on exit.

    ``session.close()`` only returns the connection to the pool; ``engine.dispose()``
    closes the pooled sqlite3 connections, otherwise they live until garbage collection.
    """
    engine = make_engine(settings)
    session: Session | None = None
    try:
        init_db(engine)
        session = make_session_factory(engine)()
        yield session
    finally:
        if session is not None:
            session.close()
        engine.dispose()


HistoryOpener = Callable[[Settings], AbstractContextManager[Session]]


@pytest.fixture
def open_history() -> HistoryOpener:
    """``open_history_db`` for tests that open the database more than once (restart)."""
    return open_history_db


@pytest.fixture
def history(tmp_path: Path) -> Iterator[tuple[Settings, Session]]:
    """Isolated settings and a session; teardown closes the session and disposes the engine."""
    settings = Settings(data_dir=tmp_path / "data", db_path=tmp_path / "db" / "aerosafe.db")
    with open_history_db(settings) as session:
        yield settings, session


Scatterer = tuple[float, float, float]
PipelineScan = tuple[SliceImage, DetectionResult, CalibrationParams]


class SyntheticPipeline:
    """Real U6 pipeline (``detect_from_fmc``) on synthetic FMC, results cached per scene.

    125 MHz, 2048 samples, back wall 30 mm, slice 0..30 mm with 0.2 mm pixels. The detection
    threshold is calibrated once on three clean slices.
    """

    backwall_mm = 30.0
    pixel_mm = 0.2

    def __init__(self) -> None:
        self.settings = Settings()
        self.geometry = ArrayGeometry(n_elements=8, pitch_mm=5.0)
        self.x_grid_mm, self.z_grid_mm = make_image_grid(
            self.geometry, z_min_mm=0.0, z_max_mm=self.backwall_mm, pixel_mm=self.pixel_mm
        )
        base = build_calibration(
            sound_speed_m_s=self.settings.ultrasound.sound_speed_m_s,
            electronics_delay_s=0.0,
            source="synthetic reference",
            settings=self.settings,
        )
        clean = [
            reconstruct_for_detection(
                self._acquire((), seed),
                self.geometry,
                base,
                self.settings,
                backwall_depth_mm=self.backwall_mm,
                x_grid_mm=self.x_grid_mm,
                z_grid_mm=self.z_grid_mm,
            )
            for seed in (100, 101, 102)
        ]
        threshold = calibrate_detection_threshold(
            clean, backwall_depth_mm=self.backwall_mm, settings=self.settings, params=base
        )
        self.calibration = base.model_copy(update={"detection_threshold": threshold})
        self._cache: dict[tuple[tuple[Scatterer, ...], int], PipelineScan] = {}

    def _acquire(self, scene: tuple[Scatterer, ...], seed: int) -> FMCMatrix:
        scatterers = [PointScatterer(x_mm=x, z_mm=z, reflectivity=r) for x, z, r in scene]
        source = SyntheticFMCSource(
            self.geometry,
            SyntheticScene(scatterers=scatterers, backwall_depth_mm=self.backwall_mm),
            sample_rate_hz=self.settings.ultrasound.adc_sample_rate_hz,
            n_samples=2048,
            noise_snr_db=30.0,
            seed=seed,
        )
        return source.acquire_fmc()

    @staticmethod
    def crack(
        n_points: int,
        *,
        x_center_mm: float = 0.0,
        depth_mm: float = 14.0,
        reflectivity: float = 0.2,
        shift_x_mm: float = 0.0,
    ) -> tuple[Scatterer, ...]:
        """Synthetic crack: ``n_points`` scatterers 1 mm apart, centred on ``x_center_mm``."""
        start_mm = x_center_mm - (n_points - 1) / 2.0 + shift_x_mm
        return tuple((start_mm + k, depth_mm, reflectivity) for k in range(n_points))

    def scan(self, scene: tuple[Scatterer, ...], seed: int = 0) -> PipelineScan:
        key = (scene, seed)
        if key not in self._cache:
            image, detection = detect_from_fmc(
                self._acquire(scene, seed),
                self.geometry,
                self.calibration,
                self.settings,
                backwall_depth_mm=self.backwall_mm,
                x_grid_mm=self.x_grid_mm,
                z_grid_mm=self.z_grid_mm,
                image_ref=f"synthetic-{seed}",
                position_index=0,
            )
            self._cache[key] = (image, detection, self.calibration)
        return self._cache[key]


@pytest.fixture(scope="session")
def pipeline() -> SyntheticPipeline:
    return SyntheticPipeline()
