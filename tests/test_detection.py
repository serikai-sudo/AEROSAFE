"""U6: defect detection in the analysis zone, threshold from clean references, blind metrics.

All on SyntheticFMCSource at the ADC rate (125 MHz) with the back wall at 30 mm INSIDE the
image grid (0-30 mm), so the detector has to cope with the back wall itself.
"""

import ast
import math
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from aerosafe.config import Settings
from aerosafe.contracts.ascan import FMCMatrix
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.defect import DetectionResult
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.ultrasound import detection
from aerosafe.ultrasound.calibration import build_calibration
from aerosafe.ultrasound.detection import (
    analysis_mask,
    calibrate_detection_threshold,
    detect_defects,
    detect_from_fmc,
    reconstruct_for_detection,
)
from aerosafe.ultrasound.imaging import make_image_grid, tfm_reconstruct
from aerosafe.ultrasound.sim import PointScatterer, SyntheticFMCSource, SyntheticScene

SETTINGS = Settings()
SOUND_SPEED_M_S = SETTINGS.ultrasound.sound_speed_m_s
GEOMETRY = ArrayGeometry(n_elements=8, pitch_mm=5.0)
SAMPLE_RATE_HZ = SETTINGS.ultrasound.adc_sample_rate_hz
N_SAMPLES = 2048
BACKWALL_MM = 30.0
X_GRID_MM, Z_GRID_MM = make_image_grid(GEOMETRY, z_min_mm=0.0, z_max_mm=30.0, pixel_mm=0.2)
CLEAN_REFERENCE_SEEDS = (100, 101, 102)


def acquire(scatterers: list[PointScatterer], *, seed: int = 0) -> FMCMatrix:
    scene = SyntheticScene(scatterers=scatterers, backwall_depth_mm=BACKWALL_MM)
    source = SyntheticFMCSource(
        GEOMETRY,
        scene,
        sample_rate_hz=SAMPLE_RATE_HZ,
        n_samples=N_SAMPLES,
        noise_snr_db=30.0,
        seed=seed,
    )
    return source.acquire_fmc()


def scatterer(x_mm: float, z_mm: float, reflectivity: float = 0.8) -> PointScatterer:
    return PointScatterer(x_mm=x_mm, z_mm=z_mm, reflectivity=reflectivity)


def speed_params() -> CalibrationParams:
    return build_calibration(
        sound_speed_m_s=SOUND_SPEED_M_S,
        electronics_delay_s=0.0,
        source="synthetic reference",
        settings=SETTINGS,
    )


@cache
def calibrated_params() -> CalibrationParams:
    """Threshold from 3 clean reference slices, separate seeds from every inspected scene."""
    base = speed_params()
    clean_images = [
        reconstruct_for_detection(
            acquire([], seed=seed),
            GEOMETRY,
            base,
            SETTINGS,
            backwall_depth_mm=BACKWALL_MM,
            x_grid_mm=X_GRID_MM,
            z_grid_mm=Z_GRID_MM,
        )
        for seed in CLEAN_REFERENCE_SEEDS
    ]
    threshold = calibrate_detection_threshold(
        clean_images, backwall_depth_mm=BACKWALL_MM, settings=SETTINGS, params=base
    )
    return build_calibration(
        sound_speed_m_s=SOUND_SPEED_M_S,
        electronics_delay_s=0.0,
        source="synthetic reference",
        settings=SETTINGS,
        detection_threshold=threshold,
    )


def detect(scatterers: list[PointScatterer], *, seed: int = 0) -> DetectionResult:
    _, result = detect_from_fmc(
        acquire(scatterers, seed=seed),
        GEOMETRY,
        calibrated_params(),
        SETTINGS,
        backwall_depth_mm=BACKWALL_MM,
        x_grid_mm=X_GRID_MM,
        z_grid_mm=Z_GRID_MM,
        image_ref=f"synthetic-{seed}",
    )
    return result


# --- the main test of the stage -----------------------------------------------------------


def test_clean_specimen_with_backwall_inside_grid_has_no_defects() -> None:
    assert detect([], seed=1).defects == []


def test_without_backwall_gate_the_backwall_gives_false_alarms() -> None:
    """Documents the trap: TGC-amplified back-wall arcs cross the zone above the wall."""
    image = tfm_reconstruct(
        acquire([], seed=1), GEOMETRY, SETTINGS, x_grid_mm=X_GRID_MM, z_grid_mm=Z_GRID_MM
    )
    result = detect_defects(
        image, calibrated_params(), SETTINGS, backwall_depth_mm=BACKWALL_MM, image_ref="ungated"
    )
    assert len(result.defects) >= 1
    assert max(defect.depth_mm for defect in result.defects) > 15.0


# --- single defects -----------------------------------------------------------------------


def test_one_scatterer_gives_one_defect_at_its_position() -> None:
    result = detect([scatterer(3.0, 14.0)])
    assert len(result.defects) == 1
    defect = result.defects[0]
    assert abs(defect.x_mm - 3.0) < 1.0
    assert abs(defect.depth_mm - 14.0) < 1.0
    assert 0.0 < defect.risk_score <= 100.0
    assert defect.size_mm > 0.0
    assert defect.peak_amplitude >= calibrated_params().detection_threshold
    assert result.image_ref == "synthetic-0"


def test_two_scatterers_8_mm_apart_give_two_defects() -> None:
    result = detect([scatterer(-4.0, 15.0), scatterer(4.0, 15.0)])
    assert len(result.defects) == 2
    assert sorted(round(defect.x_mm) for defect in result.defects) == [-4, 4]


def test_scatterer_inside_backwall_margin_is_not_detected() -> None:
    """Documented zone limit: nothing is searched within backwall_margin_mm of the wall."""
    depth_mm = BACKWALL_MM - 1.0
    assert depth_mm > BACKWALL_MM - SETTINGS.ultrasound.backwall_margin_mm
    assert detect([scatterer(3.0, depth_mm)]).defects == []


def test_sidelobe_floor_hides_much_weaker_neighbour() -> None:
    """Documented limit: a flaw below sidelobe_floor_frac of a neighbour looks like a lobe."""
    weak = scatterer(5.0, 14.0, reflectivity=0.25)
    alone = detect([weak])
    assert len(alone.defects) == 1
    together = detect([scatterer(-5.0, 14.0, reflectivity=0.9), weak])
    assert len(together.defects) == 1
    assert together.defects[0].x_mm == pytest.approx(-5.0, abs=1.0)


def test_risk_score_grows_with_reflectivity() -> None:
    weak = detect([scatterer(3.0, 14.0, reflectivity=0.4)]).defects
    strong = detect([scatterer(3.0, 14.0, reflectivity=0.9)]).defects
    assert len(weak) == 1
    assert len(strong) == 1
    assert strong[0].risk_score > weak[0].risk_score


# --- blind series -------------------------------------------------------------------------


def blind_scene(seed: int) -> list[PointScatterer]:
    """Seeds 0-5 clean, 6-11 one scatterer at a position derived from the seed."""
    if seed < 6:
        return []
    rng = np.random.default_rng(seed)
    dead_zone_mm = SOUND_SPEED_M_S * SETTINGS.ultrasound.dead_time_s / 2.0 * 1000.0
    bottom_mm = BACKWALL_MM - SETTINGS.ultrasound.backwall_margin_mm
    return [
        scatterer(
            float(rng.uniform(-15.0, 15.0)),
            float(rng.uniform(dead_zone_mm + 1.5, bottom_mm - 1.5)),
            float(rng.uniform(0.5, 0.9)),
        )
    ]


def test_blind_series_no_false_alarms_no_misses() -> None:
    rows = []
    false_alarms = misses = 0
    errors_mm = []
    for seed in range(12):
        scene = blind_scene(seed)
        found = detect(scene, seed=seed).defects
        if not scene:
            false_alarms += len(found) > 0
            rows.append(f"{seed:>4} clean                  found {len(found)}")
            continue
        truth = scene[0]
        hit = (
            len(found) == 1
            and math.hypot(found[0].x_mm - truth.x_mm, found[0].depth_mm - truth.z_mm) < 2.0
        )
        misses += not hit
        if found:
            errors_mm.append(
                min(math.hypot(d.x_mm - truth.x_mm, d.depth_mm - truth.z_mm) for d in found)
            )
        rows.append(
            f"{seed:>4} ({truth.x_mm:6.2f}, {truth.z_mm:5.2f}) r={truth.reflectivity:.2f} "
            f"found {len(found)} " + " ".join(f"({d.x_mm:.2f}, {d.depth_mm:.2f})" for d in found)
        )
    mean_error_mm = float(np.mean(errors_mm)) if errors_mm else math.inf
    table = "\n".join(["seed scene                      result", *rows])
    summary = f"false alarms {false_alarms}/6, misses {misses}/6, mean error {mean_error_mm:.3f}"
    assert false_alarms == 0, f"{summary}\n{table}"
    assert misses == 0, f"{summary}\n{table}"
    assert mean_error_mm < 1.0, f"{summary}\n{table}"


# --- zone and threshold -------------------------------------------------------------------


def test_analysis_mask_bounds() -> None:
    image = reconstruct_for_detection(
        acquire([], seed=3),
        GEOMETRY,
        speed_params(),
        SETTINGS,
        backwall_depth_mm=BACKWALL_MM,
        x_grid_mm=X_GRID_MM,
        z_grid_mm=Z_GRID_MM,
    )
    mask = analysis_mask(image, backwall_depth_mm=BACKWALL_MM, settings=SETTINGS)
    assert mask.shape == image.amplitudes.shape
    rows_z_mm = image.z_grid_mm[mask[:, 0]]
    dead_zone_mm = SOUND_SPEED_M_S * SETTINGS.ultrasound.dead_time_s / 2.0 * 1000.0
    assert rows_z_mm[0] >= dead_zone_mm
    assert rows_z_mm[0] < dead_zone_mm + 0.2
    assert rows_z_mm[-1] <= BACKWALL_MM - SETTINGS.ultrasound.backwall_margin_mm
    assert np.all(mask == mask[:, :1])
    delayed = speed_params().model_copy(update={"electronics_delay_s": 1.0e-6})
    delayed_mask = analysis_mask(
        image, backwall_depth_mm=BACKWALL_MM, settings=SETTINGS, params=delayed
    )
    assert image.z_grid_mm[delayed_mask[:, 0]][0] < rows_z_mm[0]
    with pytest.raises(ValueError, match="analysis zone is empty"):
        analysis_mask(image, backwall_depth_mm=6.0, settings=SETTINGS)


def test_threshold_calibration_and_storage() -> None:
    with pytest.raises(ValueError, match="at least one"):
        calibrate_detection_threshold([], backwall_depth_mm=BACKWALL_MM, settings=SETTINGS)
    params = calibrated_params()
    assert params.detection_threshold != SETTINGS.ultrasound.echo_min_peak_to_median
    assert speed_params().detection_threshold == SETTINGS.ultrasound.echo_min_peak_to_median


def test_detection_does_not_import_simulator() -> None:
    tree = ast.parse(Path(detection.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "sim" not in node.module.split(".")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "sim" not in alias.name.split(".")
