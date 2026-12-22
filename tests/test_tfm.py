"""U5: TFM slice reconstruction on synthetic FMC data.

Scenes put the back wall at 60 mm and image z <= 30 mm: the longest element-pixel-element
path on the grid (100 mm) is then shorter than the shortest back-wall path (120 mm). TGC
amplifies the simulator's back wall by (depth / 5 mm)^2, and its TFM arcs reach far above
the wall, see test_backwall_arcs_enter_a_grid_close_to_the_wall.
"""

import math
import time

import numpy as np
import pytest
from numpy.typing import NDArray

from aerosafe.config import Settings
from aerosafe.contracts.ascan import AScan, FMCMatrix
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.image import SliceImage
from aerosafe.ultrasound.imaging import make_image_grid, tfm_reconstruct
from aerosafe.ultrasound.sim import PointScatterer, SyntheticFMCSource, SyntheticScene

SETTINGS = Settings()
SOUND_SPEED_M_S = SETTINGS.ultrasound.sound_speed_m_s
GEOMETRY = ArrayGeometry(n_elements=8, pitch_mm=5.0)
SAMPLE_RATE_HZ = 50e6
BACKWALL_MM = 60.0
PIXEL_MM = 0.1
X_GRID_MM, Z_GRID_MM = make_image_grid(GEOMETRY, z_min_mm=2.0, z_max_mm=30.0, pixel_mm=PIXEL_MM)


def scatterer(x_mm: float, z_mm: float, reflectivity: float = 0.8) -> PointScatterer:
    return PointScatterer(x_mm=x_mm, z_mm=z_mm, reflectivity=reflectivity)


def acquire(
    scatterers: list[PointScatterer],
    *,
    noise_snr_db: float = math.inf,
    n_samples: int = 4096,
    seed: int = 0,
) -> FMCMatrix:
    scene = SyntheticScene(scatterers=scatterers, backwall_depth_mm=BACKWALL_MM)
    source = SyntheticFMCSource(
        GEOMETRY,
        scene,
        sample_rate_hz=SAMPLE_RATE_HZ,
        n_samples=n_samples,
        noise_snr_db=noise_snr_db,
        seed=seed,
    )
    return source.acquire_fmc()


def reconstruct(
    fmc: FMCMatrix,
    x_grid_mm: NDArray[np.float64] = X_GRID_MM,
    z_grid_mm: NDArray[np.float64] = Z_GRID_MM,
    **kwargs: float,
) -> SliceImage:
    return tfm_reconstruct(
        fmc, GEOMETRY, SETTINGS, x_grid_mm=x_grid_mm, z_grid_mm=z_grid_mm, **kwargs
    )


def peak_mm(image: SliceImage) -> tuple[float, float]:
    """(x, z) of the global maximum."""
    iz, ix = np.unravel_index(int(np.argmax(image.amplitudes)), image.amplitudes.shape)
    return float(image.x_grid_mm[ix]), float(image.z_grid_mm[iz])


def local_peak(
    image: SliceImage, x_mm: float, z_mm: float, half_mm: float = 2.0
) -> tuple[float, float, float]:
    """(x, z, amplitude) of the maximum inside a +-half_mm window."""
    window = (np.abs(image.z_grid_mm[:, np.newaxis] - z_mm) <= half_mm) & (
        np.abs(image.x_grid_mm[np.newaxis, :] - x_mm) <= half_mm
    )
    masked = np.where(window, image.amplitudes, -np.inf)
    iz, ix = np.unravel_index(int(np.argmax(masked)), masked.shape)
    return float(image.x_grid_mm[ix]), float(image.z_grid_mm[iz]), float(masked[iz, ix])


def column_peak_z_mm(fmc: FMCMatrix, x_mm: float, **kwargs: float) -> float:
    """Depth of the maximum along a fine vertical line at ``x_mm``."""
    z_line_mm = np.arange(8.0, 20.0, 0.01)
    image = reconstruct(fmc, np.array([x_mm]), z_line_mm, **kwargs)
    return float(z_line_mm[np.argmax(image.amplitudes[:, 0])])


# --- grid -------------------------------------------------------------------------------


def test_make_image_grid_covers_array_with_margin() -> None:
    x_grid_mm, z_grid_mm = make_image_grid(
        GEOMETRY, z_min_mm=2.0, z_max_mm=30.0, pixel_mm=0.5, x_margin_mm=5.0
    )
    element_x_mm = GEOMETRY.element_x_mm
    assert x_grid_mm.dtype == np.float64
    assert z_grid_mm.dtype == np.float64
    assert np.all(np.diff(x_grid_mm) > 0.0)
    assert np.all(np.diff(z_grid_mm) > 0.0)
    np.testing.assert_allclose(np.diff(x_grid_mm), 0.5)
    np.testing.assert_allclose(np.diff(z_grid_mm), 0.5)
    assert x_grid_mm[0] <= element_x_mm[0] - 5.0
    assert x_grid_mm[-1] >= element_x_mm[-1] + 5.0
    assert x_grid_mm[0] == pytest.approx(-x_grid_mm[-1])
    assert z_grid_mm[0] == 2.0
    assert z_grid_mm[-1] == pytest.approx(30.0)


@pytest.mark.parametrize(
    ("z_min_mm", "z_max_mm", "pixel_mm", "x_margin_mm"),
    [(2.0, 30.0, 0.0, 5.0), (-1.0, 30.0, 0.5, 5.0), (30.0, 30.0, 0.5, 5.0), (2.0, 30.0, 0.5, -1)],
    ids=["pixel", "negative_z", "empty_z", "margin"],
)
def test_make_image_grid_rejects_bad_arguments(
    z_min_mm: float, z_max_mm: float, pixel_mm: float, x_margin_mm: float
) -> None:
    with pytest.raises(ValueError):
        make_image_grid(
            GEOMETRY,
            z_min_mm=z_min_mm,
            z_max_mm=z_max_mm,
            pixel_mm=pixel_mm,
            x_margin_mm=x_margin_mm,
        )


# --- localisation -------------------------------------------------------------------------


def test_single_scatterer_is_located_within_1_mm() -> None:
    image = reconstruct(acquire([scatterer(3.0, 14.0)]))
    x_mm, z_mm = peak_mm(image)
    assert x_mm == pytest.approx(3.0, abs=1.0)
    assert z_mm == pytest.approx(14.0, abs=1.0)


def test_two_scatterers_8_mm_apart_are_resolved() -> None:
    truth_mm = [(-4.0, 15.0), (4.0, 15.0)]
    image = reconstruct(acquire([scatterer(x, z) for x, z in truth_mm]))
    peaks = [local_peak(image, x, z) for x, z in truth_mm]
    for (x_mm, z_mm, _), (true_x_mm, true_z_mm) in zip(peaks, truth_mm, strict=True):
        assert x_mm == pytest.approx(true_x_mm, abs=1.0)
        assert z_mm == pytest.approx(true_z_mm, abs=1.0)
    # amplitude profile along the straight line between the two peaks
    (x0_mm, z0_mm, a0), (x1_mm, z1_mm, a1) = peaks
    t = np.linspace(0.0, 1.0, 400)
    iz = np.rint((z0_mm + t * (z1_mm - z0_mm) - image.z_grid_mm[0]) / PIXEL_MM).astype(int)
    ix = np.rint((x0_mm + t * (x1_mm - x0_mm) - image.x_grid_mm[0]) / PIXEL_MM).astype(int)
    assert float(np.min(image.amplitudes[iz, ix])) < 0.5 * min(a0, a1)


def test_contrast_above_6_db_at_30_db_snr() -> None:
    image = reconstruct(acquire([scatterer(3.0, 14.0)], noise_snr_db=30.0))
    far_from_defect = ~(
        (np.abs(image.z_grid_mm[:, np.newaxis] - 14.0) <= 4.0)
        & (np.abs(image.x_grid_mm[np.newaxis, :] - 3.0) <= 4.0)
    )
    _, _, peak = local_peak(image, 3.0, 14.0)
    contrast_db = 20.0 * math.log10(peak / float(np.median(image.amplitudes[far_from_defect])))
    assert contrast_db > 6.0


def test_empty_scene_is_dark() -> None:
    reference_peak = float(np.max(reconstruct(acquire([scatterer(3.0, 14.0)])).amplitudes))
    empty_max = float(np.max(reconstruct(acquire([])).amplitudes))
    assert empty_max < 0.25 * reference_peak


def test_backwall_arcs_enter_a_grid_close_to_the_wall() -> None:
    """Known limit for U6: TFM arcs of the TGC-amplified back wall reach 15 mm above it."""
    x_grid_mm, z_grid_mm = make_image_grid(GEOMETRY, z_min_mm=2.0, z_max_mm=45.0, pixel_mm=0.5)
    reference_peak = float(
        np.max(reconstruct(acquire([scatterer(3.0, 14.0)]), x_grid_mm, z_grid_mm).amplitudes)
    )
    empty_max = float(np.max(reconstruct(acquire([]), x_grid_mm, z_grid_mm).amplitudes))
    assert empty_max > 0.25 * reference_peak


def test_amplitude_is_modulus_of_complex_sum() -> None:
    """Inverting a checkerboard of pairs cancels the coherent sum; envelopes would not change."""
    fmc = acquire([scatterer(3.0, 14.0)])
    flipped = FMCMatrix(
        n_elements=fmc.n_elements,
        ascans=[
            ascan.model_copy(update={"samples": -ascan.samples})
            if (ascan.element_tx + ascan.element_rx) % 2
            else ascan
            for ascan in fmc.ascans
        ],
    )
    _, _, peak = local_peak(reconstruct(fmc), 3.0, 14.0)
    _, _, flipped_peak = local_peak(reconstruct(flipped), 3.0, 14.0)
    assert flipped_peak < 0.1 * peak  # measured 0.014


# --- time model ---------------------------------------------------------------------------


def test_electronics_delay_moves_peak_shallower() -> None:
    """Delay 0.5 us moves the peak up by about c * delay / 2 = 1.58 mm.

    The shift is slightly smaller (about 1.44 mm): a constant time offset gives every pair the
    same phase shift, the pairs stay coherent at the true point and pull the peak back.
    """
    fmc = acquire([scatterer(3.0, 14.0)])
    delay_s = 0.5e-6
    x_mm, z_mm = peak_mm(reconstruct(fmc))
    delayed_x_mm, delayed_z_mm = peak_mm(reconstruct(fmc, electronics_delay_s=delay_s))
    expected_shift_mm = SOUND_SPEED_M_S * delay_s / 2.0 * 1000.0
    assert z_mm - delayed_z_mm == pytest.approx(expected_shift_mm, abs=0.25)
    assert delayed_x_mm == pytest.approx(x_mm, abs=0.5)


def test_electronics_delay_compensates_delayed_data_exactly() -> None:
    """Data recorded 25 samples late is imaged at the true depth once the delay is given."""
    delay_samples = 25
    delay_s = delay_samples / SAMPLE_RATE_HZ
    fmc = acquire([scatterer(3.0, 14.0)])
    late = FMCMatrix(
        n_elements=fmc.n_elements,
        ascans=[
            AScan(
                element_tx=ascan.element_tx,
                element_rx=ascan.element_rx,
                samples=np.concatenate(
                    [np.zeros(delay_samples, np.float32), ascan.samples[:-delay_samples]]
                ),
                sample_rate_hz=ascan.sample_rate_hz,
                timestamp=ascan.timestamp,
            )
            for ascan in fmc.ascans
        ],
    )
    true_z_mm = column_peak_z_mm(fmc, 3.0)
    assert column_peak_z_mm(late, 3.0, electronics_delay_s=delay_s) == pytest.approx(
        true_z_mm, abs=0.1
    )
    assert column_peak_z_mm(late, 3.0) > true_z_mm + 1.0


def test_grid_deeper_than_the_window_gives_zero_pixels() -> None:
    n_samples = 1024
    fmc = acquire([scatterer(3.0, 14.0)], noise_snr_db=30.0, n_samples=n_samples)
    x_grid_mm, z_grid_mm = make_image_grid(GEOMETRY, z_min_mm=2.0, z_max_mm=120.0, pixel_mm=0.5)
    image = reconstruct(fmc, x_grid_mm, z_grid_mm)
    # shortest path to a pixel row is 2 z (element straight above)
    window_depth_mm = SOUND_SPEED_M_S * (n_samples - 1) / SAMPLE_RATE_HZ / 2.0 * 1000.0
    deep = z_grid_mm > window_depth_mm
    assert np.all(image.amplitudes[deep] == 0.0)
    assert np.all(np.any(image.amplitudes[z_grid_mm < window_depth_mm - 5.0] != 0.0, axis=1))


# --- interface ----------------------------------------------------------------------------


def test_slice_image_fields_and_default_speed() -> None:
    fmc = acquire([scatterer(3.0, 14.0)])
    image = reconstruct(fmc, position_index=7)
    assert image.position_index == 7
    assert image.amplitudes.dtype == np.float32
    assert image.amplitudes.shape == (Z_GRID_MM.size, X_GRID_MM.size)
    np.testing.assert_array_equal(image.x_grid_mm, X_GRID_MM)
    np.testing.assert_array_equal(image.z_grid_mm, Z_GRID_MM)
    explicit = reconstruct(fmc, position_index=7, sound_speed_m_s=SOUND_SPEED_M_S)
    np.testing.assert_array_equal(image.amplitudes, explicit.amplitudes)
    slower = reconstruct(fmc, sound_speed_m_s=0.9 * SOUND_SPEED_M_S)
    assert peak_mm(slower)[1] < peak_mm(image)[1]


def test_tfm_rejects_bad_inputs() -> None:
    fmc = acquire([scatterer(3.0, 14.0)])
    with pytest.raises(ValueError, match="elements"):
        tfm_reconstruct(
            fmc,
            ArrayGeometry(n_elements=4, pitch_mm=5.0),
            SETTINGS,
            x_grid_mm=X_GRID_MM,
            z_grid_mm=Z_GRID_MM,
        )
    with pytest.raises(ValueError, match="electronics_delay_s"):
        reconstruct(fmc, electronics_delay_s=-1e-7)
    with pytest.raises(ValueError, match="sound_speed_m_s"):
        reconstruct(fmc, sound_speed_m_s=0.0)
    with pytest.raises(ValueError, match="strictly increasing"):
        reconstruct(fmc, X_GRID_MM[::-1])


def test_benchmark_200_by_200_under_5_s() -> None:
    fmc = acquire([scatterer(3.0, 14.0)], noise_snr_db=30.0)
    x_grid_mm = np.linspace(-25.0, 25.0, 200)
    z_grid_mm = np.linspace(2.0, 40.0, 200)
    start_s = time.perf_counter()
    image = reconstruct(fmc, x_grid_mm, z_grid_mm)
    elapsed_s = time.perf_counter() - start_s
    assert image.amplitudes.shape == (200, 200)
    assert elapsed_s < 5.0
