"""Tests for ArrayGeometry, the synthetic FMC generator and single-recording simulation.

Expected arrival times are computed here independently from the generator code.
"""

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from aerosafe.config import Settings
from aerosafe.contracts.ascan import FMCMatrix
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.recording import UltrasoundRecording
from aerosafe.hal.base import FMCSource
from aerosafe.ultrasound.preprocessing import envelope
from aerosafe.ultrasound.sim import (
    PointScatterer,
    SyntheticFMCSource,
    SyntheticScene,
    demo_recording,
    gaussian_pulse_sigma_s,
    synthesize_recording,
)

N_ELEMENTS = 8
PITCH_MM = 2.0
SAMPLE_RATE_HZ = 50e6
N_SAMPLES = 1024
BACKWALL_DEPTH_MM = 30.0
SCATTERER_X_MM = 3.0
SCATTERER_Z_MM = 15.0
SAMPLE_TOLERANCE = 2
SOUND_SPEED_M_S = Settings().ultrasound.sound_speed_m_s

GEOMETRY = ArrayGeometry(n_elements=N_ELEMENTS, pitch_mm=PITCH_MM)
ONE_SCATTERER = SyntheticScene(
    scatterers=[PointScatterer(x_mm=SCATTERER_X_MM, z_mm=SCATTERER_Z_MM, reflectivity=1.0)],
    backwall_depth_mm=BACKWALL_DEPTH_MM,
)
EMPTY_SCENE = SyntheticScene(scatterers=[], backwall_depth_mm=BACKWALL_DEPTH_MM)


def make_source(
    scene: SyntheticScene = ONE_SCATTERER, *, noise_snr_db: float = 30.0, seed: int = 7
) -> SyntheticFMCSource:
    return SyntheticFMCSource(
        GEOMETRY,
        scene,
        sample_rate_hz=SAMPLE_RATE_HZ,
        n_samples=N_SAMPLES,
        noise_snr_db=noise_snr_db,
        seed=seed,
    )


def path_to_sample(path_mm: float) -> float:
    return path_mm * 1e-3 / SOUND_SPEED_M_S * SAMPLE_RATE_HZ


def scatterer_sample(tx: int, rx: int) -> float:
    x_mm = GEOMETRY.element_x_mm
    leg_tx_mm = math.hypot(x_mm[tx] - SCATTERER_X_MM, SCATTERER_Z_MM)
    leg_rx_mm = math.hypot(x_mm[rx] - SCATTERER_X_MM, SCATTERER_Z_MM)
    return path_to_sample(leg_tx_mm + leg_rx_mm)


def backwall_sample(tx: int, rx: int) -> float:
    x_mm = GEOMETRY.element_x_mm
    return path_to_sample(math.hypot(x_mm[tx] - x_mm[rx], 2.0 * BACKWALL_DEPTH_MM))


def fmc_cube(fmc: FMCMatrix) -> NDArray[np.float32]:
    n = fmc.n_elements
    return np.stack([fmc.get(tx, rx).samples for tx in range(n) for rx in range(n)])


# --- ArrayGeometry ----------------------------------------------------------------


def test_geometry_even_elements_exact() -> None:
    geometry = ArrayGeometry(n_elements=4, pitch_mm=5.0)
    assert np.array_equal(geometry.element_x_mm, [-7.5, -2.5, 2.5, 7.5])
    assert geometry.element_x_mm.dtype == np.float64


def test_geometry_odd_and_single_element() -> None:
    assert np.array_equal(ArrayGeometry(n_elements=3, pitch_mm=2.0).element_x_mm, [-2, 0, 2])
    assert np.array_equal(ArrayGeometry(n_elements=1, pitch_mm=1.0).element_x_mm, [0.0])


def test_geometry_is_read_only_and_validated() -> None:
    with pytest.raises(ValueError, match="read-only"):
        GEOMETRY.element_x_mm[0] = 1.0
    with pytest.raises(ValidationError):
        ArrayGeometry(n_elements=0, pitch_mm=1.0)
    with pytest.raises(ValidationError):
        ArrayGeometry(n_elements=4, pitch_mm=0.0)


# --- timing -------------------------------------------------------------------------


@pytest.mark.parametrize("rx", [0, N_ELEMENTS - 1], ids=["pair_0_0", "pair_0_last"])
def test_scatterer_peak_time(rx: int) -> None:
    fmc = make_source(noise_snr_db=math.inf).acquire_fmc()
    signal = np.abs(fmc.get(0, rx).samples)
    expected = scatterer_sample(0, rx)
    window_end = int((expected + backwall_sample(0, rx)) / 2)
    assert abs(int(np.argmax(signal[:window_end])) - expected) <= SAMPLE_TOLERANCE


def test_backwall_peak_time() -> None:
    fmc = make_source(noise_snr_db=math.inf).acquire_fmc()
    signal = np.abs(fmc.get(0, 0).samples)
    expected = 2.0 * BACKWALL_DEPTH_MM * 1e-3 / SOUND_SPEED_M_S * SAMPLE_RATE_HZ
    assert abs(int(np.argmax(signal)) - expected) <= SAMPLE_TOLERANCE


# --- completeness and determinism ------------------------------------------------------


def test_fmc_is_complete() -> None:
    source = make_source()
    assert isinstance(source, FMCSource)
    fmc = source.acquire_fmc()
    assert fmc.n_elements == N_ELEMENTS
    assert len(fmc.ascans) == N_ELEMENTS**2
    for tx in range(N_ELEMENTS):
        for rx in range(N_ELEMENTS):
            ascan = fmc.get(tx, rx)
            assert (ascan.element_tx, ascan.element_rx) == (tx, rx)
            assert ascan.samples.shape == (N_SAMPLES,)
            assert ascan.samples.dtype == np.float32
            assert ascan.sample_rate_hz == SAMPLE_RATE_HZ


def test_same_seed_is_bitwise_identical() -> None:
    first = fmc_cube(make_source(seed=11).acquire_fmc())
    second = fmc_cube(make_source(seed=11).acquire_fmc())
    assert first.tobytes() == second.tobytes()
    source = make_source(seed=11)
    assert fmc_cube(source.acquire_fmc()).tobytes() == fmc_cube(source.acquire_fmc()).tobytes()


def test_different_seed_or_position_differs() -> None:
    reference = fmc_cube(make_source(seed=11).acquire_fmc())
    assert not np.array_equal(reference, fmc_cube(make_source(seed=12).acquire_fmc()))
    other_position = fmc_cube(make_source(seed=11).acquire_fmc(position_index=1))
    assert not np.array_equal(reference, other_position)


# --- noise and amplitudes ------------------------------------------------------------


def test_empty_scene_has_only_backwall_above_noise() -> None:
    snr_db = 30.0
    clean = fmc_cube(make_source(EMPTY_SCENE, noise_snr_db=math.inf).acquire_fmc())
    noisy = fmc_cube(make_source(EMPTY_SCENE, noise_snr_db=snr_db).acquire_fmc())

    expected_noise_std = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2))) / 10 ** (
        snr_db / 20
    )
    threshold = 3.0 * expected_noise_std
    sigma_samples = make_source(EMPTY_SCENE).pulse_sigma_s * SAMPLE_RATE_HZ
    pre_backwall = int(backwall_sample(0, 0) - 4.0 * sigma_samples)

    clean_00, noisy_00 = clean[0, :pre_backwall], noisy[0, :pre_backwall]
    assert np.max(np.abs(clean_00)) < threshold
    residual = noisy - clean
    assert np.std(residual) == pytest.approx(expected_noise_std, rel=0.1)
    # Gaussian noise alone exceeds 3 sigma in 0.27% of samples; an echo would add far more.
    assert np.mean(np.abs(noisy_00) > threshold) <= 0.01
    assert np.max(np.abs(noisy[0])) > 10.0 * threshold


def test_snr_is_relative_to_scatterer_echoes() -> None:
    snr_db = 20.0
    clean = fmc_cube(make_source(noise_snr_db=math.inf).acquire_fmc()).astype(np.float64)
    clean_empty = fmc_cube(make_source(EMPTY_SCENE, noise_snr_db=math.inf).acquire_fmc())
    noisy = fmc_cube(make_source(noise_snr_db=snr_db).acquire_fmc())
    scatter_rms = float(np.sqrt(np.mean((clean - clean_empty) ** 2)))
    assert np.std(noisy - clean) == pytest.approx(scatter_rms / 10 ** (snr_db / 20), rel=0.1)


def test_near_scatterer_is_stronger_than_far_one() -> None:
    near = PointScatterer(x_mm=0.0, z_mm=8.0, reflectivity=0.5)
    far = PointScatterer(x_mm=0.0, z_mm=20.0, reflectivity=0.5)
    peaks = []
    for scatterer in (near, far):
        scene = SyntheticScene(scatterers=[scatterer], backwall_depth_mm=BACKWALL_DEPTH_MM)
        signal = np.abs(make_source(scene, noise_snr_db=math.inf).acquire_fmc().get(3, 4).samples)
        bw_start = int(backwall_sample(3, 4) - 4.0 * make_source().pulse_sigma_s * SAMPLE_RATE_HZ)
        peaks.append(float(np.max(signal[:bw_start])))
    assert peaks[0] > 2.0 * peaks[1]


def test_backwall_is_stronger_than_scatterer() -> None:
    signal = np.abs(make_source(noise_snr_db=math.inf).acquire_fmc().get(0, 0).samples)
    split = int((scatterer_sample(0, 0) + backwall_sample(0, 0)) / 2)
    assert np.max(signal[split:]) > np.max(signal[:split])


# --- validation ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scatterer_kwargs",
    [
        {"x_mm": 0.0, "z_mm": BACKWALL_DEPTH_MM, "reflectivity": 1.0},
        {"x_mm": 0.0, "z_mm": BACKWALL_DEPTH_MM + 1.0, "reflectivity": 1.0},
    ],
    ids=["on_backwall", "below_backwall"],
)
def test_scene_rejects_scatterer_not_above_backwall(scatterer_kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match="not above the backwall"):
        SyntheticScene(
            scatterers=[PointScatterer(**scatterer_kwargs)], backwall_depth_mm=BACKWALL_DEPTH_MM
        )


@pytest.mark.parametrize(
    ("z_mm", "reflectivity"), [(0.0, 0.5), (-1.0, 0.5), (5.0, 0.0), (5.0, 1.01)]
)
def test_scatterer_rejects_invalid_values(z_mm: float, reflectivity: float) -> None:
    with pytest.raises(ValidationError):
        PointScatterer(x_mm=0.0, z_mm=z_mm, reflectivity=reflectivity)


def test_source_rejects_nyquist_violation() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        SyntheticFMCSource(GEOMETRY, ONE_SCATTERER, sample_rate_hz=3e6, seed=0)


def test_source_rejects_scene_outside_window() -> None:
    with pytest.raises(ValueError, match="recording window"):
        SyntheticFMCSource(GEOMETRY, EMPTY_SCENE, n_samples=64, seed=0)


# --- single recording (U1) ---------------------------------------------------------------


def envelope_peak_s(recording: UltrasoundRecording, center_s: float, half_width_s: float) -> float:
    """Time of the envelope maximum within ``center_s +- half_width_s``."""
    time_s = recording.time_s
    window = np.abs(time_s - center_s) <= half_width_s
    return float(time_s[window][np.argmax(envelope(recording.voltage_v)[window])])


def test_demo_recording_echoes_at_2_and_6_us() -> None:
    settings = Settings()
    recording = demo_recording(settings)
    assert recording.source == "sim"
    assert recording.sample_rate_hz == settings.ultrasound.adc_sample_rate_hz
    assert recording.sample_rate_hz != settings.ultrasound.probe_center_freq_hz
    first_s = envelope_peak_s(recording, 2e-6, 0.5e-6)
    second_s = envelope_peak_s(recording, 6e-6, 0.5e-6)
    assert first_s == pytest.approx(2e-6, abs=0.1e-6)
    assert second_s == pytest.approx(6e-6, abs=0.1e-6)
    assert second_s - first_s == pytest.approx(4e-6, abs=0.1e-6)


def test_long_initial_bang_shifts_near_echo() -> None:
    """Why the demo uses a short ring-down: the default 1.5 us bang biases the 2 us echo."""
    settings = Settings()
    reflector_depth_mm = SOUND_SPEED_M_S * 1e-6 * 1e3

    def near_echo_error_s(initial_bang_decay_s: float) -> float:
        recording = synthesize_recording(
            settings,
            specimen_thickness_mm=3 * reflector_depth_mm,
            extra_reflector_depth_mm=reflector_depth_mm,
            initial_bang_decay_s=initial_bang_decay_s,
            noise_std=0.0,
            seed=0,
        )
        return abs(envelope_peak_s(recording, 2e-6, 0.5e-6) - 2e-6)

    assert near_echo_error_s(1.5e-6) > 0.1e-6
    assert near_echo_error_s(0.5e-6) < 0.05e-6


def test_electronics_delay_shifts_backwall_by_exactly_the_delay() -> None:
    settings = Settings()
    sample_s = 1.0 / settings.ultrasound.adc_sample_rate_hz
    peaks_s = []
    for delay_s in (0.0, 1e-6):
        recording = synthesize_recording(
            settings,
            specimen_thickness_mm=30.0,
            electronics_delay_s=delay_s,
            noise_std=0.0,
            seed=0,
        )
        expected_s = delay_s + 2 * 30.0e-3 / SOUND_SPEED_M_S
        peaks_s.append(envelope_peak_s(recording, expected_s, 0.5e-6))
    assert peaks_s[1] - peaks_s[0] == pytest.approx(1e-6, abs=sample_s)


def test_backwall_within_window_at_adc_rate() -> None:
    settings = Settings()
    recording = synthesize_recording(settings, specimen_thickness_mm=30.0, seed=0)
    assert recording.sample_rate_hz == 125e6
    assert recording.voltage_v.size == 4096
    backwall_s = 2 * 30.0e-3 / SOUND_SPEED_M_S
    assert backwall_s < recording.duration_s
    assert envelope_peak_s(recording, backwall_s, 0.5e-6) == pytest.approx(backwall_s, abs=0.1e-6)
    with pytest.raises(ValueError, match="outside"):
        synthesize_recording(settings, specimen_thickness_mm=150.0, seed=0)


def test_single_recording_validation_and_determinism() -> None:
    settings = Settings()
    with pytest.raises(ValueError, match="extra reflector"):
        synthesize_recording(
            settings, specimen_thickness_mm=20.0, extra_reflector_depth_mm=20.0, seed=0
        )
    with pytest.raises(ValueError, match="electronics_delay_s"):
        synthesize_recording(
            settings, specimen_thickness_mm=20.0, electronics_delay_s=-1e-9, seed=0
        )
    first = synthesize_recording(settings, specimen_thickness_mm=20.0, seed=5)
    second = synthesize_recording(settings, specimen_thickness_mm=20.0, seed=5)
    assert first.voltage_v.tobytes() == second.voltage_v.tobytes()


def test_fmc_bandwidth_comes_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    def source(**kwargs: float) -> SyntheticFMCSource:
        return SyntheticFMCSource(
            GEOMETRY,
            ONE_SCATTERER,
            sample_rate_hz=SAMPLE_RATE_HZ,
            n_samples=N_SAMPLES,
            seed=0,
            **kwargs,
        )

    ultrasound = Settings().ultrasound
    center_freq_hz = ultrasound.probe_center_freq_hz
    assert source().pulse_sigma_s == gaussian_pulse_sigma_s(
        center_freq_hz, ultrasound.probe_bandwidth_frac
    )
    monkeypatch.setenv("AEROSAFE_US_PROBE_BANDWIDTH_FRAC", "0.4")
    assert source().pulse_sigma_s == gaussian_pulse_sigma_s(center_freq_hz, 0.4)
    assert source(pulse_bandwidth_frac=0.8).pulse_sigma_s == gaussian_pulse_sigma_s(
        center_freq_hz, 0.8
    )
