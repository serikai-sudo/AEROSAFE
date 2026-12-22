"""Tests for F2 signal preprocessing on synthetic FMC data and hand-built signals."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from aerosafe.config import Settings, UltrasoundSettings
from aerosafe.contracts import ArrayGeometry, FMCMatrix
from aerosafe.ultrasound.preprocessing import (
    apply_edge_taper,
    apply_tgc,
    bandpass,
    edge_taper_frac_for_band,
    envelope,
    preprocess_ascan,
    preprocess_fmc,
    remove_dc,
)
from aerosafe.ultrasound.sim import (
    PointScatterer,
    SyntheticFMCSource,
    SyntheticScene,
    gaussian_pulse_sigma_s,
)

SETTINGS = Settings()
SAMPLE_RATE_HZ = 50e6
N_SAMPLES = 4096
CENTER_FREQ_HZ = SETTINGS.ultrasound.probe_center_freq_hz
SOUND_SPEED_M_S = SETTINGS.ultrasound.sound_speed_m_s
SIGMA_SAMPLES = gaussian_pulse_sigma_s(CENTER_FREQ_HZ, 0.6) * SAMPLE_RATE_HZ
GEOMETRY = ArrayGeometry(n_elements=9, pitch_mm=2.0)
CENTER_ELEMENT = 4  # x = 0 mm


def make_fmc(scene: SyntheticScene, noise_snr_db: float = math.inf, seed: int = 3) -> FMCMatrix:
    source = SyntheticFMCSource(
        GEOMETRY,
        scene,
        sample_rate_hz=SAMPLE_RATE_HZ,
        n_samples=N_SAMPLES,
        noise_snr_db=noise_snr_db,
        seed=seed,
    )
    return source.acquire_fmc()


def pulse_echo_sample(depth_mm: float, element_x_mm: float = 0.0, x_mm: float = 0.0) -> float:
    leg_mm = math.hypot(element_x_mm - x_mm, depth_mm)
    return 2.0 * leg_mm * 1e-3 / SOUND_SPEED_M_S * SAMPLE_RATE_HZ


def peak_in_window(signal: NDArray[np.float64], center: float, half_width: float) -> float:
    start, stop = int(center - half_width), int(center + half_width)
    return float(np.max(signal[start:stop]))


def argmax_in_window(signal: NDArray[np.float64], center: float, half_width: float) -> int:
    start = int(center - half_width)
    return start + int(np.argmax(signal[start : int(center + half_width)]))


def fmc_cube(fmc: FMCMatrix) -> NDArray[np.float32]:
    return np.stack([ascan.samples for ascan in fmc.ascans])


ONE_SCATTERER = SyntheticScene(
    scatterers=[PointScatterer(x_mm=0.0, z_mm=20.0, reflectivity=1.0)], backwall_depth_mm=40.0
)


# --- zero phase ---------------------------------------------------------------------


def test_bandpass_keeps_envelope_peak_positions() -> None:
    raw = make_fmc(ONE_SCATTERER).get(0, 0).samples
    filtered = bandpass(raw, SAMPLE_RATE_HZ, CENTER_FREQ_HZ, 0.5, 1.5, 4)
    element_x_mm = float(GEOMETRY.element_x_mm[0])
    for expected in (pulse_echo_sample(20.0, element_x_mm), pulse_echo_sample(40.0)):
        before = argmax_in_window(envelope(raw), expected, 4 * SIGMA_SAMPLES)
        after = argmax_in_window(envelope(filtered), expected, 4 * SIGMA_SAMPLES)
        assert abs(after - before) <= 1


# --- interference suppression -----------------------------------------------------------


def test_preprocess_suppresses_dc_and_out_of_band_interference() -> None:
    time_s = np.arange(N_SAMPLES) / SAMPLE_RATE_HZ
    pulse_center = 1000
    sigma_s = SIGMA_SAMPLES / SAMPLE_RATE_HZ
    delay_s = time_s - pulse_center / SAMPLE_RATE_HZ
    pulse = np.cos(2 * np.pi * CENTER_FREQ_HZ * delay_s) * np.exp(-(delay_s**2) / (2 * sigma_s**2))
    interference = 3.0 * np.sin(2 * np.pi * 10e6 * time_s)
    raw = pulse + interference + 0.5

    in_pulse = np.abs(np.arange(N_SAMPLES) - pulse_center) <= 4 * SIGMA_SAMPLES

    def pulse_to_rest_ratio(signal: NDArray[np.float64]) -> float:
        peak = float(np.max(envelope(signal)[in_pulse]))
        rest_rms = float(np.sqrt(np.mean(signal[~in_pulse] ** 2)))
        return peak / rest_rms

    processed = preprocess_ascan(
        raw, SAMPLE_RATE_HZ, Settings(ultrasound=UltrasoundSettings(tgc_enabled=False))
    )
    assert pulse_to_rest_ratio(processed) >= 5.0 * pulse_to_rest_ratio(raw)
    assert abs(float(np.mean(processed))) < 1e-3 * float(np.max(np.abs(processed)))


# --- TGC ------------------------------------------------------------------------------


def test_tgc_equalizes_near_and_far_scatterers() -> None:
    scene = SyntheticScene(
        scatterers=[
            PointScatterer(x_mm=0.0, z_mm=10.0, reflectivity=1.0),
            PointScatterer(x_mm=0.0, z_mm=25.0, reflectivity=1.0),
        ],
        backwall_depth_mm=40.0,
    )
    raw_fmc = make_fmc(scene)
    processed_fmc = preprocess_fmc(raw_fmc, SETTINGS)
    near, far = pulse_echo_sample(10.0), pulse_echo_sample(25.0)
    half_width = 3 * SIGMA_SAMPLES

    raw_env = envelope(raw_fmc.get(CENTER_ELEMENT, CENTER_ELEMENT).samples)
    raw_ratio = peak_in_window(raw_env, near, half_width) / peak_in_window(raw_env, far, half_width)
    assert raw_ratio > 3.0

    env = envelope(processed_fmc.get(CENTER_ELEMENT, CENTER_ELEMENT).samples)
    ratio = peak_in_window(env, near, half_width) / peak_in_window(env, far, half_width)
    assert abs(ratio - 1.0) <= 0.3


def test_apply_tgc_gain_values() -> None:
    reference_leg_mm = 5.0
    gain = apply_tgc(np.ones(N_SAMPLES), SAMPLE_RATE_HZ, SOUND_SPEED_M_S, reference_leg_mm)
    reference_sample = pulse_echo_sample(reference_leg_mm)
    assert np.all(gain[: int(reference_sample)] == 1.0)
    depth_sample = round(pulse_echo_sample(20.0))
    leg_mm = SOUND_SPEED_M_S * depth_sample / SAMPLE_RATE_HZ / 2 * 1e3
    assert gain[depth_sample] == pytest.approx((leg_mm / reference_leg_mm) ** 2)


# --- SNR ------------------------------------------------------------------------------


def test_preprocessing_improves_snr() -> None:
    raw = make_fmc(ONE_SCATTERER, noise_snr_db=20.0).get(CENTER_ELEMENT, CENTER_ELEMENT).samples
    processed = preprocess_ascan(raw, SAMPLE_RATE_HZ, SETTINGS)
    echo = pulse_echo_sample(20.0)
    taper_samples = math.ceil(
        SAMPLE_RATE_HZ / (SETTINGS.ultrasound.bandpass_low_frac * CENTER_FREQ_HZ)
    )
    noise_window = slice(taper_samples, int(echo - 4 * SIGMA_SAMPLES))

    def snr(signal: NDArray[np.float64]) -> float:
        peak = peak_in_window(envelope(signal), echo, 3 * SIGMA_SAMPLES)
        return peak / float(np.std(signal[noise_window]))

    snr_before, snr_after = snr(raw.astype(np.float64)), snr(processed)
    assert snr_after > 1.5 * snr_before


# --- contract and immutability ------------------------------------------------------------


def test_preprocess_fmc_returns_valid_matrix_without_mutating_input() -> None:
    raw_fmc = make_fmc(ONE_SCATTERER, noise_snr_db=30.0)
    raw_before = fmc_cube(raw_fmc).copy()
    processed = preprocess_fmc(raw_fmc, SETTINGS)

    assert isinstance(processed, FMCMatrix)
    assert processed.n_elements == raw_fmc.n_elements
    assert processed.sample_rate_hz == raw_fmc.sample_rate_hz
    assert processed.n_samples == raw_fmc.n_samples
    for raw_ascan, out_ascan in zip(raw_fmc.ascans, processed.ascans, strict=True):
        assert (out_ascan.element_tx, out_ascan.element_rx) == (
            raw_ascan.element_tx,
            raw_ascan.element_rx,
        )
        assert out_ascan.timestamp == raw_ascan.timestamp
        assert out_ascan.samples.dtype == np.float32
        assert np.isrealobj(out_ascan.samples)
    assert fmc_cube(raw_fmc).tobytes() == raw_before.tobytes()


def test_functions_accept_read_only_input_and_copy() -> None:
    samples = make_fmc(ONE_SCATTERER, noise_snr_db=30.0).get(0, 0).samples
    assert not samples.flags.writeable
    snapshot = samples.copy()
    outputs = [
        remove_dc(samples),
        apply_edge_taper(samples),
        bandpass(samples, SAMPLE_RATE_HZ, CENTER_FREQ_HZ, 0.5, 1.5, 4),
        apply_tgc(samples, SAMPLE_RATE_HZ, SOUND_SPEED_M_S, 5.0),
        envelope(samples),
        preprocess_ascan(samples, SAMPLE_RATE_HZ, SETTINGS),
    ]
    for output in outputs:
        assert output.shape == samples.shape
        assert output.dtype == np.float64
        assert not np.shares_memory(output, samples)
    assert samples.tobytes() == snapshot.tobytes()


def test_preprocess_fmc_is_deterministic() -> None:
    raw_fmc = make_fmc(ONE_SCATTERER, noise_snr_db=20.0)
    first = fmc_cube(preprocess_fmc(raw_fmc, SETTINGS))
    second = fmc_cube(preprocess_fmc(raw_fmc, SETTINGS))
    assert first.tobytes() == second.tobytes()


# --- helpers and validation -------------------------------------------------------------------


def test_remove_dc_and_edge_taper() -> None:
    assert remove_dc(np.full(16, 2.5)) == pytest.approx(np.zeros(16))
    tapered = apply_edge_taper(np.ones(1000), taper_frac=0.1)
    assert tapered[0] == 0.0
    assert tapered[-1] == 0.0
    assert np.all(tapered[100:900] == 1.0)
    with pytest.raises(ValueError, match="taper_frac"):
        apply_edge_taper(np.ones(10), taper_frac=0.6)


def test_edge_taper_frac_for_band() -> None:
    low_cut_hz = 0.5 * CENTER_FREQ_HZ
    frac = edge_taper_frac_for_band(N_SAMPLES, SAMPLE_RATE_HZ, low_cut_hz)
    assert frac * N_SAMPLES == math.ceil(SAMPLE_RATE_HZ / low_cut_hz)
    assert edge_taper_frac_for_band(10, SAMPLE_RATE_HZ, low_cut_hz) == 0.5


def test_bandpass_rejects_band_above_nyquist() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        bandpass(np.zeros(64), 4e6, CENTER_FREQ_HZ, 0.5, 1.5, 4)


def test_settings_reject_inverted_band() -> None:
    with pytest.raises(ValidationError, match="bandpass_low_frac"):
        UltrasoundSettings(bandpass_low_frac=1.5, bandpass_high_frac=0.5)
