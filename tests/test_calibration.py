"""U3: time calibration and single-recording preprocessing, all on synthetic recordings."""

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import hilbert

from aerosafe.config import Settings
from aerosafe.contracts.recording import UltrasoundRecording
from aerosafe.ultrasound import calibration
from aerosafe.ultrasound.calibration import (
    CalibrationError,
    EchoNotFoundError,
    build_calibration,
    calibrate_delay,
    calibrate_speed,
    calibrate_two_references,
    depth_mm,
    find_backwall_time_s,
    load_calibration,
    measure_repeatability,
    save_calibration,
)
from aerosafe.ultrasound.preprocessing import display_envelope, preprocess_recording
from aerosafe.ultrasound.sim import demo_recording, synthesize_recording

SETTINGS = Settings()
SOUND_SPEED_M_S = SETTINGS.ultrasound.sound_speed_m_s
SAMPLE_S = 1.0 / SETTINGS.ultrasound.adc_sample_rate_hz
DELAY_S = 0.8e-6
NOISE_STD = 0.02
# Short ring-down: the simulator default (1.5 us) is still stronger than the back wall at
# the end of the dead zone, see test_undecayed_bang_is_rejected.
BANG_DECAY_S = 0.5e-6


def reference(thickness_mm: float, seed: int = 0, **overrides: float) -> UltrasoundRecording:
    kwargs: dict[str, float] = {
        "electronics_delay_s": DELAY_S,
        "noise_std": NOISE_STD,
        "initial_bang_decay_s": BANG_DECAY_S,
        **overrides,
    }
    return synthesize_recording(SETTINGS, specimen_thickness_mm=thickness_mm, seed=seed, **kwargs)


def test_calibrate_delay_recovers_electronics_delay() -> None:
    delay_s = calibrate_delay(
        reference(20.0),
        known_thickness_mm=20.0,
        sound_speed_m_s=SOUND_SPEED_M_S,
        settings=SETTINGS,
    )
    assert delay_s == pytest.approx(DELAY_S, abs=2 * SAMPLE_S)


def test_calibrate_speed_on_another_thickness() -> None:
    speed_m_s = calibrate_speed(
        reference(30.0, seed=1),
        known_thickness_mm=30.0,
        electronics_delay_s=DELAY_S,
        settings=SETTINGS,
    )
    assert abs(speed_m_s - SOUND_SPEED_M_S) / SOUND_SPEED_M_S < 0.005


def test_two_references_recover_speed_and_delay() -> None:
    speed_m_s, delay_s = calibrate_two_references(
        reference(10.0, seed=2), 10.0, reference(30.0, seed=3), 30.0, SETTINGS
    )
    assert abs(speed_m_s - SOUND_SPEED_M_S) / SOUND_SPEED_M_S < 0.005
    assert delay_s == pytest.approx(DELAY_S, abs=2 * SAMPLE_S)
    with pytest.raises(CalibrationError, match="thin < thick"):
        calibrate_two_references(reference(30.0), 30.0, reference(10.0), 10.0, SETTINGS)


def test_cross_check_depth_of_another_block() -> None:
    """Calibrated on 20 mm, the back wall of a 35 mm block reads 35 mm within 0.3 mm."""
    delay_s = calibrate_delay(
        reference(20.0, seed=4),
        known_thickness_mm=20.0,
        sound_speed_m_s=SOUND_SPEED_M_S,
        settings=SETTINGS,
    )
    params = build_calibration(
        sound_speed_m_s=SOUND_SPEED_M_S,
        electronics_delay_s=delay_s,
        source="synthetic 20 mm reference",
        settings=SETTINGS,
    )
    backwall_s = find_backwall_time_s(reference(35.0, seed=5), SETTINGS)
    assert depth_mm(backwall_s, params) == pytest.approx(35.0, abs=0.3)


def test_display_envelope_has_no_phantom_peak_at_the_end() -> None:
    recording = demo_recording(SETTINGS)
    safe_v = display_envelope(recording.voltage_v, recording.sample_rate_hz, SETTINGS)
    assert np.max(safe_v[-5:]) < 0.1
    # The trap is real: abs(hilbert) of the raw record wraps the bang onto the last samples.
    raw_v = np.abs(hilbert(recording.voltage_v.astype(np.float64)))
    assert np.max(raw_v[-5:]) > 0.1


def test_backwall_is_never_inside_the_dead_zone() -> None:
    dead_time_s = SETTINGS.ultrasound.dead_time_s
    for thickness_mm in (5.0, 10.0, 20.0):  # 5 mm: echo 0.9 us after the dead zone
        assert find_backwall_time_s(reference(thickness_mm), SETTINGS) >= dead_time_s


def test_pure_noise_raises_echo_not_found() -> None:
    for seed in range(20):
        noise = UltrasoundRecording.model_validate(
            {
                **reference(20.0).model_dump(exclude={"voltage_v"}),
                "voltage_v": np.random.default_rng(seed).normal(0.0, NOISE_STD, 4096),
            }
        )
        with pytest.raises(EchoNotFoundError, match="x median"):
            find_backwall_time_s(noise, SETTINGS)


def test_undecayed_bang_is_rejected() -> None:
    """Default simulator ring-down (1.5 us) still dominates at the end of the dead zone."""
    recording = reference(20.0, initial_bang_decay_s=1.5e-6)
    with pytest.raises(EchoNotFoundError, match="increase dead_time_s"):
        find_backwall_time_s(recording, SETTINGS)


def test_search_after_the_backwall_finds_nothing() -> None:
    backwall_s = 2 * 20.0e-3 / SOUND_SPEED_M_S + DELAY_S
    with pytest.raises(EchoNotFoundError):
        find_backwall_time_s(reference(20.0), SETTINGS, search_from_s=backwall_s + 2e-6)


def test_calibrate_delay_rejects_impossible_negative_delay() -> None:
    with pytest.raises(CalibrationError, match="negative"):
        calibrate_delay(
            reference(20.0),
            known_thickness_mm=25.0,
            sound_speed_m_s=SOUND_SPEED_M_S,
            settings=SETTINGS,
        )


def test_repeatability_over_five_seeds() -> None:
    recordings = [reference(20.0, seed=seed) for seed in range(5)]
    assert measure_repeatability(recordings, SETTINGS) < 0.01
    with pytest.raises(CalibrationError, match="at least 2"):
        measure_repeatability(recordings[:1], SETTINGS)


def test_calibration_round_trip(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    params = build_calibration(
        sound_speed_m_s=6300.0,
        electronics_delay_s=DELAY_S,
        source="synthetic 20 mm reference",
        settings=settings,
        repeat_recordings=[reference(20.0, seed=seed) for seed in range(3)],
    )
    assert params.detection_threshold == settings.ultrasound.echo_min_peak_to_median
    assert params.repeatability_cv is not None
    path = save_calibration(params, settings)
    assert path == settings.data_dir / "calibration.json"
    assert load_calibration(settings) == params


def test_load_calibration_rejects_foreign_file(tmp_path: Path) -> None:
    path = tmp_path / "other.json"
    path.write_text('{"format": "something else", "version": 1}', encoding="utf-8")
    with pytest.raises(CalibrationError, match="not a"):
        load_calibration(SETTINGS, path=path)


def test_preprocess_recording_keeps_metadata_without_tgc() -> None:
    recording = reference(20.0).model_copy(update={"specimen_id": "block-20", "gain_db": 12.0})
    processed = preprocess_recording(recording, SETTINGS)
    assert processed.channel_note == f"{recording.channel_note}, preprocessed"
    for field in (
        "sample_rate_hz",
        "t0_s",
        "source",
        "specimen_id",
        "thickness_mm",
        "gain_db",
        "recorded_at",
    ):
        assert getattr(processed, field) == getattr(recording, field)
    assert processed.voltage_v.size == recording.voltage_v.size
    assert abs(float(np.mean(processed.voltage_v))) < 1e-3
    envelope_v = display_envelope(processed.voltage_v, processed.sample_rate_hz, SETTINGS)
    backwall_s = find_backwall_time_s(recording, SETTINGS)
    peak_v = envelope_v[np.argmin(np.abs(processed.time_s - backwall_s))]
    assert peak_v == pytest.approx(1.0, abs=0.15)  # back wall 1 V: no TGC gain applied


def test_calibration_does_not_import_simulator() -> None:
    tree = ast.parse(Path(calibration.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "sim" not in node.module.split(".")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "sim" not in alias.name.split(".")
