"""Tests for the split ultrasound / vibration settings."""

import pytest
from pydantic import ValidationError

from aerosafe.config import Settings, UltrasoundSettings, VibrationSettings


def test_default_blocks() -> None:
    settings = Settings()
    assert isinstance(settings.ultrasound, UltrasoundSettings)
    assert isinstance(settings.vibration, VibrationSettings)
    ultrasound = settings.ultrasound
    assert ultrasound.board_model == "STEMlab 125-14"
    assert ultrasound.adc_sample_rate_hz == 125e6
    assert ultrasound.probe_center_freq_hz == 2.0e6
    assert ultrasound.probe_bandwidth_frac == 0.6
    assert (ultrasound.n_elements, ultrasound.element_pitch_mm) == (8, 5.0)
    assert ultrasound.sound_speed_m_s == 6320.0
    assert ultrasound.dead_time_s == 1.5e-6
    assert ultrasound.echo_min_peak_to_median == 6.0
    assert ultrasound.backwall_margin_mm == 3.0
    assert ultrasound.detection_margin_factor == 1.5
    assert ultrasound.min_defect_pixels == 4
    assert ultrasound.sidelobe_floor_frac == 0.4
    assert (ultrasound.risk_amp_weight, ultrasound.risk_size_weight) == (0.6, 0.4)
    assert (ultrasound.risk_amp_scale, ultrasound.risk_size_scale_mm) == (4.0, 10.0)
    assert ultrasound.max_match_distance_mm == 3.0
    assert (ultrasound.growth_min_delta_mm, ultrasound.growth_significance_factor) == (0.5, 3.0)
    assert (ultrasound.critical_size_mm, ultrasound.forecast_min_points) == (10.0, 3)
    assert ultrasound.registration_floor_frac == 0.25


def test_probe_and_adc_frequencies_are_separate_fields() -> None:
    ultrasound = UltrasoundSettings()
    assert ultrasound.probe_center_freq_hz != ultrasound.adc_sample_rate_hz
    assert "probe_center_freq_hz" in UltrasoundSettings.model_fields
    assert "adc_sample_rate_hz" in UltrasoundSettings.model_fields


def test_swapped_probe_and_adc_frequencies_are_rejected() -> None:
    with pytest.raises(ValidationError, match="swapped"):
        UltrasoundSettings(probe_center_freq_hz=125e6, adc_sample_rate_hz=2.0e6)


def test_inverted_band_is_rejected() -> None:
    with pytest.raises(ValidationError, match="bandpass_low_frac"):
        UltrasoundSettings(bandpass_low_frac=1.5, bandpass_high_frac=0.5)


def test_env_prefixes_are_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEROSAFE_US_PROBE_CENTER_FREQ_HZ", "2.25e6")
    monkeypatch.setenv("AEROSAFE_DB_PATH", "/tmp/aerosafe-test.db")
    settings = Settings()
    assert settings.ultrasound.probe_center_freq_hz == 2.25e6
    assert str(settings.db_path) == "/tmp/aerosafe-test.db"
    monkeypatch.setenv("AEROSAFE_VIB_PROBE_CENTER_FREQ_HZ", "9e6")
    monkeypatch.delenv("AEROSAFE_US_PROBE_CENTER_FREQ_HZ")
    assert Settings().ultrasound.probe_center_freq_hz == 2.0e6
