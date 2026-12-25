"""Runtime settings, overridable via environment variables.

Independent blocks, per development branch of plan v4.0:

* ``Settings.ultrasound``: U-branch, env prefix ``AEROSAFE_US_``;
* ``Settings.thermal``: U-branch thermal camera (U9), env prefix ``AEROSAFE_TH_``;
* ``Settings.vibration``: P-branch (CubeSat), env prefix ``AEROSAFE_VIB_``.

U-code reads ``ultrasound`` and ``thermal``; P-code reads only ``vibration``.

Shared paths stay on the root with prefix ``AEROSAFE_``.
"""

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class UltrasoundSettings(BaseSettings):
    """U-branch settings: Red Pitaya digitizer, piezo probe, metal and preprocessing.

    ``probe_center_freq_hz`` (what the piezo emits) and ``adc_sample_rate_hz`` (how fast
    the ADC samples) are different quantities and must never be swapped.
    """

    model_config = SettingsConfigDict(env_prefix="AEROSAFE_US_", frozen=True)

    board_model: str = "STEMlab 125-14"
    adc_sample_rate_hz: float = Field(default=125e6, gt=0.0)
    probe_center_freq_hz: float = Field(
        default=2.0e6,
        gt=0.0,
        description="Piezo centre frequency from the purchase plan. To be checked against the "
        "piezo marking and the measured band at stage U3; the old simulator used 1.7e6.",
    )
    probe_bandwidth_frac: float = Field(
        default=0.6, gt=0.0, lt=2.0, description="-6 dB fractional bandwidth of the probe."
    )
    n_elements: int = Field(default=8, ge=1)
    element_pitch_mm: float = Field(default=5.0, gt=0.0)
    sound_speed_m_s: float = Field(
        default=6320.0,
        gt=0.0,
        description="Longitudinal speed of sound, default for aluminium alloys.",
    )

    bandpass_low_frac: float = Field(
        default=0.5, gt=0.0, description="Lower band edge as a fraction of the centre frequency."
    )
    bandpass_high_frac: float = Field(
        default=1.5, gt=0.0, description="Upper band edge as a fraction of the centre frequency."
    )
    bandpass_order: int = Field(default=4, ge=1)
    tgc_enabled: bool = True
    tgc_reference_leg_mm: float = Field(
        default=5.0,
        gt=0.0,
        description="One-way depth with unit TGC gain; equals REFERENCE_PATH_MM / 2 of the "
        "synthetic generator.",
    )

    dead_time_s: float = Field(
        default=1.5e-6,
        ge=0.0,
        description="Dead zone after the initial bang where no echo is searched. To be refined "
        "with the real probe: the bang ring-down must be over at this time.",
    )
    echo_min_peak_to_median: float = Field(
        default=6.0,
        gt=1.0,
        description="An echo counts as found when the envelope peak in the search zone exceeds "
        "this multiple of the envelope median. 3x gives false echoes on about 29% of pure-noise "
        "records (Rayleigh envelope, peak/median up to ~4); 6x gave none in 300 records.",
    )
    backwall_margin_mm: float = Field(
        default=3.0,
        gt=0.0,
        description="Defect search stops this far above the back wall, and the back-wall gate "
        "opens this far (one way) before each pair's back-wall echo. Covers the pulse length "
        "and the back-wall arcs; to be refined on the reference block.",
    )
    detection_margin_factor: float = Field(
        default=1.5,
        gt=1.0,
        description="Detection threshold = maximum amplitude in the analysis zone of clean "
        "reference slices times this factor.",
    )
    min_defect_pixels: int = Field(
        default=4, ge=1, description="Clusters with fewer pixels are discarded as noise."
    )
    sidelobe_floor_frac: float = Field(
        default=0.4,
        ge=0.0,
        lt=1.0,
        description="Clusters weaker than this fraction of the strongest cluster are discarded "
        "as TFM side and grating lobes. 8 elements at 5 mm pitch (3.2 wavelengths) gave lobes "
        "of 0.21-0.33 of the peak over 35 positions. A real flaw this much weaker than its "
        "neighbour is hidden too.",
    )
    risk_amp_weight: float = Field(default=0.6, ge=0.0, description="Risk weight of amplitude.")
    risk_size_weight: float = Field(default=0.4, ge=0.0, description="Risk weight of spot width.")
    risk_amp_scale: float = Field(
        default=4.0,
        gt=1.0,
        description="Peak / threshold ratio that gives the full amplitude part of the risk.",
    )
    risk_size_scale_mm: float = Field(
        default=10.0, gt=0.0, description="Spot width that gives the full size part of the risk."
    )
    max_match_distance_mm: float = Field(
        default=3.0,
        gt=0.0,
        description="Defects of two scans farther apart than this (after registration) are "
        "not the same defect.",
    )
    growth_min_delta_mm: float = Field(
        default=0.5, gt=0.0, description="Absolute floor of a significant spot-width growth."
    )
    growth_significance_factor: float = Field(
        default=3.0,
        gt=0.0,
        description="Growth is significant only above this many times the repeatability "
        "spread (repeatability_cv * baseline size).",
    )
    critical_size_mm: float = Field(
        default=10.0,
        gt=0.0,
        description="Spot width the forecast counts down to. Demo value: a real criterion needs "
        "the standard of the part.",
    )
    forecast_min_points: int = Field(
        default=3, ge=2, description="No growth forecast from fewer scans than this."
    )
    registration_floor_frac: float = Field(
        default=0.25,
        ge=0.0,
        lt=1.0,
        description="Before phase correlation each slice keeps only max(a - f * max, 0). Without "
        "it the static background (noise, back-wall gate residue, edges) dominates the whitened "
        "spectrum and a 1.4 mm shift is measured as 0; with 0.25 the error was <= 0.04 mm.",
    )

    @model_validator(mode="after")
    def _check_band(self) -> "UltrasoundSettings":
        if self.bandpass_low_frac >= self.bandpass_high_frac:
            raise ValueError("bandpass_low_frac must be below bandpass_high_frac")
        upper_band_hz = self.probe_center_freq_hz * (1.0 + self.probe_bandwidth_frac / 2.0)
        if upper_band_hz >= self.adc_sample_rate_hz / 2.0:
            raise ValueError(
                f"probe band up to {upper_band_hz:.3g} Hz violates Nyquist for "
                f"adc_sample_rate_hz={self.adc_sample_rate_hz:.3g}: are probe_center_freq_hz "
                "and adc_sample_rate_hz swapped?"
            )
        return self


class ThermalSettings(BaseSettings):
    """U9 thermal camera (MLX90640, 32x24 pixels) and fusion with the ultrasonic channel.

    A frame column maps linearly to the x coordinate of the part:
    ``x_mm = offset_x_mm + (col + 0.5) * scale_mm_per_px``. ``scale_mm_per_px`` and
    ``offset_x_mm`` are adjusted to the real mounting of the camera over the part. Rows are
    not mapped: the camera sees the surface and resolves no depth, so the channels are
    compared along x only. Hot zones are found on the excess over the air temperature.
    """

    model_config = SettingsConfigDict(env_prefix="AEROSAFE_TH_", frozen=True)

    frame_width_px: int = Field(default=32, ge=1)
    frame_height_px: int = Field(default=24, ge=1)
    scale_mm_per_px: float = Field(default=2.5, gt=0.0)
    offset_x_mm: float = -40.0
    delta_threshold_c: float = Field(default=2.0, gt=0.0)
    min_zone_px: int = Field(default=3, ge=1)
    agree_radius_mm: float = Field(default=8.0, gt=0.0)

    def col_to_x_mm(self, col_px: float) -> float:
        """Part x of a (fractional) frame column; the column index is of the pixel centre."""
        return self.offset_x_mm + (col_px + 0.5) * self.scale_mm_per_px

    def x_mm_to_col(self, x_mm: float) -> float:
        """Inverse of ``col_to_x_mm``."""
        return (x_mm - self.offset_x_mm) / self.scale_mm_per_px - 0.5


class VibrationSettings(BaseSettings):
    """P-branch (CubeSat vibration diagnostics) settings: logger and shaker excitation.

    All values are working assumptions to be refined on the real stand and logger:

    * ``sample_rate_hz``: rate of the accelerometer logger, one for all channels;
    * ``default_duration_s``: length of one recording;
    * ``excitation_low_hz``, ``excitation_high_hz``: band of the shaker noise. Outside it
      the model is not excited and responses carry only sensor noise.
    """

    model_config = SettingsConfigDict(env_prefix="AEROSAFE_VIB_", frozen=True)

    sample_rate_hz: float = Field(default=3200.0, gt=0.0)
    default_duration_s: float = Field(default=10.0, gt=0.0)
    excitation_low_hz: float = Field(default=20.0, gt=0.0)
    excitation_high_hz: float = Field(default=1200.0, gt=0.0)

    @model_validator(mode="after")
    def _check_excitation_band(self) -> "VibrationSettings":
        if self.excitation_low_hz >= self.excitation_high_hz:
            raise ValueError(
                f"excitation_low_hz={self.excitation_low_hz:.6g} must be below "
                f"excitation_high_hz={self.excitation_high_hz:.6g}"
            )
        if self.excitation_high_hz >= self.sample_rate_hz / 2.0:
            raise ValueError(
                f"excitation_high_hz={self.excitation_high_hz:.6g} violates Nyquist for "
                f"sample_rate_hz={self.sample_rate_hz:.6g}"
            )
        return self


class Settings(BaseSettings):
    """Global AEROSAFE configuration.

    Example overrides: ``AEROSAFE_DB_PATH=/tmp/test.db``,
    ``AEROSAFE_US_PROBE_CENTER_FREQ_HZ=2.25e6``.
    """

    model_config = SettingsConfigDict(env_prefix="AEROSAFE_", frozen=True)

    data_dir: Path = Path("data")
    db_path: Path = Path("data/aerosafe.db")
    ultrasound: UltrasoundSettings = Field(default_factory=UltrasoundSettings)
    thermal: ThermalSettings = Field(default_factory=ThermalSettings)
    vibration: VibrationSettings = Field(default_factory=VibrationSettings)
