"""Physics-based synthetic FMC generator with a known ground truth.

Model (2D, longitudinal waves, isotropic metal, omnidirectional point elements):

* every scatterer is a point reflector; its echo for pair (tx, rx) arrives at
  ``(|tx - s| + |s - rx|) / c`` and is attenuated by spherical spreading on both legs;
* the backwall is a flat mirror at ``backwall_depth_mm``: the echo travels to the image
  of the receiver, path ``hypot(x_tx - x_rx, 2 * depth)``, with a fixed amplitude;
* each echo is a Gaussian-modulated cosine at the probe centre frequency;
* stationary additive Gaussian receiver noise, the same level for every A-scan.

Time zero is the firing instant. The output is deterministic for a given seed.

The module also synthesizes single A-scan recordings (stage U1) with an initial bang,
a backwall echo and an optional extra reflector, in the same format as a file import.
"""

import logging
import math
from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from aerosafe.config import Settings
from aerosafe.contracts.ascan import AScan, FMCMatrix
from aerosafe.contracts.base import Contract
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.recording import UltrasoundRecording
from aerosafe.hal.base import FMCSource

logger = logging.getLogger(__name__)

REFERENCE_PATH_MM = 10.0
"""Pulse-echo path at which the spreading factor equals 1 (5 mm out and 5 mm back)."""

BACKWALL_AMPLITUDE = 2.0
"""Backwall echo amplitude; scatterer echoes never exceed 1, so the backwall is stronger."""

MM_TO_M = 1e-3

SINGLE_BACKWALL_AMPLITUDE_V = 1.0
"""Backwall echo amplitude of a synthetic single recording."""

SINGLE_REFLECTOR_AMPLITUDE_V = 0.5
"""Extra reflector echo amplitude of a synthetic single recording."""

DEMO_FIRST_ECHO_S = 2e-6
DEMO_SECOND_ECHO_S = 6e-6
DEMO_INITIAL_BANG_DECAY_S = 0.5e-6
"""Short ring-down for the demo: with 1.5 us the bang tail at 2 us (0.79 V) shifts the
envelope peak of the first echo by more than 0.1 us."""


class PointScatterer(Contract):
    """Point reflector inside the metal, ``z_mm`` below the surface."""

    x_mm: float
    z_mm: float = Field(gt=0.0)
    reflectivity: float = Field(gt=0.0, le=1.0)


class SyntheticScene(Contract):
    """Plate of thickness ``backwall_depth_mm`` with point scatterers strictly inside it."""

    scatterers: list[PointScatterer]
    backwall_depth_mm: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _check_above_backwall(self) -> "SyntheticScene":
        for scatterer in self.scatterers:
            if scatterer.z_mm >= self.backwall_depth_mm:
                raise ValueError(
                    f"scatterer at z_mm={scatterer.z_mm} is not above the backwall "
                    f"at {self.backwall_depth_mm} mm"
                )
        return self


def gaussian_pulse_sigma_s(center_freq_hz: float, bandwidth_frac: float) -> float:
    """Time-domain sigma of a Gaussian envelope with the given -6 dB fractional bandwidth.

    The amplitude spectrum ``exp(-f^2 / (2 sigma_f^2))`` drops to 0.5 at
    ``sigma_f * sqrt(2 ln 2)``, so full width ``B * f_c = 2 sqrt(2 ln 2) sigma_f`` and
    ``sigma_s = 1 / (2 pi sigma_f) = sqrt(2 ln 2) / (pi * B * f_c)``.
    """
    return math.sqrt(2.0 * math.log(2.0)) / (math.pi * bandwidth_frac * center_freq_hz)


class SyntheticFMCSource(FMCSource):
    """Simulated FMC acquisition of a known scene.

    ``noise_snr_db`` is the ratio of the RMS of the scatterer echoes (over the whole FMC)
    to the noise standard deviation; for a scene without scatterers in the recording
    window the backwall echoes are the reference. ``math.inf`` gives a noise-free signal.

    The array is stationary relative to the scene: ``position_index`` only selects an
    independent, reproducible noise realization.
    """

    def __init__(
        self,
        geometry: ArrayGeometry,
        scene: SyntheticScene,
        *,
        sample_rate_hz: float = 50e6,
        n_samples: int = 4096,
        center_freq_hz: float | None = None,
        pulse_bandwidth_frac: float | None = None,
        noise_snr_db: float = 30.0,
        seed: int,
    ) -> None:
        settings = Settings()
        center_freq_hz = (
            settings.ultrasound.probe_center_freq_hz if center_freq_hz is None else center_freq_hz
        )
        pulse_bandwidth_frac = (
            settings.ultrasound.probe_bandwidth_frac
            if pulse_bandwidth_frac is None
            else pulse_bandwidth_frac
        )
        if sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if n_samples < 1:
            raise ValueError("n_samples must be at least 1")
        if center_freq_hz <= 0.0:
            raise ValueError("center_freq_hz must be positive")
        if not 0.0 < pulse_bandwidth_frac < 2.0:
            raise ValueError("pulse_bandwidth_frac must be in (0, 2)")
        if math.isnan(noise_snr_db):
            raise ValueError("noise_snr_db must not be NaN")
        upper_band_hz = center_freq_hz * (1.0 + pulse_bandwidth_frac / 2.0)
        if upper_band_hz >= sample_rate_hz / 2.0:
            raise ValueError(
                f"pulse band up to {upper_band_hz:.3g} Hz violates Nyquist "
                f"for sample_rate_hz={sample_rate_hz:.3g}"
            )

        self._geometry = geometry
        self._scene = scene
        self._sample_rate_hz = sample_rate_hz
        self._n_samples = n_samples
        self._center_freq_hz = center_freq_hz
        self._sound_speed_m_s = settings.ultrasound.sound_speed_m_s
        self._pulse_sigma_s = gaussian_pulse_sigma_s(center_freq_hz, pulse_bandwidth_frac)
        self._seed = seed
        self._time_s = np.arange(n_samples, dtype=np.float64) / sample_rate_hz

        self._clean, self._noise_std = self._build_clean_fmc(noise_snr_db)
        logger.debug(
            "synthetic FMC: %d elements, %d scatterers, noise_std=%.3g",
            geometry.n_elements,
            len(scene.scatterers),
            self._noise_std,
        )

    @property
    def geometry(self) -> ArrayGeometry:
        return self._geometry

    @property
    def scene(self) -> SyntheticScene:
        return self._scene

    @property
    def sample_rate_hz(self) -> float:
        return self._sample_rate_hz

    @property
    def n_samples(self) -> int:
        return self._n_samples

    @property
    def center_freq_hz(self) -> float:
        return self._center_freq_hz

    @property
    def sound_speed_m_s(self) -> float:
        return self._sound_speed_m_s

    @property
    def pulse_sigma_s(self) -> float:
        return self._pulse_sigma_s

    @property
    def noise_std(self) -> float:
        """Standard deviation of the additive noise, in signal amplitude units."""
        return self._noise_std

    def acquire_fmc(self, position_index: int = 0) -> FMCMatrix:
        if position_index < 0:
            raise ValueError("position_index must be non-negative")
        samples = self._clean
        if self._noise_std > 0.0:
            rng = np.random.default_rng(np.random.SeedSequence([self._seed, position_index]))
            samples = samples + self._noise_std * rng.standard_normal(samples.shape)
        timestamp = datetime.now(UTC)
        n_elements = self._geometry.n_elements
        ascans = [
            AScan(
                element_tx=tx,
                element_rx=rx,
                samples=samples[tx, rx],
                sample_rate_hz=self._sample_rate_hz,
                timestamp=timestamp,
            )
            for tx in range(n_elements)
            for rx in range(n_elements)
        ]
        return FMCMatrix(n_elements=n_elements, ascans=ascans)

    def _echo_train(
        self, arrival_s: NDArray[np.float64], amplitude: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Sum of Gaussian-modulated cosines, vectorized over echoes and time."""
        delay_s = self._time_s[np.newaxis, :] - arrival_s[:, np.newaxis]
        pulses = np.cos(2.0 * np.pi * self._center_freq_hz * delay_s) * np.exp(
            -(delay_s**2) / (2.0 * self._pulse_sigma_s**2)
        )
        echoes: NDArray[np.float64] = amplitude @ pulses
        return echoes

    def _build_clean_fmc(self, noise_snr_db: float) -> tuple[NDArray[np.float64], float]:
        """Return the noise-free FMC cube [tx, rx, sample] and the calibrated noise std."""
        n_elements = self._geometry.n_elements
        element_x_mm = self._geometry.element_x_mm
        scatterers = self._scene.scatterers
        scatterer_x_mm = np.array([s.x_mm for s in scatterers], dtype=np.float64)
        scatterer_z_mm = np.array([s.z_mm for s in scatterers], dtype=np.float64)
        reflectivity = np.array([s.reflectivity for s in scatterers], dtype=np.float64)

        # element-to-scatterer distances [element, scatterer]
        leg_mm = np.hypot(
            element_x_mm[:, np.newaxis] - scatterer_x_mm[np.newaxis, :],
            scatterer_z_mm[np.newaxis, :],
        )
        reference_leg_mm = REFERENCE_PATH_MM / 2.0
        sound_speed_mm_s = self._sound_speed_m_s / MM_TO_M
        backwall_depth_mm = self._scene.backwall_depth_mm

        scatter_part = np.zeros((n_elements, n_elements, self._n_samples), dtype=np.float64)
        backwall_part = np.zeros_like(scatter_part)
        earliest_scatter_s = math.inf
        earliest_backwall_s = math.inf
        for tx in range(n_elements):
            for rx in range(n_elements):
                if scatterers:
                    path_mm = leg_mm[tx] + leg_mm[rx]
                    spreading = np.maximum(1.0, leg_mm[tx] * leg_mm[rx] / reference_leg_mm**2)
                    arrival_s = path_mm / sound_speed_mm_s
                    earliest_scatter_s = min(earliest_scatter_s, float(arrival_s.min()))
                    scatter_part[tx, rx] = self._echo_train(arrival_s, reflectivity / spreading)
                backwall_path_mm = math.hypot(
                    element_x_mm[tx] - element_x_mm[rx], 2.0 * backwall_depth_mm
                )
                backwall_s = backwall_path_mm / sound_speed_mm_s
                earliest_backwall_s = min(earliest_backwall_s, backwall_s)
                backwall_part[tx, rx] = self._echo_train(
                    np.array([backwall_s]), np.array([BACKWALL_AMPLITUDE])
                )

        window_end_s = float(self._time_s[-1])
        if earliest_scatter_s <= window_end_s:
            reference_rms = float(np.sqrt(np.mean(scatter_part**2)))
        elif earliest_backwall_s <= window_end_s:
            reference_rms = float(np.sqrt(np.mean(backwall_part**2)))
        else:
            raise ValueError(
                "no echo arrives within the recording window, noise level is undefined"
            )
        noise_std = reference_rms / 10.0 ** (noise_snr_db / 20.0)
        return scatter_part + backwall_part, noise_std


def synthesize_recording(
    settings: Settings,
    *,
    specimen_thickness_mm: float,
    electronics_delay_s: float = 0.0,
    extra_reflector_depth_mm: float | None = None,
    initial_bang_amplitude: float = 3.0,
    initial_bang_decay_s: float = 1.5e-6,
    noise_std: float = 0.01,
    n_samples: int = 4096,
    seed: int,
) -> UltrasoundRecording:
    """Simulate one pulse-echo A-scan of a plate, as the digitizer would record it.

    Sampling at ``settings.ultrasound.adc_sample_rate_hz``; pulse carrier and bandwidth
    from ``probe_center_freq_hz`` and ``probe_bandwidth_frac``. Components (volts):

    * initial bang ``A * exp(-t / tau) * cos(2 pi f t)`` starting at t = 0;
    * backwall echo at ``electronics_delay_s + 2 * thickness / c``;
    * optional extra reflector echo at ``electronics_delay_s + 2 * depth / c``;
    * white Gaussian noise with ``noise_std`` volts, generator seeded by ``seed``.
    """
    ultrasound = settings.ultrasound
    if specimen_thickness_mm <= 0.0:
        raise ValueError("specimen_thickness_mm must be positive")
    if electronics_delay_s < 0.0:
        raise ValueError("electronics_delay_s must be non-negative")
    if initial_bang_amplitude < 0.0 or initial_bang_decay_s <= 0.0:
        raise ValueError("initial bang amplitude must be >= 0 and decay positive")
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative")
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if extra_reflector_depth_mm is not None and not (
        0.0 < extra_reflector_depth_mm < specimen_thickness_mm
    ):
        raise ValueError("extra reflector must lie strictly between the surface and the backwall")

    sample_rate_hz = ultrasound.adc_sample_rate_hz
    center_freq_hz = ultrasound.probe_center_freq_hz
    sigma_s = gaussian_pulse_sigma_s(center_freq_hz, ultrasound.probe_bandwidth_frac)
    sound_speed_mm_s = ultrasound.sound_speed_m_s / MM_TO_M
    time_s = np.arange(n_samples, dtype=np.float64) / sample_rate_hz
    window_end_s = float(time_s[-1])

    echoes = [(specimen_thickness_mm, SINGLE_BACKWALL_AMPLITUDE_V)]
    if extra_reflector_depth_mm is not None:
        echoes.append((extra_reflector_depth_mm, SINGLE_REFLECTOR_AMPLITUDE_V))

    voltage_v = (
        initial_bang_amplitude
        * np.exp(-time_s / initial_bang_decay_s)
        * np.cos(2.0 * np.pi * center_freq_hz * time_s)
    )
    for depth_mm, amplitude_v in echoes:
        arrival_s = electronics_delay_s + 2.0 * depth_mm / sound_speed_mm_s
        if arrival_s + 3.0 * sigma_s > window_end_s:
            raise ValueError(
                f"echo from {depth_mm} mm arrives at {arrival_s * 1e6:.3f} us, outside the "
                f"{window_end_s * 1e6:.3f} us recording window"
            )
        delay_s = time_s - arrival_s
        voltage_v = voltage_v + amplitude_v * np.cos(
            2.0 * np.pi * center_freq_hz * delay_s
        ) * np.exp(-(delay_s**2) / (2.0 * sigma_s**2))
    voltage_v = voltage_v + np.random.default_rng(seed).normal(0.0, noise_std, n_samples)

    return UltrasoundRecording(
        voltage_v=voltage_v,
        sample_rate_hz=sample_rate_hz,
        t0_s=0.0,
        source="sim",
        thickness_mm=specimen_thickness_mm,
        channel_note="synthetic single A-scan",
        recorded_at=datetime.now(UTC),
    )


def demo_recording(settings: Settings) -> UltrasoundRecording:
    """Check example of plan page 2: echo packets centred at exactly 2 us and 6 us.

    Depths follow from the configured speed of sound: the reflector at ``c * 1 us`` and
    the backwall at three times that depth (18.96 mm in aluminium at 6320 m/s).
    """
    sound_speed_mm_s = settings.ultrasound.sound_speed_m_s / MM_TO_M
    reflector_depth_mm = sound_speed_mm_s * DEMO_FIRST_ECHO_S / 2.0
    thickness_mm = sound_speed_mm_s * DEMO_SECOND_ECHO_S / 2.0
    return synthesize_recording(
        settings,
        specimen_thickness_mm=thickness_mm,
        extra_reflector_depth_mm=reflector_depth_mm,
        initial_bang_decay_s=DEMO_INITIAL_BANG_DECAY_S,
        seed=0,
    )
