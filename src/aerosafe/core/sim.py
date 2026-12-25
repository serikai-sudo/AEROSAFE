"""P1: modal simulator of the vibration stand. Everything it produces is synthetic.

The shaker moves the base of the model with band-limited white noise. Every sensor on the
model answers through a sum of second-order resonators plus its own noise; the reference
sensor sees the excitation itself plus noise.

A mode is the acceleration transmissibility of a damped oscillator driven through its base::

    H(s) = gain * (2*zeta*w*s + w**2) / (s**2 + 2*zeta*w*s + w**2),  w = 2*pi*freq_hz

``gain`` is the share of the mode in the motion of the sensor: far below the resonance the
sensor follows the base with that factor, at the resonance the response is about
``gain / (2*zeta)``. The simulator knows physical numbers only; what a set of numbers means
is not its concern.
"""

import logging
import math
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from scipy import signal

from aerosafe.config import Settings
from aerosafe.contracts.base import Contract
from aerosafe.contracts.run import Channel, Placement, Run

logger = logging.getLogger(__name__)

ACCEL_UNIT = "m/s^2"
EXCITATION_FILTER_ORDER = 4
# Simulated and discarded before every record: the recording starts on a running stand, and
# the periodicity of the FFT does not tie its end to its beginning.
WARMUP_S = 1.0


class Mode(Contract):
    """One resonance as a sensor sees it."""

    freq_hz: float = Field(gt=0.0)
    zeta: float = Field(gt=0.0, lt=1.0)
    gain: float


class ResponseChannel(Contract):
    """A sensor on the model: where it sits and which modes reach it."""

    name: str = Field(min_length=1)
    placement: Placement
    modes: list[Mode] = Field(min_length=1)


class StandSimulator:
    """Shaker, model and sensors; ``simulate_run`` gives one recording.

    ``excitation_rms_m_s2`` is the level of the shaker, ``noise_std_m_s2`` the noise of every
    sensor. The level is not something the analysis may rely on: compare responses only
    after dividing by the reference channel.
    """

    def __init__(
        self,
        channels: Sequence[ResponseChannel],
        settings: Settings,
        *,
        reference_name: str = "shaker",
        excitation_rms_m_s2: float = 1.0,
        noise_std_m_s2: float = 0.01,
    ) -> None:
        if not channels:
            raise ValueError("at least one response channel is required")
        names = [reference_name, *(channel.name for channel in channels)]
        if len(set(names)) != len(names):
            raise ValueError(f"channel names must be unique, got {names}")
        if excitation_rms_m_s2 <= 0.0:
            raise ValueError(f"excitation_rms_m_s2 must be positive, got {excitation_rms_m_s2}")
        if noise_std_m_s2 < 0.0:
            raise ValueError(f"noise_std_m_s2 must not be negative, got {noise_std_m_s2}")
        nyquist_hz = settings.vibration.sample_rate_hz / 2.0
        for channel in channels:
            for mode in channel.modes:
                if mode.freq_hz >= nyquist_hz:
                    raise ValueError(
                        f"mode {mode.freq_hz:.6g} Hz of channel {channel.name!r} is not below "
                        f"the Nyquist frequency {nyquist_hz:.6g} Hz"
                    )
        self.channels = list(channels)
        self.settings = settings
        self.reference_name = reference_name
        self.excitation_rms_m_s2 = excitation_rms_m_s2
        self.noise_std_m_s2 = noise_std_m_s2

    def simulate_run(
        self,
        *,
        seed: int,
        run_id: str,
        assembly_id: str,
        duration_s: float | None = None,
        started_at: datetime | None = None,
        mode: str = "",
        temperature_c: float | None = None,
    ) -> Run:
        """One recording; the samples depend only on the parameters and ``seed``.

        The excitation and every sensor noise have their own random stream, so one seed
        gives the same excitation whatever the modes are. ``started_at`` defaults to now.
        """
        vibration = self.settings.vibration
        rate_hz = vibration.sample_rate_hz
        duration_s = vibration.default_duration_s if duration_s is None else duration_s
        n_samples = round(duration_s * rate_hz)
        if n_samples < 1:
            raise ValueError(f"duration_s={duration_s} is shorter than one sample")

        excitation_seed, *noise_seeds = np.random.SeedSequence(seed).spawn(2 + len(self.channels))
        n_warmup = round(WARMUP_S * rate_hz)
        excitation = self._excitation(np.random.default_rng(excitation_seed), n_warmup, n_samples)
        clean = [excitation]
        clean += [_through_modes(excitation, c.modes, rate_hz) for c in self.channels]
        recorded = [
            values[n_warmup:]
            + np.random.default_rng(noise_seed).normal(0.0, self.noise_std_m_s2, n_samples)
            for values, noise_seed in zip(clean, noise_seeds, strict=True)
        ]

        reference = Channel(
            name=self.reference_name,
            unit=ACCEL_UNIT,
            sample_rate_hz=rate_hz,
            sensor_role="reference",
            samples=recorded[0],
        )
        responses = [
            Channel(
                name=channel.name,
                unit=ACCEL_UNIT,
                sample_rate_hz=rate_hz,
                sensor_role="response",
                placement=channel.placement,
                samples=samples,
            )
            for channel, samples in zip(self.channels, recorded[1:], strict=True)
        ]
        logger.debug("simulated run %s: %d samples at %.6g Hz", run_id, n_samples, rate_hz)
        return Run(
            run_id=run_id,
            assembly_id=assembly_id,
            source="synthetic",
            started_at=datetime.now(UTC) if started_at is None else started_at,
            mode=mode,
            temperature_c=temperature_c,
            channels=[reference, *responses],
        )

    def _excitation(
        self, rng: np.random.Generator, n_warmup: int, n_samples: int
    ) -> NDArray[np.float64]:
        vibration = self.settings.vibration
        sos = signal.butter(
            EXCITATION_FILTER_ORDER,
            [vibration.excitation_low_hz, vibration.excitation_high_hz],
            btype="bandpass",
            fs=vibration.sample_rate_hz,
            output="sos",
        )
        noise: NDArray[np.float64] = signal.sosfilt(sos, rng.normal(size=n_warmup + n_samples))
        rms = math.sqrt(float(np.mean(noise[n_warmup:] ** 2)))
        return noise * (self.excitation_rms_m_s2 / rms)


def _through_modes(
    excitation: NDArray[np.float64], modes: Sequence[Mode], sample_rate_hz: float
) -> NDArray[np.float64]:
    """Steady-state response to ``excitation`` through the sum of ``modes``.

    H is evaluated on the FFT grid, so the response follows the formula exactly in the
    whole band. A bilinear digital filter would be right at the resonance only and lose
    15-75 % of the response above it at 3200 Hz.
    """
    w_rad_s = 2.0 * math.pi * np.fft.rfftfreq(excitation.size, d=1.0 / sample_rate_hz)
    transfer = np.zeros(w_rad_s.size, dtype=np.complex128)
    for mode in modes:
        w0_rad_s = 2.0 * math.pi * mode.freq_hz
        damping = 2.0 * mode.zeta * w0_rad_s
        stiffness = w0_rad_s**2
        _, mode_transfer = signal.freqs(
            [mode.gain * damping, mode.gain * stiffness], [1.0, damping, stiffness], worN=w_rad_s
        )
        transfer += mode_transfer
    return np.fft.irfft(np.fft.rfft(excitation) * transfer, n=excitation.size)
