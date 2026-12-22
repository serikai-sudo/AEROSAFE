"""F2: A-scan preprocessing before TFM imaging.

The chain is DC removal, edge taper, zero-phase Butterworth band-pass and time-gain
compensation. The output stays real-valued so that TFM (F3) can build the analytic
signal itself.

Single recordings (U3) use ``preprocess_recording`` (no TGC, for calibration) and
``display_envelope``, the only allowed way to get an envelope for display and echo search:
it tapers the edges before the Hilbert transform, otherwise the FFT wraps the initial bang
at t = 0 into a phantom peak on the last samples.

All functions are pure: they never modify their input (contract arrays are read-only)
and always return a new float64 array.
"""

import logging
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.signal.windows import tukey

from aerosafe.config import Settings
from aerosafe.contracts.ascan import AScan, FMCMatrix
from aerosafe.contracts.recording import UltrasoundRecording

logger = logging.getLogger(__name__)

MM_PER_M = 1e3

FloatArray = NDArray[np.floating[Any]]


def remove_dc(samples: FloatArray) -> NDArray[np.float64]:
    """Subtract the mean of the record."""
    samples_f64 = np.asarray(samples, dtype=np.float64)
    return samples_f64 - samples_f64.mean()


def apply_edge_taper(samples: FloatArray, taper_frac: float = 0.05) -> NDArray[np.float64]:
    """Tukey window that tapers ``taper_frac`` of the record at EACH end and keeps the middle.

    Suppresses filter ringing caused by a non-zero signal at the record boundaries.
    """
    if not 0.0 <= taper_frac <= 0.5:
        raise ValueError("taper_frac must be in [0, 0.5]")
    samples_f64 = np.asarray(samples, dtype=np.float64)
    window = tukey(samples_f64.size, alpha=2.0 * taper_frac)
    return samples_f64 * window


def edge_taper_frac_for_band(n_samples: int, sample_rate_hz: float, low_cut_hz: float) -> float:
    """Taper fraction covering one period of the lowest pass-band frequency at each end.

    Ties the blind zone to the filter transient instead of the record length.
    """
    taper_samples = math.ceil(sample_rate_hz / low_cut_hz)
    return min(0.5, taper_samples / n_samples)


def bandpass(
    samples: FloatArray,
    sample_rate_hz: float,
    center_freq_hz: float,
    low_frac: float,
    high_frac: float,
    order: int,
) -> NDArray[np.float64]:
    """Zero-phase Butterworth band-pass ``[low_frac, high_frac] * center_freq_hz``.

    ``sosfiltfilt`` runs the filter forward and backward, so arrival times are not shifted
    (a causal ``sosfilt`` would delay every echo and break TFM). The effective magnitude
    response is the square of the designed one.
    """
    low_cut_hz = low_frac * center_freq_hz
    high_cut_hz = high_frac * center_freq_hz
    if not 0.0 < low_cut_hz < high_cut_hz:
        raise ValueError("band edges must satisfy 0 < low < high")
    if high_cut_hz >= sample_rate_hz / 2.0:
        raise ValueError(
            f"upper band edge {high_cut_hz:.3g} Hz violates Nyquist "
            f"for sample_rate_hz={sample_rate_hz:.3g}"
        )
    sos = butter(
        order, [low_cut_hz, high_cut_hz], btype="bandpass", fs=sample_rate_hz, output="sos"
    )
    filtered: NDArray[np.float64] = sosfiltfilt(sos, np.asarray(samples, dtype=np.float64))
    return filtered


def apply_tgc(
    samples: FloatArray,
    sample_rate_hz: float,
    sound_speed_m_s: float,
    reference_leg_mm: float,
) -> NDArray[np.float64]:
    """Time-gain compensation of spherical spreading.

    Time maps to one-way depth ``leg_mm(t) = c * t / 2``; the gain is
    ``max(1, (leg_mm / reference_leg_mm)^2)``. This exactly inverts the two-leg spreading
    of the synthetic generator for coincident pairs (tx == rx) and approximates it for
    separated pairs.
    """
    samples_f64 = np.asarray(samples, dtype=np.float64)
    time_s = np.arange(samples_f64.size, dtype=np.float64) / sample_rate_hz
    leg_mm = sound_speed_m_s * time_s / 2.0 * MM_PER_M
    gain = np.maximum(1.0, (leg_mm / reference_leg_mm) ** 2)
    return samples_f64 * gain


def envelope(samples: FloatArray) -> NDArray[np.float64]:
    """Magnitude of the analytic signal (Hilbert envelope)."""
    analytic = hilbert(np.asarray(samples, dtype=np.float64))
    magnitude: NDArray[np.float64] = np.abs(analytic)
    return magnitude


def preprocess_ascan(
    samples: FloatArray, sample_rate_hz: float, settings: Settings
) -> NDArray[np.float64]:
    """Full F2 chain for one A-scan: DC removal, edge taper, band-pass, optional TGC."""
    center_freq_hz = settings.ultrasound.probe_center_freq_hz
    taper_frac = edge_taper_frac_for_band(
        samples.size, sample_rate_hz, settings.ultrasound.bandpass_low_frac * center_freq_hz
    )
    processed = remove_dc(samples)
    processed = apply_edge_taper(processed, taper_frac)
    processed = bandpass(
        processed,
        sample_rate_hz,
        center_freq_hz,
        settings.ultrasound.bandpass_low_frac,
        settings.ultrasound.bandpass_high_frac,
        settings.ultrasound.bandpass_order,
    )
    if settings.ultrasound.tgc_enabled:
        processed = apply_tgc(
            processed,
            sample_rate_hz,
            settings.ultrasound.sound_speed_m_s,
            settings.ultrasound.tgc_reference_leg_mm,
        )
    return processed


def preprocess_fmc(fmc: FMCMatrix, settings: Settings) -> FMCMatrix:
    """Apply ``preprocess_ascan`` to every A-scan; output samples are real float32."""
    logger.debug("preprocessing FMC: %d elements, %d samples", fmc.n_elements, fmc.n_samples)
    ascans = [
        AScan(
            element_tx=ascan.element_tx,
            element_rx=ascan.element_rx,
            samples=preprocess_ascan(ascan.samples, ascan.sample_rate_hz, settings),
            sample_rate_hz=ascan.sample_rate_hz,
            timestamp=ascan.timestamp,
        )
        for ascan in fmc.ascans
    ]
    return FMCMatrix(n_elements=fmc.n_elements, ascans=ascans)


def _band_taper_frac(n_samples: int, sample_rate_hz: float, settings: Settings) -> float:
    ultrasound = settings.ultrasound
    low_cut_hz = ultrasound.bandpass_low_frac * ultrasound.probe_center_freq_hz
    return edge_taper_frac_for_band(n_samples, sample_rate_hz, low_cut_hz)


def preprocess_recording(recording: UltrasoundRecording, settings: Settings) -> UltrasoundRecording:
    """Single-recording chain for calibration: DC removal, edge taper, band-pass, no TGC.

    All metadata is kept; ``channel_note`` is extended with ``preprocessed``.
    """
    ultrasound = settings.ultrasound
    sample_rate_hz = recording.sample_rate_hz
    processed = remove_dc(recording.voltage_v)
    processed = apply_edge_taper(
        processed, _band_taper_frac(processed.size, sample_rate_hz, settings)
    )
    processed = bandpass(
        processed,
        sample_rate_hz,
        ultrasound.probe_center_freq_hz,
        ultrasound.bandpass_low_frac,
        ultrasound.bandpass_high_frac,
        ultrasound.bandpass_order,
    )
    note = f"{recording.channel_note}, preprocessed" if recording.channel_note else "preprocessed"
    return UltrasoundRecording.model_validate(
        {
            **recording.model_dump(exclude={"voltage_v", "channel_note"}),
            "voltage_v": processed,
            "channel_note": note,
        }
    )


def display_envelope(
    samples: FloatArray, sample_rate_hz: float, settings: Settings
) -> NDArray[np.float64]:
    """Envelope for display and echo search: edge taper first, then ``abs(hilbert)``.

    The only allowed way to get an envelope of a recording. Without the taper the FFT in
    ``hilbert`` wraps the initial bang into a phantom peak on the last samples.
    """
    tapered = apply_edge_taper(samples, _band_taper_frac(samples.size, sample_rate_hz, settings))
    return envelope(tapered)
