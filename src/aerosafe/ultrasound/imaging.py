"""U5: cross-section image by the Total Focusing Method (TFM).

For every pixel and every transmitter-receiver pair the echo time is
``t = electronics_delay_s + (|tx - pixel| + |pixel - rx|) / c``. The analytic signal of each
pre-processed A-scan is sampled at that time by linear interpolation, the COMPLEX values are
summed over all pairs and the pixel amplitude is the modulus of the sum. Coherent summation
makes intact metal dark and a reflector bright; summing envelopes would not cancel anything.

A constant time error (uncompensated electronics delay) shifts every pair by the same phase,
so the pairs stay coherent at the true point and the peak moves by less than ``c * delay / 2``.

Elements lie on the surface (z = 0) at ``geometry.element_x_mm``; time zero of every A-scan is
the firing moment. Samples outside the recording window contribute nothing.
"""

import logging
import math

import numpy as np
from numpy.typing import NDArray
from scipy.signal import hilbert

from aerosafe.config import Settings
from aerosafe.contracts.ascan import FMCMatrix
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.image import SliceImage
from aerosafe.ultrasound.preprocessing import (
    apply_edge_taper,
    edge_taper_frac_for_band,
    preprocess_fmc,
)

logger = logging.getLogger(__name__)

MM_PER_M = 1000.0
_GRID_TOLERANCE = 1e-9


def make_image_grid(
    geometry: ArrayGeometry,
    *,
    z_min_mm: float,
    z_max_mm: float,
    pixel_mm: float,
    x_margin_mm: float = 5.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pixel axes ``(x_grid_mm, z_grid_mm)`` with step ``pixel_mm``.

    x is symmetric about the array centre and covers the elements plus ``x_margin_mm`` on
    both sides; z runs from ``z_min_mm`` up to ``z_max_mm`` inclusive.
    """
    if pixel_mm <= 0.0:
        raise ValueError("pixel_mm must be positive")
    if x_margin_mm < 0.0:
        raise ValueError("x_margin_mm must be non-negative")
    if z_min_mm < 0.0:
        raise ValueError("z_min_mm must be non-negative: z = 0 is the array surface")
    if z_max_mm <= z_min_mm:
        raise ValueError("z_max_mm must be greater than z_min_mm")

    element_x_mm = geometry.element_x_mm
    half_width_mm = (element_x_mm[-1] - element_x_mm[0]) / 2.0 + x_margin_mm
    n_x = math.ceil(2.0 * half_width_mm / pixel_mm - _GRID_TOLERANCE) + 1
    x_grid_mm = (np.arange(n_x, dtype=np.float64) - (n_x - 1) / 2.0) * pixel_mm
    n_z = math.floor((z_max_mm - z_min_mm) / pixel_mm + _GRID_TOLERANCE) + 1
    z_grid_mm = z_min_mm + np.arange(n_z, dtype=np.float64) * pixel_mm
    return x_grid_mm, z_grid_mm


def _check_grid(name: str, grid_mm: NDArray[np.float64]) -> None:
    if grid_mm.ndim != 1 or grid_mm.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    if not np.all(np.isfinite(grid_mm)):
        raise ValueError(f"{name} must be finite")
    if grid_mm.size > 1 and not np.all(np.diff(grid_mm) > 0.0):
        raise ValueError(f"{name} must be strictly increasing")


def _analytic_cube(fmc: FMCMatrix, settings: Settings) -> NDArray[np.complex128]:
    """Analytic signal of every pre-processed A-scan, cube ``[tx, rx, sample]``.

    The edge taper before ``hilbert`` follows the envelope rule: TGC amplifies the end of the
    record, and the FFT would wrap it onto the first samples.
    """
    processed = preprocess_fmc(fmc, settings)
    ultrasound = settings.ultrasound
    taper_frac = edge_taper_frac_for_band(
        processed.n_samples,
        processed.sample_rate_hz,
        ultrasound.bandpass_low_frac * ultrasound.probe_center_freq_hz,
    )
    cube = np.empty((fmc.n_elements, fmc.n_elements, processed.n_samples), dtype=np.complex128)
    for ascan in processed.ascans:
        tapered = apply_edge_taper(ascan.samples, taper_frac)
        cube[ascan.element_tx, ascan.element_rx] = hilbert(tapered)
    return cube


def tfm_reconstruct(
    fmc: FMCMatrix,
    geometry: ArrayGeometry,
    settings: Settings,
    *,
    x_grid_mm: NDArray[np.float64],
    z_grid_mm: NDArray[np.float64],
    sound_speed_m_s: float | None = None,
    electronics_delay_s: float = 0.0,
    position_index: int = 0,
) -> SliceImage:
    """TFM image ``amplitudes[iz, ix]`` of one cross-section.

    ``sound_speed_m_s`` defaults to ``settings.ultrasound.sound_speed_m_s``; pass the values
    of ``CalibrationParams`` to use a calibration.
    """
    if fmc.n_elements != geometry.n_elements:
        raise ValueError(f"FMC has {fmc.n_elements} elements, geometry has {geometry.n_elements}")
    sound_speed_m_s = (
        settings.ultrasound.sound_speed_m_s if sound_speed_m_s is None else sound_speed_m_s
    )
    if not sound_speed_m_s > 0.0:
        raise ValueError("sound_speed_m_s must be positive")
    if not electronics_delay_s >= 0.0:
        raise ValueError("electronics_delay_s must be non-negative")
    x_grid_mm = np.asarray(x_grid_mm, dtype=np.float64)
    z_grid_mm = np.asarray(z_grid_mm, dtype=np.float64)
    _check_grid("x_grid_mm", x_grid_mm)
    _check_grid("z_grid_mm", z_grid_mm)
    if z_grid_mm[0] < 0.0:
        raise ValueError("z_grid_mm must be non-negative: z = 0 is the array surface")

    cube = _analytic_cube(fmc, settings)
    sample_rate_hz = fmc.sample_rate_hz
    n_samples = fmc.n_samples
    last_index = n_samples - 1

    # one-way travel time element -> pixel in samples, computed once: [element, iz, ix]
    element_x_mm = geometry.element_x_mm
    leg_samples = (
        np.hypot(
            x_grid_mm[np.newaxis, np.newaxis, :] - element_x_mm[:, np.newaxis, np.newaxis],
            z_grid_mm[np.newaxis, :, np.newaxis],
        )
        / MM_PER_M
        / sound_speed_m_s
        * sample_rate_hz
    )
    delay_samples = electronics_delay_s * sample_rate_hz
    logger.debug(
        "TFM: %d x %d pixels, %d pairs, c=%.1f m/s, delay=%.3g s",
        z_grid_mm.size,
        x_grid_mm.size,
        fmc.n_elements**2,
        sound_speed_m_s,
        electronics_delay_s,
    )

    image_sum = np.zeros((z_grid_mm.size, x_grid_mm.size), dtype=np.complex128)
    for tx in range(fmc.n_elements):
        for rx in range(fmc.n_elements):
            index = delay_samples + leg_samples[tx] + leg_samples[rx]
            inside = index <= last_index  # index >= 0 always: delay >= 0, legs >= 0
            if not np.any(inside):
                continue
            lower = np.where(inside, np.floor(index), 0.0).astype(np.intp)
            upper = np.minimum(lower + 1, last_index)
            frac = np.where(inside, index - lower, 0.0)
            signal = cube[tx, rx]
            sampled = signal[lower] * (1.0 - frac) + signal[upper] * frac
            image_sum += np.where(inside, sampled, 0.0)

    return SliceImage(
        amplitudes=np.abs(image_sum).astype(np.float32),
        x_grid_mm=x_grid_mm,
        z_grid_mm=z_grid_mm,
        position_index=position_index,
    )
