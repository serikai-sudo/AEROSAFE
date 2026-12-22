"""U6: find possible defects on a TFM slice inside the analysis zone.

Why the zone and the back-wall gate: TGC amplifies the back wall by (depth / reference)^2,
and in a TFM image its arcs from the far elements cross the slice centre well above the
wall itself (about 22-24 mm on a 30 mm plate, 40x brighter than a real flaw). A plain
"z <= wall - margin" mask does not remove them. ``gate_backwall`` therefore zeroes every
A-scan from just before that pair's back-wall echo, before TFM. Detection then runs only in
the analysis zone: the surface and the initial-bang dead zone are cut at the top, the back
wall with ``backwall_margin_mm`` at the bottom.

``size_mm`` of a defect is the width of its spot on the image at -6 dB from the spot peak.
It is NOT the crack length and must not be reported as one: the spot width is set by the
array resolution as much as by the flaw.

This module never imports the simulator.
"""

import logging
import math
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from aerosafe.config import Settings
from aerosafe.contracts.ascan import AScan, FMCMatrix
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.defect import Defect, DetectionResult
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.image import SliceImage
from aerosafe.ultrasound.imaging import tfm_reconstruct

logger = logging.getLogger(__name__)

MM_PER_M = 1000.0
_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def _speed_and_delay(settings: Settings, params: CalibrationParams | None) -> tuple[float, float]:
    if params is None:
        return settings.ultrasound.sound_speed_m_s, 0.0
    return params.sound_speed_m_s, params.electronics_delay_s


def analysis_mask(
    image: SliceImage,
    *,
    backwall_depth_mm: float,
    settings: Settings,
    params: CalibrationParams | None = None,
) -> NDArray[np.bool_]:
    """Pixels where a defect may be searched, shape of ``image.amplitudes``.

    Top: depth of the dead zone ``c * (dead_time_s - delay) / 2`` (or the first grid row).
    Bottom: ``backwall_depth_mm - backwall_margin_mm``. Speed and delay come from ``params``,
    otherwise the speed from settings and zero delay.
    """
    sound_speed_m_s, delay_s = _speed_and_delay(settings, params)
    ultrasound = settings.ultrasound
    dead_zone_mm = sound_speed_m_s * (ultrasound.dead_time_s - delay_s) / 2.0 * MM_PER_M
    z_top_mm = max(dead_zone_mm, float(image.z_grid_mm[0]))
    z_bottom_mm = backwall_depth_mm - ultrasound.backwall_margin_mm
    rows = (image.z_grid_mm >= z_top_mm) & (image.z_grid_mm <= z_bottom_mm)
    if not np.any(rows):
        raise ValueError(
            f"analysis zone is empty: from {z_top_mm:.2f} mm (dead zone) to {z_bottom_mm:.2f} mm "
            f"(back wall {backwall_depth_mm} mm minus {ultrasound.backwall_margin_mm} mm), "
            f"grid covers {image.z_grid_mm[0]:.2f}-{image.z_grid_mm[-1]:.2f} mm"
        )
    return np.broadcast_to(rows[:, np.newaxis], image.amplitudes.shape).copy()


def gate_backwall(
    fmc: FMCMatrix,
    geometry: ArrayGeometry,
    settings: Settings,
    *,
    backwall_depth_mm: float,
    params: CalibrationParams | None = None,
) -> FMCMatrix:
    """Zero each A-scan from ``backwall_margin_mm`` (one way) before its back-wall echo.

    For pair (tx, rx) the gate opens at
    ``delay + (hypot(x_tx - x_rx, 2 d) - 2 * backwall_margin_mm) / c``. Pixels of the analysis
    zone are reached earlier by every pair, so only back-wall energy is removed.
    """
    if fmc.n_elements != geometry.n_elements:
        raise ValueError(f"FMC has {fmc.n_elements} elements, geometry has {geometry.n_elements}")
    if backwall_depth_mm <= 0.0:
        raise ValueError("backwall_depth_mm must be positive")
    sound_speed_m_s, delay_s = _speed_and_delay(settings, params)
    margin_mm = settings.ultrasound.backwall_margin_mm
    element_x_mm = geometry.element_x_mm
    time_s = np.arange(fmc.n_samples, dtype=np.float64) / fmc.sample_rate_hz
    gated: list[AScan] = []
    for ascan in fmc.ascans:
        offset_mm = element_x_mm[ascan.element_tx] - element_x_mm[ascan.element_rx]
        gate_path_mm = math.hypot(offset_mm, 2.0 * backwall_depth_mm) - 2.0 * margin_mm
        gate_s = delay_s + gate_path_mm / MM_PER_M / sound_speed_m_s
        samples = np.where(time_s < gate_s, ascan.samples, 0.0).astype(np.float32)
        gated.append(ascan.model_copy(update={"samples": samples}))
    return FMCMatrix(n_elements=fmc.n_elements, ascans=gated)


def reconstruct_for_detection(
    fmc: FMCMatrix,
    geometry: ArrayGeometry,
    params: CalibrationParams,
    settings: Settings,
    *,
    backwall_depth_mm: float,
    x_grid_mm: NDArray[np.float64],
    z_grid_mm: NDArray[np.float64],
    position_index: int = 0,
) -> SliceImage:
    """Back-wall gate, then TFM with the calibrated speed and delay.

    The one path for reference slices and for inspected slices, so the threshold and the
    image it is applied to are made the same way.
    """
    gated = gate_backwall(
        fmc, geometry, settings, backwall_depth_mm=backwall_depth_mm, params=params
    )
    return tfm_reconstruct(
        gated,
        geometry,
        settings,
        x_grid_mm=x_grid_mm,
        z_grid_mm=z_grid_mm,
        sound_speed_m_s=params.sound_speed_m_s,
        electronics_delay_s=params.electronics_delay_s,
        position_index=position_index,
    )


def calibrate_detection_threshold(
    clean_images: Sequence[SliceImage],
    *,
    backwall_depth_mm: float,
    settings: Settings,
    params: CalibrationParams | None = None,
) -> float:
    """Maximum amplitude inside the analysis zone over clean reference slices, times
    ``detection_margin_factor``. The slices must come from ``reconstruct_for_detection``."""
    if not clean_images:
        raise ValueError("at least one clean reference slice is required")
    clean_max = 0.0
    for image in clean_images:
        mask = analysis_mask(
            image, backwall_depth_mm=backwall_depth_mm, settings=settings, params=params
        )
        clean_max = max(clean_max, float(np.max(image.amplitudes[mask])))
    if clean_max <= 0.0:
        raise ValueError("clean slices are all zero inside the analysis zone")
    threshold = clean_max * settings.ultrasound.detection_margin_factor
    logger.info("detection threshold %.4g from %d clean slices", threshold, len(clean_images))
    return threshold


def _risk_score(peak: float, threshold: float, size_mm: float, settings: Settings) -> float:
    ultrasound = settings.ultrasound
    amplitude_part = (peak / threshold - 1.0) / (ultrasound.risk_amp_scale - 1.0)
    size_part = size_mm / ultrasound.risk_size_scale_mm
    raw = ultrasound.risk_amp_weight * amplitude_part + ultrasound.risk_size_weight * size_part
    return 100.0 * float(np.clip(raw, 0.0, 1.0))


def detect_defects(
    image: SliceImage,
    params: CalibrationParams,
    settings: Settings,
    *,
    backwall_depth_mm: float,
    image_ref: str,
) -> DetectionResult:
    """Defects on one slice made by ``reconstruct_for_detection``.

    Pixels of the analysis zone at or above ``params.detection_threshold`` are grouped into
    8-connected clusters. Clusters smaller than ``min_defect_pixels`` are noise; clusters
    weaker than ``sidelobe_floor_frac`` of the strongest one are side or grating lobes.
    Each remaining cluster gives one ``Defect``:

    * ``x_mm``, ``depth_mm``: amplitude-weighted centroid;
    * ``peak_amplitude``: cluster maximum;
    * ``size_mm``: x extent of the cluster pixels at -6 dB from its peak plus one pixel, the
      width of the spot on the image, not the crack length;
    * ``risk_score = 100 * clip(w_a * (peak / threshold - 1) / (risk_amp_scale - 1)
      + w_s * size_mm / risk_size_scale_mm, 0, 1)``.

    A slice reconstructed without the back-wall gate shows back-wall arcs inside the zone
    and gives false alarms: use ``detect_from_fmc``.
    """
    if image.x_grid_mm.size < 2:
        raise ValueError("x_grid_mm needs at least 2 columns to measure the spot width")
    ultrasound = settings.ultrasound
    threshold = params.detection_threshold
    amplitudes = image.amplitudes.astype(np.float64)
    mask = analysis_mask(
        image, backwall_depth_mm=backwall_depth_mm, settings=settings, params=params
    )
    labels, n_clusters = ndimage.label(mask & (amplitudes >= threshold), structure=_EIGHT_CONNECTED)
    pixel_mm = float(np.median(np.diff(image.x_grid_mm)))

    clusters: list[tuple[NDArray[np.bool_], float]] = []
    for label in range(1, n_clusters + 1):
        cluster = labels == label
        if int(np.count_nonzero(cluster)) >= ultrasound.min_defect_pixels:
            clusters.append((cluster, float(np.max(amplitudes[cluster]))))
    strongest = max((peak for _, peak in clusters), default=0.0)

    defects: list[Defect] = []
    for cluster, peak in sorted(clusters, key=lambda item: item[1], reverse=True):
        if peak < ultrasound.sidelobe_floor_frac * strongest:
            continue
        weights = np.where(cluster, amplitudes, 0.0)
        total = float(np.sum(weights))
        x_mm = float(np.sum(weights.sum(axis=0) * image.x_grid_mm) / total)
        depth_mm = float(np.sum(weights.sum(axis=1) * image.z_grid_mm) / total)
        half_power_columns = np.nonzero(np.any(cluster & (amplitudes >= peak / 2.0), axis=0))[0]
        size_mm = float(
            image.x_grid_mm[half_power_columns[-1]] - image.x_grid_mm[half_power_columns[0]]
        )
        size_mm += pixel_mm
        defects.append(
            Defect(
                x_mm=x_mm,
                depth_mm=depth_mm,
                size_mm=size_mm,
                peak_amplitude=peak,
                risk_score=_risk_score(peak, threshold, size_mm, settings),
            )
        )
    logger.debug("%s: %d clusters above threshold, %d defects", image_ref, n_clusters, len(defects))
    return DetectionResult(defects=defects, image_ref=image_ref, detected_at=datetime.now(UTC))


def detect_from_fmc(
    fmc: FMCMatrix,
    geometry: ArrayGeometry,
    params: CalibrationParams,
    settings: Settings,
    *,
    backwall_depth_mm: float,
    x_grid_mm: NDArray[np.float64],
    z_grid_mm: NDArray[np.float64],
    image_ref: str,
    position_index: int = 0,
) -> tuple[SliceImage, DetectionResult]:
    """Full pipeline: back-wall gate, TFM, detection in the analysis zone."""
    image = reconstruct_for_detection(
        fmc,
        geometry,
        params,
        settings,
        backwall_depth_mm=backwall_depth_mm,
        x_grid_mm=x_grid_mm,
        z_grid_mm=z_grid_mm,
        position_index=position_index,
    )
    result = detect_defects(
        image, params, settings, backwall_depth_mm=backwall_depth_mm, image_ref=image_ref
    )
    return image, result
