"""U9: hot zones of a thermal frame and their agreement with the ultrasonic detection.

The thermal camera is the second, independent channel: a defect confirmed by two different
physical effects weighs more than one seen by a single channel. The camera sees the
surface of the part and resolves no depth, so the channels are compared along x only and
no depth is ever derived from a frame.

Only excesses over the air temperature are used (``temps_c - ambient_temp_c``): absolute
temperatures of different frames are not comparable without the air reference.
"""

import logging

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from aerosafe.config import Settings
from aerosafe.contracts.defect import DetectionResult
from aerosafe.contracts.fusion import DefectThermalCheck, ThermalFusion, ThermalZone
from aerosafe.contracts.thermal import HotZone, ThermalFrame, ThermalResult

logger = logging.getLogger(__name__)


class AmbientMissingError(ValueError):
    """The frame has no air temperature: excesses cannot be computed."""


def require_ambient(frame: ThermalFrame) -> float:
    """Air temperature of the frame; its absence is an error, never a silent zero."""
    if frame.ambient_temp_c is None:
        raise AmbientMissingError(
            "thermal frame has no ambient_temp_c: hot zones are measured over the air "
            "temperature, absolute temperatures are not compared"
        )
    return frame.ambient_temp_c


def ambient_deltas(frame: ThermalFrame) -> NDArray[np.float64]:
    """Excess over the air, ``temps_c - ambient_temp_c``."""
    return frame.temps_c.astype(np.float64) - require_ambient(frame)


def find_hot_zones(frame: ThermalFrame, settings: Settings) -> list[ThermalZone]:
    """Connected regions where the excess over the air reaches ``delta_threshold_c``.

    Pixels are grouped with ``scipy.ndimage.label`` (4-connectivity); regions smaller
    than ``min_zone_px`` are dropped as noise. The zone x is the delta-weighted centroid
    column mapped by ``ThermalSettings.col_to_x_mm``. Rows are kept as a pixel box only:
    the surface image gives no depth. Zones are sorted by x.
    """
    th = settings.thermal
    ambient_temp_c = require_ambient(frame)
    deltas_c = ambient_deltas(frame)
    labels, _ = ndimage.label(deltas_c >= th.delta_threshold_c)
    zones: list[ThermalZone] = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        rows, cols = box
        mask = labels[box] == index
        n_px = int(mask.sum())
        if n_px < th.min_zone_px:
            continue
        weights = np.where(mask, deltas_c[box], 0.0)
        columns = np.arange(cols.start, cols.stop, dtype=np.float64)
        centre_col = float((weights.sum(axis=0) * columns).sum() / weights.sum())
        max_delta_c = float(deltas_c[box][mask].max())
        zones.append(
            ThermalZone(
                row_px=rows.start,
                col_px=cols.start,
                height_px=rows.stop - rows.start,
                width_px=cols.stop - cols.start,
                n_px=n_px,
                max_delta_c=max_delta_c,
                max_temp_c=ambient_temp_c + max_delta_c,
                x_mm=th.col_to_x_mm(centre_col),
            )
        )
    zones.sort(key=lambda zone: zone.x_mm)
    logger.debug("%d hot zones found", len(zones))
    return zones


def fuse_channels(
    detection: DetectionResult,
    zones: list[ThermalZone],
    settings: Settings,
) -> ThermalFusion:
    """Agreement of the ultrasonic defects with the hot zones of the same part, along x.

    * A defect is confirmed when a zone lies within ``agree_radius_mm`` of its x
      (``|x_zone - x_defect| <= agree_radius_mm``); depth is not compared, the camera has
      none.
    * ``channels_agree`` is true when there are defects and every one is confirmed.
      Extra zones do not break the agreement: the surface also heats for other reasons.
    * No defects and no zones: true, both channels are silent and that is agreement too.
    * No defects but zones: false, the thermal channel sees what ultrasound does not.

    ``result.hot_zones`` repeats the zones in the existing ``HotZone`` contract.
    """
    radius_mm = settings.thermal.agree_radius_mm
    checks: list[DefectThermalCheck] = []
    for defect in detection.defects:
        distances_mm = [abs(zone.x_mm - defect.x_mm) for zone in zones]
        nearest_mm = min(distances_mm) if distances_mm else None
        checks.append(
            DefectThermalCheck(
                defect_id=defect.id,
                confirmed=nearest_mm is not None and nearest_mm <= radius_mm,
                nearest_zone_mm=nearest_mm,
            )
        )
    # with defects: all confirmed; without: agreement only when the frame is silent too
    agree = all(check.confirmed for check in checks) if checks else not zones
    hot_zones = [
        HotZone(
            row_px=zone.row_px,
            col_px=zone.col_px,
            height_px=zone.height_px,
            width_px=zone.width_px,
            max_temp_c=zone.max_temp_c,
        )
        for zone in zones
    ]
    confirmed = sum(check.confirmed for check in checks)
    logger.info(
        "thermal fusion: %d of %d defects confirmed, %d zones, agree=%s",
        confirmed,
        len(checks),
        len(zones),
        agree,
    )
    return ThermalFusion(
        result=ThermalResult(hot_zones=hot_zones, overlay_path=None, channels_agree=agree),
        zones=zones,
        checks=checks,
        scale_mm_per_px=settings.thermal.scale_mm_per_px,
        offset_x_mm=settings.thermal.offset_x_mm,
        agree_radius_mm=radius_mm,
    )


def analyse_frame(
    frame: ThermalFrame, detection: DetectionResult, settings: Settings
) -> ThermalFusion:
    """``find_hot_zones`` then ``fuse_channels`` on one frame and one detection."""
    return fuse_channels(detection, find_hot_zones(frame, settings), settings)
