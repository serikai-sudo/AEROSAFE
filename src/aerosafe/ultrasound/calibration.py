"""U3: time calibration on a reference block of known thickness.

Depth of an echo is ``depth_mm = sound_speed_m_s * (t - electronics_delay_s) / 2 * 1000``.
The back-wall echo of a reference block gives the electronics delay (known speed), the speed
(known delay) or both at once (two blocks of different thickness).

Echoes are searched only after ``preprocess_recording`` and through ``display_envelope``,
outside the dead zone after the initial bang. A bright peak alone is not proof of an echo:
it must rise above ``echo_min_peak_to_median`` times the envelope median in the search zone.
This module never imports the simulator.
"""

import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from aerosafe.config import Settings
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.recording import UltrasoundRecording
from aerosafe.ultrasound.preprocessing import display_envelope, preprocess_recording

logger = logging.getLogger(__name__)

MM_PER_M = 1000.0
CALIBRATION_FORMAT = "aerosafe.calibration"
CALIBRATION_VERSION = 1
CALIBRATION_FILE_NAME = "calibration.json"
# A decaying bang tail has its maximum at the start of the search zone; a separated echo
# rises from a low level. Zone-start envelope at or above this fraction of the peak means
# the bang has not decayed by the end of the dead zone.
RINGDOWN_EDGE_FRAC = 0.5


class EchoNotFoundError(ValueError):
    """No trustworthy back-wall echo in the search zone of a recording."""


class CalibrationError(ValueError):
    """Calibration inputs or results are physically impossible."""


def find_backwall_time_s(
    recording: UltrasoundRecording,
    settings: Settings,
    *,
    search_from_s: float | None = None,
) -> float:
    """Time of the back-wall echo: envelope maximum after the dead zone.

    Raises ``EchoNotFoundError`` when the zone is empty, when the peak does not exceed
    ``echo_min_peak_to_median`` times the envelope median, or when the envelope at the
    start of the zone is at or above ``RINGDOWN_EDGE_FRAC`` of the peak (the initial bang has
    not decayed: increase ``dead_time_s``).
    """
    ultrasound = settings.ultrasound
    start_s = ultrasound.dead_time_s
    if search_from_s is not None:
        start_s = max(start_s, search_from_s)

    processed = preprocess_recording(recording, settings)
    envelope_v = display_envelope(processed.voltage_v, processed.sample_rate_hz, settings)
    time_s = recording.time_s
    zone = time_s >= start_s
    if not np.any(zone):
        raise EchoNotFoundError(
            f"search zone starts at {start_s * 1e6:.3f} us, after the recording ends "
            f"at {time_s[-1] * 1e6:.3f} us"
        )

    zone_envelope_v = envelope_v[zone]
    zone_time_s = time_s[zone]
    peak_index = int(np.argmax(zone_envelope_v))
    peak_v = float(zone_envelope_v[peak_index])
    median_v = float(np.median(zone_envelope_v))
    ratio = peak_v / median_v if median_v > 0.0 else float("inf")
    if ratio < ultrasound.echo_min_peak_to_median:
        raise EchoNotFoundError(
            f"no echo after {start_s * 1e6:.3f} us: envelope peak is {ratio:.2f} x median, "
            f"at least {ultrasound.echo_min_peak_to_median:.2f} x required"
        )

    peak_time_s = float(zone_time_s[peak_index])
    if zone_envelope_v[0] >= RINGDOWN_EDGE_FRAC * peak_v:
        raise EchoNotFoundError(
            f"envelope at the start of the search zone ({start_s * 1e6:.3f} us) is "
            f"{zone_envelope_v[0] / peak_v:.2f} of the peak at {peak_time_s * 1e6:.3f} us: "
            "the initial bang has not decayed, increase dead_time_s"
        )
    logger.debug("back-wall echo at %.4f us, %.1f x median", peak_time_s * 1e6, ratio)
    return peak_time_s


def _checked_delay_s(delay_s: float, sample_rate_hz: float) -> float:
    """Negative delays within one sample are timing jitter and become 0; larger are errors."""
    if delay_s < -1.0 / sample_rate_hz:
        raise CalibrationError(
            f"electronics delay {delay_s * 1e6:.4f} us is negative by more than one sample: "
            "check the reference thickness and the sound speed"
        )
    return max(delay_s, 0.0)


def calibrate_delay(
    recording: UltrasoundRecording,
    *,
    known_thickness_mm: float,
    sound_speed_m_s: float,
    settings: Settings,
) -> float:
    """Electronics delay from one reference of known thickness and known sound speed."""
    if known_thickness_mm <= 0.0 or sound_speed_m_s <= 0.0:
        raise CalibrationError("thickness and sound speed must be positive")
    backwall_s = find_backwall_time_s(recording, settings)
    delay_s = backwall_s - 2.0 * known_thickness_mm / MM_PER_M / sound_speed_m_s
    return _checked_delay_s(delay_s, recording.sample_rate_hz)


def calibrate_speed(
    recording: UltrasoundRecording,
    *,
    known_thickness_mm: float,
    electronics_delay_s: float,
    settings: Settings,
) -> float:
    """Sound speed from one reference of known thickness and known electronics delay."""
    if known_thickness_mm <= 0.0:
        raise CalibrationError("thickness must be positive")
    backwall_s = find_backwall_time_s(recording, settings)
    travel_s = backwall_s - electronics_delay_s
    if travel_s <= 0.0:
        raise CalibrationError(
            f"back-wall echo at {backwall_s * 1e6:.4f} us is not after the electronics delay "
            f"{electronics_delay_s * 1e6:.4f} us"
        )
    return 2.0 * known_thickness_mm / MM_PER_M / travel_s


def calibrate_two_references(
    recording_thin: UltrasoundRecording,
    thickness_thin_mm: float,
    recording_thick: UltrasoundRecording,
    thickness_thick_mm: float,
    settings: Settings,
) -> tuple[float, float]:
    """Sound speed and electronics delay together from two references.

    ``c = 2 (d2 - d1) / (t2 - t1)``, ``delay = t1 - 2 d1 / c``. Returns
    ``(sound_speed_m_s, electronics_delay_s)``.
    """
    if thickness_thin_mm <= 0.0 or thickness_thick_mm <= thickness_thin_mm:
        raise CalibrationError(
            f"need 0 < thin < thick, got {thickness_thin_mm} mm and {thickness_thick_mm} mm"
        )
    thin_s = find_backwall_time_s(recording_thin, settings)
    thick_s = find_backwall_time_s(recording_thick, settings)
    if thick_s <= thin_s:
        raise CalibrationError(
            f"thick reference echo ({thick_s * 1e6:.4f} us) is not later than the thin one "
            f"({thin_s * 1e6:.4f} us)"
        )
    sound_speed_m_s = 2.0 * (thickness_thick_mm - thickness_thin_mm) / MM_PER_M / (thick_s - thin_s)
    delay_s = thin_s - 2.0 * thickness_thin_mm / MM_PER_M / sound_speed_m_s
    sample_rate_hz = min(recording_thin.sample_rate_hz, recording_thick.sample_rate_hz)
    return sound_speed_m_s, _checked_delay_s(delay_s, sample_rate_hz)


def depth_mm(time_s: float, params: CalibrationParams) -> float:
    """Reflector depth for an echo arriving at ``time_s``."""
    return params.sound_speed_m_s * (time_s - params.electronics_delay_s) / 2.0 * MM_PER_M


def measure_repeatability(recordings: Sequence[UltrasoundRecording], settings: Settings) -> float:
    """Coefficient of variation of the back-wall time over repeated recordings."""
    if len(recordings) < 2:
        raise CalibrationError(f"repeatability needs at least 2 recordings, got {len(recordings)}")
    times_s = np.array([find_backwall_time_s(rec, settings) for rec in recordings])
    return float(np.std(times_s, ddof=1) / np.mean(times_s))


def build_calibration(
    *,
    sound_speed_m_s: float,
    electronics_delay_s: float,
    source: str,
    settings: Settings,
    repeat_recordings: Sequence[UltrasoundRecording] | None = None,
    detection_threshold: float | None = None,
) -> CalibrationParams:
    """Assemble ``CalibrationParams``.

    ``detection_threshold`` defaults to the U3 echo criterion (peak / median of the envelope)
    that accepted the back-wall echo. Pass the defect threshold from
    ``detection.calibrate_detection_threshold`` (U6) to store it instead.
    """
    repeatability_cv = (
        None if repeat_recordings is None else measure_repeatability(repeat_recordings, settings)
    )
    return CalibrationParams(
        sound_speed_m_s=sound_speed_m_s,
        electronics_delay_s=electronics_delay_s,
        detection_threshold=(
            settings.ultrasound.echo_min_peak_to_median
            if detection_threshold is None
            else detection_threshold
        ),
        repeatability_cv=repeatability_cv,
        calibrated_at=datetime.now(UTC),
        source=source,
    )


def _calibration_path(settings: Settings, path: Path | None) -> Path:
    return settings.data_dir / CALIBRATION_FILE_NAME if path is None else Path(path)


def save_calibration(
    params: CalibrationParams, settings: Settings, *, path: Path | None = None
) -> Path:
    """Write calibration JSON (default ``data_dir/calibration.json``) and return its path."""
    target = _calibration_path(settings, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CALIBRATION_FORMAT,
        "version": CALIBRATION_VERSION,
        **params.model_dump(mode="json"),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("calibration saved to %s", target)
    return target


def load_calibration(settings: Settings, *, path: Path | None = None) -> CalibrationParams:
    """Read calibration JSON written by ``save_calibration``."""
    source = _calibration_path(settings, path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("format") != CALIBRATION_FORMAT:
        raise CalibrationError(f"{source}: not a {CALIBRATION_FORMAT} file")
    if payload.get("version") != CALIBRATION_VERSION:
        raise CalibrationError(
            f"{source}: unsupported calibration version {payload.get('version')!r}"
        )
    fields = {key: value for key, value in payload.items() if key not in ("format", "version")}
    return CalibrationParams.model_validate(fields)
