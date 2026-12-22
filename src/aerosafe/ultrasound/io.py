"""U1: reading and writing single ultrasonic recordings.

* CSV exchange format with the team (oscilloscope export): header ``time_s,voltage_v``.
* Storage format: ``<stem>.npz`` with the voltage array plus a ``<stem>.json`` sidecar
  with every scalar field and the timestamp.

A file that cannot be read raises an exception. This module never falls back to
simulated data and must not import the simulator.
"""

import json
import logging
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from aerosafe.contracts.recording import UltrasoundRecording

logger = logging.getLogger(__name__)

TIME_COLUMN = "time_s"
VOLTAGE_COLUMN = "voltage_v"
MIN_SAMPLES = 16
SIDECAR_FORMAT = "aerosafe.ultrasound_recording"
SIDECAR_VERSION = 1


class RecordingFormatError(ValueError):
    """The file exists but its content is not a valid recording."""


def load_ascan_csv(path: Path | str, *, dt_rel_tol: float = 1e-6) -> UltrasoundRecording:
    """Read an oscilloscope CSV with header ``time_s,voltage_v`` (columns in any order).

    Checks: both columns present, at least ``MIN_SAMPLES`` finite rows, strictly
    increasing time, uniform step with ``max|dt - median(dt)| / median(dt) <= dt_rel_tol``.
    Oscilloscopes that print time with 6-7 significant digits need ``dt_rel_tol`` around
    1e-2; a missing sample (deviation 1.0) is still rejected.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as csv_file:
        header_line = csv_file.readline()
        if not header_line.strip():
            raise RecordingFormatError(
                f"{path.name}: file is empty, expected header time_s,voltage_v"
            )
        columns = [name.strip() for name in header_line.strip().split(",")]
        for required in (TIME_COLUMN, VOLTAGE_COLUMN):
            if required not in columns:
                raise RecordingFormatError(
                    f"{path.name}: column {required!r} missing, header is {columns}"
                )
        body = csv_file.read()
    if not body.strip():
        raise RecordingFormatError(f"{path.name}: no data rows after the header")
    try:
        table = np.loadtxt(StringIO(body), delimiter=",", ndmin=2, dtype=np.float64)
    except ValueError as exc:
        raise RecordingFormatError(f"{path.name}: non-numeric or malformed row: {exc}") from exc

    if table.shape[1] != len(columns):
        raise RecordingFormatError(
            f"{path.name}: {table.shape[1]} values per row, header has {len(columns)} columns"
        )
    time_s = table[:, columns.index(TIME_COLUMN)]
    voltage_v = table[:, columns.index(VOLTAGE_COLUMN)]
    n_samples = time_s.size
    if n_samples < MIN_SAMPLES:
        raise RecordingFormatError(
            f"{path.name}: {n_samples} samples, at least {MIN_SAMPLES} required"
        )
    non_finite = np.flatnonzero(~(np.isfinite(time_s) & np.isfinite(voltage_v)))
    if non_finite.size:
        raise RecordingFormatError(
            f"{path.name}: non-finite value in line {_file_line(int(non_finite[0]))}"
        )

    dt_s = np.diff(time_s)
    not_increasing = np.flatnonzero(dt_s <= 0.0)
    if not_increasing.size:
        row = int(not_increasing[0]) + 1
        raise RecordingFormatError(
            f"{path.name}: time does not strictly increase at line {_file_line(row)} "
            f"({time_s[row - 1]!r} -> {time_s[row]!r})"
        )
    median_dt_s = float(np.median(dt_s))
    deviation = np.abs(dt_s - median_dt_s) / median_dt_s
    worst = int(np.argmax(deviation))
    if deviation[worst] > dt_rel_tol:
        raise RecordingFormatError(
            f"{path.name}: non-uniform time step at line {_file_line(worst + 1)}: relative "
            f"deviation {deviation[worst]:.3g} exceeds dt_rel_tol={dt_rel_tol:.3g} "
            "(a missing sample gives 1.0; rounded oscilloscope time may need dt_rel_tol=1e-2)"
        )

    logger.debug("loaded %s: %d samples at %.6g Hz", path.name, n_samples, 1.0 / median_dt_s)
    return UltrasoundRecording(
        voltage_v=voltage_v,
        sample_rate_hz=1.0 / median_dt_s,
        t0_s=float(time_s[0]),
        source="file",
        recorded_at=datetime.now(UTC),
        channel_note=f"imported from {path.name}",
    )


def save_ascan_csv(recording: UltrasoundRecording, path: Path | str) -> None:
    """Write ``time_s,voltage_v`` with enough digits to read the same values back."""
    table = np.column_stack([recording.time_s, recording.voltage_v.astype(np.float64)])
    np.savetxt(
        Path(path),
        table,
        delimiter=",",
        fmt=("%.17g", "%.9g"),
        header=f"{TIME_COLUMN},{VOLTAGE_COLUMN}",
        comments="",
    )


def save_recording_npz(recording: UltrasoundRecording, path: Path | str) -> None:
    """Save the voltage array to ``path`` (``.npz``) and all other fields to a ``.json``."""
    npz_path = _require_npz(path)
    np.savez(npz_path, voltage_v=recording.voltage_v)
    sidecar = {
        "format": SIDECAR_FORMAT,
        "version": SIDECAR_VERSION,
        **recording.model_dump(mode="json", exclude={"voltage_v"}),
    }
    npz_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")


def load_recording_npz(path: Path | str) -> UltrasoundRecording:
    """Load a recording saved by ``save_recording_npz``."""
    npz_path = _require_npz(path)
    sidecar = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
    if sidecar.pop("format", None) != SIDECAR_FORMAT:
        raise RecordingFormatError(f"{npz_path.name}: sidecar is not {SIDECAR_FORMAT}")
    version = sidecar.pop("version", None)
    if version != SIDECAR_VERSION:
        raise RecordingFormatError(f"{npz_path.name}: unsupported sidecar version {version!r}")
    with np.load(npz_path, allow_pickle=False) as archive:
        if "voltage_v" not in archive:
            raise RecordingFormatError(f"{npz_path.name}: array 'voltage_v' missing")
        voltage_v: NDArray[np.float32] = archive["voltage_v"]
    return UltrasoundRecording.model_validate({**sidecar, "voltage_v": voltage_v})


def _require_npz(path: Path | str) -> Path:
    npz_path = Path(path)
    if npz_path.suffix != ".npz":
        raise ValueError(f"recording path must end with .npz, got {npz_path.name}")
    return npz_path


def _file_line(index: int) -> int:
    """1-based line number in the file for a 0-based data index (line 1 is the header)."""
    return index + 2
