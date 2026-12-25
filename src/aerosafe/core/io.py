"""P1: reading and writing vibration runs of the stand.

* CSV exchange format: header ``time_s,<channel>,<channel>,...``, one column per channel,
  the column name is the channel name.
* Storage format: ``<stem>.npz`` with one float32 array per channel.

Both keep everything except the samples in a ``<stem>.json`` sidecar (``RunMeta`` plus
format name and version). For a CSV the same metadata may be passed as an argument.

A file that cannot be read raises an exception. This module never falls back to
simulated data and must not import the simulator.
"""

import json
import logging
import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from aerosafe.config import Settings
from aerosafe.contracts.run import Channel, ChannelMeta, Run, RunMeta

logger = logging.getLogger(__name__)

TIME_COLUMN = "time_s"
MIN_SAMPLES = 256
SIDECAR_FORMAT = "aerosafe.vibration_run"
SIDECAR_VERSION = 1


class RunFormatError(ValueError):
    """The file exists but its content is not a valid vibration run."""


# --- CSV ----------------------------------------------------------------------------------


def load_run_csv(
    path: Path | str,
    settings: Settings,
    *,
    meta: RunMeta | None = None,
    dt_rel_tol: float = 1e-6,
) -> Run:
    """Read a stand CSV with header ``time_s`` and one column per channel (any order).

    Roles, placements and units come from ``meta`` or, without it, from the ``<stem>.json``
    sidecar; the columns must be exactly the channels described there.

    Checks: finite numbers, at least ``MIN_SAMPLES`` rows, strictly increasing time, uniform
    step with ``max|dt - median(dt)| / median(dt) <= dt_rel_tol``. The sample rate is
    ``1 / median(dt)``; a rate stated in the metadata must agree with it within
    ``dt_rel_tol`` and is then used as the exact value. Time printed with too few digits
    fails the step check: write more digits or raise ``dt_rel_tol`` deliberately.

    ``source`` is ``"file"``, except for a simulated run exported by ``save_run_csv``: its
    metadata say ``"synthetic"`` and the mark is kept, simulated data never pass for a
    recording of the stand.
    """
    path = Path(path)
    columns, lines, table = _read_table(path)
    if meta is None:
        meta = _read_csv_sidecar(path)
    names = [name for name in columns if name != TIME_COLUMN]
    described = [channel.name for channel in meta.channels]
    if set(names) != set(described):
        raise RunFormatError(
            f"{path.name}: channel columns {names} do not match the metadata channels {described}"
        )

    measured_rate_hz = _uniform_rate_hz(
        path, table[:, columns.index(TIME_COLUMN)], lines, dt_rel_tol
    )
    nominal_rate_hz = settings.vibration.sample_rate_hz
    if abs(measured_rate_hz - nominal_rate_hz) > 1e-3 * nominal_rate_hz:
        logger.warning(
            "%s: sample rate %.6g Hz differs from the configured logger rate %.6g Hz",
            path.name,
            measured_rate_hz,
            nominal_rate_hz,
        )
    channels = [
        _channel(
            channel,
            _agreed_rate_hz(path, channel, measured_rate_hz, dt_rel_tol),
            table[:, columns.index(channel.name)],
        )
        for channel in meta.channels
    ]
    logger.debug("loaded %s: %d channels, %d samples", path.name, len(channels), len(lines))
    source = "synthetic" if meta.source == "synthetic" else "file"
    return _run(meta.model_copy(update={"source": source}), channels)


def save_run_csv(run: Run, path: Path | str) -> None:
    """Write the run as CSV plus sidecar, with enough digits to read the same values back.

    One time column serves all channels, so they must share the rate and the length.
    """
    path = Path(path)
    if path.suffix == ".json":
        raise ValueError(f"{path.name}: .json is taken by the sidecar")
    meta = _run_meta(run)
    first = run.channels[0]
    for channel in run.channels:
        if channel.name == TIME_COLUMN or any(c in channel.name for c in ',\r\n"'):
            raise ValueError(f"channel name {channel.name!r} cannot be a CSV column")
        if channel.name != channel.name.strip():
            raise ValueError(f"channel name {channel.name!r} has spaces around it")
        if (channel.sample_rate_hz, channel.samples.size) != (
            first.sample_rate_hz,
            first.samples.size,
        ):
            raise ValueError("channels of a CSV run must share the sample rate and the length")
    time_s = np.arange(first.samples.size, dtype=np.float64) / first.sample_rate_hz
    table = np.column_stack([time_s, *(c.samples.astype(np.float64) for c in run.channels)])
    np.savetxt(
        path,
        table,
        delimiter=",",
        fmt=["%.17g", *["%.9g"] * len(run.channels)],
        header=",".join([TIME_COLUMN, *(channel.name for channel in run.channels)]),
        comments="",
        encoding="utf-8",
    )
    _write_sidecar(meta, path)


def _read_table(path: Path) -> tuple[list[str], list[int], NDArray[np.float64]]:
    """Column names, 1-based file line of every data row, and the finite values."""
    with path.open(encoding="utf-8-sig") as csv_file:
        header = csv_file.readline()
        if not header.strip():
            raise RunFormatError(f"{path.name}: no header, expected {TIME_COLUMN},<channel>,...")
        columns = [name.strip() for name in header.strip().split(",")]
        if TIME_COLUMN not in columns:
            raise RunFormatError(
                f"{path.name}: column {TIME_COLUMN!r} missing in line 1, header is {columns}"
            )
        if len(set(columns)) != len(columns):
            raise RunFormatError(f"{path.name}: repeated column names in line 1: {columns}")
        lines: list[int] = []
        rows: list[list[float]] = []
        for line_number, line in enumerate(csv_file, start=2):
            if not line.strip():
                continue
            rows.append(_parse_row(path, line_number, line, len(columns)))
            lines.append(line_number)
    if len(rows) < MIN_SAMPLES:
        raise RunFormatError(f"{path.name}: {len(rows)} samples, at least {MIN_SAMPLES} required")
    return columns, lines, np.array(rows, dtype=np.float64)


def _parse_row(path: Path, line_number: int, line: str, n_columns: int) -> list[float]:
    cells = line.strip().split(",")
    if len(cells) != n_columns:
        raise RunFormatError(
            f"{path.name}: {len(cells)} values in line {line_number}, header has {n_columns}"
        )
    try:
        values = [float(cell) for cell in cells]
    except ValueError as exc:
        raise RunFormatError(f"{path.name}: not a number in line {line_number}: {exc}") from exc
    if not all(math.isfinite(value) for value in values):
        raise RunFormatError(f"{path.name}: non-finite value in line {line_number}")
    return values


def _uniform_rate_hz(
    path: Path, time_s: NDArray[np.float64], lines: list[int], dt_rel_tol: float
) -> float:
    dt_s = np.diff(time_s)
    not_increasing = np.flatnonzero(dt_s <= 0.0)
    if not_increasing.size:
        row = int(not_increasing[0]) + 1
        raise RunFormatError(
            f"{path.name}: time does not strictly increase in line {lines[row]} "
            f"({float(time_s[row - 1])!r} -> {float(time_s[row])!r})"
        )
    median_dt_s = float(np.median(dt_s))
    deviation = np.abs(dt_s - median_dt_s) / median_dt_s
    worst = int(np.argmax(deviation))
    if deviation[worst] > dt_rel_tol:
        raise RunFormatError(
            f"{path.name}: non-uniform time step in line {lines[worst + 1]}: relative "
            f"deviation {deviation[worst]:.3g} exceeds dt_rel_tol={dt_rel_tol:.3g} "
            "(a missing sample gives 1.0; time rounded to microseconds gives about 1e-3)"
        )
    return 1.0 / median_dt_s


def _agreed_rate_hz(
    path: Path, channel: ChannelMeta, measured_rate_hz: float, dt_rel_tol: float
) -> float:
    stated_rate_hz = channel.sample_rate_hz
    if stated_rate_hz is None:
        return measured_rate_hz
    if abs(stated_rate_hz - measured_rate_hz) > dt_rel_tol * measured_rate_hz:
        raise RunFormatError(
            f"{path.name}: metadata state {stated_rate_hz:.9g} Hz for channel "
            f"{channel.name!r}, the time column gives {measured_rate_hz:.9g} Hz"
        )
    return stated_rate_hz


# --- NPZ ----------------------------------------------------------------------------------


def save_run_npz(run: Run, path: Path | str) -> None:
    """Save samples to ``path`` (``.npz``) and everything else to the ``.json`` sidecar."""
    npz_path = _require_npz(path)
    meta = _run_meta(run)
    arrays = {_array_key(index): channel.samples for index, channel in enumerate(run.channels)}
    np.savez(npz_path, **arrays)
    _write_sidecar(meta, npz_path)


def load_run_npz(path: Path | str) -> Run:
    """Load a run saved by ``save_run_npz``; ``source`` stays as it was saved."""
    npz_path = _require_npz(path)
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    meta = _read_sidecar(npz_path)
    if set(arrays) != {_array_key(index) for index in range(len(meta.channels))}:
        raise RunFormatError(
            f"{npz_path.name}: arrays {sorted(arrays)} do not match "
            f"{len(meta.channels)} channels of the sidecar"
        )
    channels: list[Channel] = []
    for index, channel in enumerate(meta.channels):
        if channel.sample_rate_hz is None:
            raise RunFormatError(f"{npz_path.name}: no sample_rate_hz for {channel.name!r}")
        channels.append(_channel(channel, channel.sample_rate_hz, arrays[_array_key(index)]))
    return _run(meta, channels)


def _array_key(index: int) -> str:
    """Arrays are numbered: a channel name must not be able to clash with ``np.savez``."""
    return f"ch_{index:03d}"


def _require_npz(path: Path | str) -> Path:
    npz_path = Path(path)
    if npz_path.suffix != ".npz":
        raise ValueError(f"run path must end with .npz, got {npz_path.name}")
    return npz_path


# --- metadata -----------------------------------------------------------------------------


def _run_meta(run: Run) -> RunMeta:
    """Metadata of ``run``; fails before anything is written if it could not be read back."""
    samples_only = {"channels": {"__all__": {"samples"}}}
    return RunMeta.model_validate(run.model_dump(exclude=samples_only))


def _write_sidecar(meta: RunMeta, data_path: Path) -> None:
    sidecar = {
        "format": SIDECAR_FORMAT,
        "version": SIDECAR_VERSION,
        **meta.model_dump(mode="json"),
    }
    data_path.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _read_csv_sidecar(csv_path: Path) -> RunMeta:
    sidecar_path = csv_path.with_suffix(".json")
    if not sidecar_path.is_file():
        raise RunFormatError(
            f"{csv_path.name}: channel roles are unknown, pass meta or put the sidecar "
            f"{sidecar_path.name} next to the file"
        )
    return _read_sidecar(csv_path)


def _read_sidecar(data_path: Path) -> RunMeta:
    sidecar_path = data_path.with_suffix(".json")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RunFormatError(f"{sidecar_path.name}: not valid JSON: {exc}") from exc
    if not isinstance(sidecar, dict) or sidecar.pop("format", None) != SIDECAR_FORMAT:
        raise RunFormatError(f"{sidecar_path.name}: sidecar is not {SIDECAR_FORMAT}")
    version = sidecar.pop("version", None)
    if version != SIDECAR_VERSION:
        raise RunFormatError(f"{sidecar_path.name}: unsupported sidecar version {version!r}")
    try:
        return RunMeta.model_validate(sidecar)
    except ValidationError as exc:
        raise RunFormatError(f"{sidecar_path.name}: {exc}") from exc


def _channel(meta: ChannelMeta, sample_rate_hz: float, samples: NDArray[np.floating]) -> Channel:
    fields = meta.model_dump(exclude={"sample_rate_hz"})
    return Channel.model_validate({**fields, "sample_rate_hz": sample_rate_hz, "samples": samples})


def _run(meta: RunMeta, channels: list[Channel]) -> Run:
    return Run.model_validate({**meta.model_dump(exclude={"channels"}), "channels": channels})
