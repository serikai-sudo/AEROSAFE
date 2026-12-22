"""Tests for U1 single-recording I/O: CSV import/export and NPZ+JSON storage."""

import ast
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from aerosafe.config import Settings
from aerosafe.contracts import UltrasoundRecording
from aerosafe.ultrasound import io as us_io
from aerosafe.ultrasound.io import (
    RecordingFormatError,
    load_ascan_csv,
    load_recording_npz,
    save_ascan_csv,
    save_recording_npz,
)
from aerosafe.ultrasound.sim import synthesize_recording

SETTINGS = Settings()
FS_HZ = 125e6


def make_recording(**overrides: object) -> UltrasoundRecording:
    base = synthesize_recording(SETTINGS, specimen_thickness_mm=5.0, n_samples=512, seed=1)
    return UltrasoundRecording.model_validate({**base.model_dump(), **overrides})


def write_csv(path: Path, header: str, rows: list[tuple[str, ...]]) -> Path:
    lines = [header, *(",".join(row) for row in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def uniform_rows(n: int = 32, dt_s: float = 1.0 / FS_HZ) -> list[tuple[str, ...]]:
    return [(repr(k * dt_s), repr(0.001 * k)) for k in range(n)]


# --- CSV ------------------------------------------------------------------------------


@pytest.mark.parametrize("t0_s", [0.0, -1.5e-6], ids=["t0_zero", "pretrigger"])
def test_csv_round_trip(tmp_path: Path, t0_s: float) -> None:
    recording = make_recording(t0_s=t0_s)
    path = tmp_path / "echo.csv"
    save_ascan_csv(recording, path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == "time_s,voltage_v"

    loaded = load_ascan_csv(path)
    np.testing.assert_array_equal(loaded.voltage_v, recording.voltage_v)
    assert loaded.sample_rate_hz == pytest.approx(recording.sample_rate_hz, rel=1e-9)
    assert loaded.t0_s == pytest.approx(recording.t0_s, rel=1e-9, abs=1e-15)
    assert loaded.source == "file"
    assert loaded.channel_note == "imported from echo.csv"


def test_csv_columns_in_any_order(tmp_path: Path) -> None:
    rows = [(v, t) for t, v in uniform_rows()]
    loaded = load_ascan_csv(write_csv(tmp_path / "swapped.csv", "voltage_v, time_s", rows))
    assert loaded.voltage_v.size == 32
    assert loaded.sample_rate_hz == pytest.approx(FS_HZ, rel=1e-9)


def test_csv_missing_column(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "bad.csv", "time_s,amplitude", uniform_rows())
    with pytest.raises(RecordingFormatError, match="'voltage_v' missing"):
        load_ascan_csv(path)


def test_csv_time_not_increasing(tmp_path: Path) -> None:
    rows = uniform_rows()
    rows[10], rows[11] = rows[11], rows[10]
    with pytest.raises(RecordingFormatError, match="strictly increase at line 13"):
        load_ascan_csv(write_csv(tmp_path / "bad.csv", "time_s,voltage_v", rows))


def test_csv_non_uniform_step(tmp_path: Path) -> None:
    rows = uniform_rows()
    del rows[20]
    with pytest.raises(RecordingFormatError, match="non-uniform time step"):
        load_ascan_csv(write_csv(tmp_path / "gap.csv", "time_s,voltage_v", rows))


def test_csv_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(RecordingFormatError, match="empty"):
        load_ascan_csv(path)


def test_csv_header_only(tmp_path: Path) -> None:
    with pytest.raises(RecordingFormatError, match="no data rows"):
        load_ascan_csv(write_csv(tmp_path / "header.csv", "time_s,voltage_v", []))


def test_csv_too_few_samples(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "short.csv", "time_s,voltage_v", uniform_rows(15))
    with pytest.raises(RecordingFormatError, match="at least 16"):
        load_ascan_csv(path)


@pytest.mark.parametrize("bad_value", ["abc", "nan"], ids=["text", "nan"])
def test_csv_bad_values(tmp_path: Path, bad_value: str) -> None:
    rows = uniform_rows()
    rows[5] = (rows[5][0], bad_value)
    with pytest.raises(RecordingFormatError):
        load_ascan_csv(write_csv(tmp_path / "bad.csv", "time_s,voltage_v", rows))


def test_csv_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_ascan_csv(tmp_path / "does_not_exist.csv")


def test_csv_rounded_oscilloscope_time_needs_looser_tolerance(tmp_path: Path) -> None:
    # Pre-trigger offset that is not a multiple of the step, time printed with 7 digits.
    t0_s = -1.234567891e-6
    rows = [(f"{t0_s + k / FS_HZ:.6e}", f"{0.001 * k:.6e}") for k in range(4096)]
    path = write_csv(tmp_path / "scope.csv", "time_s,voltage_v", rows)
    with pytest.raises(RecordingFormatError, match="dt_rel_tol"):
        load_ascan_csv(path)
    assert load_ascan_csv(path, dt_rel_tol=1e-2).sample_rate_hz == pytest.approx(FS_HZ, rel=1e-3)

    del rows[100]
    gap_path = write_csv(tmp_path / "scope_gap.csv", "time_s,voltage_v", rows)
    with pytest.raises(RecordingFormatError, match="non-uniform"):
        load_ascan_csv(gap_path, dt_rel_tol=1e-2)


# --- NPZ + JSON ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {
            "specimen_id": "AL-6061-block-1",
            "gain_db": 24.5,
            "source": "hardware",
            "t0_s": -2e-7,
            "channel_note": "element 3",
            "recorded_at": datetime(2026, 12, 22, 9, 30, 15, 123456, tzinfo=UTC),
        },
    ],
    ids=["none_fields", "all_fields"],
)
def test_npz_round_trip(tmp_path: Path, overrides: dict[str, object]) -> None:
    recording = make_recording(**overrides)
    path = tmp_path / "rec.npz"
    save_recording_npz(recording, path)
    sidecar = json.loads((tmp_path / "rec.json").read_text(encoding="utf-8"))
    assert sidecar["format"] == "aerosafe.ultrasound_recording"
    assert "voltage_v" not in sidecar

    loaded = load_recording_npz(path)
    assert loaded.model_dump(exclude={"voltage_v"}) == recording.model_dump(exclude={"voltage_v"})
    assert loaded.voltage_v.dtype == np.float32
    np.testing.assert_array_equal(loaded.voltage_v, recording.voltage_v)


def test_npz_requires_npz_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.npz"):
        save_recording_npz(make_recording(), tmp_path / "rec.bin")


def test_npz_rejects_foreign_sidecar(tmp_path: Path) -> None:
    path = tmp_path / "rec.npz"
    save_recording_npz(make_recording(), path)
    (tmp_path / "rec.json").write_text(json.dumps({"format": "other"}), encoding="utf-8")
    with pytest.raises(RecordingFormatError, match="sidecar"):
        load_recording_npz(path)


# --- contract ---------------------------------------------------------------------------------


def test_recording_time_axis_and_validation() -> None:
    recording = make_recording(t0_s=-1e-6)
    assert recording.duration_s == pytest.approx(512 / FS_HZ)
    assert recording.time_s[0] == -1e-6
    assert recording.time_s[1] - recording.time_s[0] == pytest.approx(1 / FS_HZ)
    with pytest.raises(ValueError, match="read-only"):
        recording.time_s[0] = 0.0
    with pytest.raises(ValidationError, match="source"):
        make_recording(source="scope")
    with pytest.raises(ValidationError, match="thickness_mm"):
        make_recording(thickness_mm=0.0)


# --- guard: a failed read must never be replaced by simulated data -----------------------------


FORBIDDEN_NAMES = {"synthesize_recording", "demo_recording", "SyntheticFMCSource"}


def test_io_does_not_import_simulator() -> None:
    tree = ast.parse(Path(us_io.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "sim" not in alias.name.split("."), alias.name
        elif isinstance(node, ast.ImportFrom):
            module_parts = (node.module or "").split(".")
            assert "sim" not in module_parts, node.module
            for alias in node.names:
                assert alias.name != "sim", "imports sim module"
                assert alias.name not in FORBIDDEN_NAMES, alias.name
        elif isinstance(node, ast.Name | ast.Attribute):
            name = node.id if isinstance(node, ast.Name) else node.attr
            assert name not in FORBIDDEN_NAMES, name
