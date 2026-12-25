"""P1: modal stand simulator, labelled scenarios, CSV and NPZ input of vibration runs."""

import ast
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy import signal

from aerosafe.config import Settings, VibrationSettings
from aerosafe.contracts.labels import GroundTruthLabel
from aerosafe.contracts.run import Channel, ChannelMeta, Run, RunMeta
from aerosafe.core import io, sim
from aerosafe.core.io import (
    RunFormatError,
    load_run_csv,
    load_run_npz,
    save_run_csv,
    save_run_npz,
)
from aerosafe.core.sim import Mode, ResponseChannel, StandSimulator
from aerosafe.evaluation.scenarios import Scenario, make_labeled_run, scenario_channels

SETTINGS = Settings()
T0 = datetime(2026, 12, 24, 9, 30, tzinfo=UTC)
RESPONSES = ("board", "holder", "frame")
SCENARIOS: tuple[Scenario, ...] = ("healthy", "loosened_board_mount", "shifted_holder_seat")


@cache
def labeled(scenario: Scenario, seed: int = 0) -> tuple[Run, GroundTruthLabel]:
    return make_labeled_run(scenario, SETTINGS, seed)


def transmissibility(run: Run, name: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Averaged FFT amplitude of a response divided by that of the reference, 1 Hz bins."""
    (reference,) = [c for c in run.channels if c.sensor_role == "reference"]
    response = run.channel(name)
    n = round(response.sample_rate_hz)
    freq_hz, response_psd = signal.welch(response.samples, response.sample_rate_hz, nperseg=n)
    _, reference_psd = signal.welch(reference.samples, reference.sample_rate_hz, nperseg=n)
    return freq_hz, np.sqrt(response_psd / np.maximum(reference_psd, 1e-30))


def peak(run: Run, name: str, low_hz: float, high_hz: float) -> tuple[float, float]:
    """Frequency and height of a transmissibility peak that is inside the band, not its edge."""
    freq_hz, ratio = transmissibility(run, name)
    band = np.flatnonzero((freq_hz >= low_hz) & (freq_hz <= high_hz))
    best = int(band[np.argmax(ratio[band])])
    assert best not in (band[0], band[-1]), "no resonance inside the band"
    return float(freq_hz[best]), float(ratio[best])


# --- simulator ------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    ("scenario", "board_hz", "holder_hz"),
    [
        ("healthy", 450.0, 120.0),
        ("loosened_board_mount", 380.0, 120.0),
        ("shifted_holder_seat", 450.0, 100.0),
    ],
)
def test_transmissibility_peaks(
    scenario: Scenario, board_hz: float, holder_hz: float, seed: int
) -> None:
    run, _ = labeled(scenario, seed)
    assert peak(run, "board", 250.0, 700.0)[0] == pytest.approx(board_hz, abs=10.0)
    for name in RESPONSES:  # the holder carries the whole model: its mode is on every sensor
        freq_hz, height = peak(run, name, 60.0, 200.0)
        assert freq_hz == pytest.approx(holder_hz, abs=5.0), name
        assert height > 5.0, name


def test_board_mode_is_seen_by_the_board_sensor_only() -> None:
    run, _ = labeled("healthy")
    ratios = {name: transmissibility(run, name) for name in RESPONSES}
    freq_hz, board = ratios["board"]
    at_board_mode = int(np.argmin(np.abs(freq_hz - 450.0)))
    assert board[at_board_mode] > 5.0
    assert ratios["holder"][1][at_board_mode] < 0.5
    assert ratios["frame"][1][at_board_mode] < 0.5


def test_loosened_board_mode_is_higher_than_healthy() -> None:
    healthy = peak(labeled("healthy")[0], "board", 250.0, 700.0)[1]
    loosened = peak(labeled("loosened_board_mount")[0], "board", 250.0, 700.0)[1]
    # peak height is about gain / (2 zeta): 0.40/0.06 against 0.64/0.08
    assert loosened / healthy == pytest.approx(1.2, abs=0.15)


def test_single_mode_follows_the_oscillator_formula() -> None:
    mode = Mode(freq_hz=300.0, zeta=0.05, gain=0.7)
    channel = ResponseChannel(name="board", placement="board", modes=[mode])
    run = StandSimulator([channel], SETTINGS, noise_std_m_s2=0.0).simulate_run(
        seed=3, run_id="r", assembly_id="a", duration_s=40.0
    )
    freq_hz, ratio = transmissibility(run, "board")
    band = (freq_hz >= 40.0) & (freq_hz <= 1100.0)
    r = freq_hz[band] / mode.freq_hz
    damping = 2.0 * mode.zeta * r
    expected = mode.gain * np.sqrt((1.0 + damping**2) / ((1.0 - r**2) ** 2 + damping**2))
    np.testing.assert_allclose(ratio[band], expected, rtol=0.05)


def test_normalised_response_does_not_depend_on_shaker_level() -> None:
    runs = [
        StandSimulator(
            scenario_channels("healthy"),
            SETTINGS,
            excitation_rms_m_s2=level,
            noise_std_m_s2=0.0,
        ).simulate_run(seed=1, run_id="r", assembly_id="a")
        for level in (1.0, 5.0)
    ]
    quiet, loud = (run.channel("board").samples for run in runs)
    assert np.std(loud) == pytest.approx(5.0 * np.std(quiet), rel=1e-5)
    (freq_hz, ratio), (_, loud_ratio) = (transmissibility(run, "board") for run in runs)
    band = (freq_hz >= 20.0) & (freq_hz <= 1200.0)
    np.testing.assert_allclose(loud_ratio[band], ratio[band], rtol=1e-4)


def test_simulated_run_shape_roles_and_source() -> None:
    run, _ = labeled("healthy")
    assert run.source == "synthetic"
    assert [c.sensor_role for c in run.channels] == ["reference", *["response"] * 3]
    assert [c.placement for c in run.channels] == [None, *RESPONSES]
    assert {c.sample_rate_hz for c in run.channels} == {3200.0}
    assert {c.samples.size for c in run.channels} == {32000}
    assert run.channels[0].duration_s == 10.0
    assert np.std(run.channels[0].samples) == pytest.approx(1.0, rel=1e-3)
    # the first and the last second have the same level: no start transient in the record
    board = run.channel("board").samples
    assert np.std(board[:3200]) == pytest.approx(np.std(board[-3200:]), rel=0.3)


def test_same_seed_is_bitwise_equal_other_seed_differs() -> None:
    first, _ = make_labeled_run("healthy", SETTINGS, 7)
    again, _ = make_labeled_run("healthy", SETTINGS, 7)
    other, _ = make_labeled_run("healthy", SETTINGS, 8)
    assert first.run_id == again.run_id != other.run_id
    for a, b, c in zip(first.channels, again.channels, other.channels, strict=True):
        assert a.samples.tobytes() == b.samples.tobytes()
        assert not np.array_equal(a.samples, c.samples)


def test_excitation_does_not_depend_on_the_modes() -> None:
    reference = [labeled(scenario, 5)[0].channels[0].samples for scenario in SCENARIOS]
    np.testing.assert_array_equal(reference[0], reference[1])
    np.testing.assert_array_equal(reference[0], reference[2])


def test_simulator_rejects_impossible_parameters() -> None:
    channel = scenario_channels("healthy")[0]
    high = ResponseChannel(
        name="board", placement="board", modes=[Mode(freq_hz=1600.0, zeta=0.03, gain=1.0)]
    )
    with pytest.raises(ValueError, match="Nyquist"):
        StandSimulator([high], SETTINGS)
    with pytest.raises(ValueError, match="unique"):
        StandSimulator([channel, channel], SETTINGS)
    with pytest.raises(ValueError, match="at least one"):
        StandSimulator([], SETTINGS)
    with pytest.raises(ValueError, match="excitation_rms_m_s2"):
        StandSimulator([channel], SETTINGS, excitation_rms_m_s2=0.0)
    with pytest.raises(ValueError, match="noise_std_m_s2"):
        StandSimulator([channel], SETTINGS, noise_std_m_s2=-1.0)
    with pytest.raises(ValueError, match="duration_s"):
        StandSimulator([channel], SETTINGS).simulate_run(
            seed=0, run_id="r", assembly_id="a", duration_s=0.0
        )
    with pytest.raises(ValidationError, match="zeta"):
        Mode(freq_hz=100.0, zeta=0.0, gain=1.0)


# --- scenarios: the answer stays out of the run ----------------------------------------------


def test_label_is_separate_and_the_run_does_not_tell_the_scenario() -> None:
    conditions = {}
    visible = set()
    for scenario in SCENARIOS:
        run, label = labeled(scenario)
        assert label.run_id == run.run_id
        conditions[scenario] = label.true_condition
        text = run.model_dump_json(exclude={"channels": {"__all__": {"samples"}}}).lower()
        for word in ("healthy", "loose", "shift", "changed", "scenario", "seat"):
            assert word not in text
        visible.add((run.assembly_id, run.mode, tuple(c.name for c in run.channels)))
    assert conditions == {
        "healthy": "healthy",
        "loosened_board_mount": "internal_mount_changed",
        "shifted_holder_seat": "housing_seat_changed",
    }
    assert len(visible) == 1
    assert len({labeled(scenario)[0].run_id for scenario in SCENARIOS}) == 3


def test_unknown_scenario_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown scenario"):
        scenario_channels("broken")  # type: ignore[arg-type]  # wrong name on purpose


# --- files ----------------------------------------------------------------------------------


def assert_same_run(restored: Run, original: Run) -> None:
    assert restored.model_dump(exclude={"channels"}) == original.model_dump(exclude={"channels"})
    for got, expected in zip(restored.channels, original.channels, strict=True):
        assert got.model_dump(exclude={"samples"}) == expected.model_dump(exclude={"samples"})
        assert got.samples.dtype == np.float32
        np.testing.assert_array_equal(got.samples, expected.samples)


def full_run() -> Run:
    """Short simulated run with every metadata field filled."""
    return StandSimulator(scenario_channels("healthy"), SETTINGS).simulate_run(
        seed=2,
        run_id="run-17",
        assembly_id="asm-2",
        duration_s=0.5,
        started_at=T0,
        mode="шум 20-1200 Гц",
        temperature_c=21.5,
    )


META = RunMeta(
    run_id="stand-1",
    assembly_id="asm-1",
    started_at=T0,
    channels=[
        ChannelMeta(name="shaker", unit="m/s^2", sensor_role="reference"),
        ChannelMeta(name="imu", unit="m/s^2", axis="z", sensor_role="response", placement="board"),
    ],
)


def stand_rows(n_samples: int = 300) -> list[str]:
    """Rows of a stand CSV, row ``k`` is line ``k + 2`` of the file."""
    return [
        f"{k / 3200.0:.9f},{np.sin(0.1 * k):.6f},{np.cos(0.1 * k):.6f}" for k in range(n_samples)
    ]


def write_csv(path: Path, rows: list[str], header: str = "time_s,shaker,imu") -> Path:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_csv_round_trip_keeps_values_and_synthetic_mark(tmp_path: Path) -> None:
    run = full_run()
    save_run_csv(run, tmp_path / "run.csv")
    header = (tmp_path / "run.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == "time_s,shaker,board,holder,frame"
    restored = load_run_csv(tmp_path / "run.csv", SETTINGS)
    assert restored.source == "synthetic"
    assert_same_run(restored, run)


def test_stand_csv_with_argument_and_with_sidecar_is_file(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "stand.csv", stand_rows())
    by_argument = load_run_csv(path, SETTINGS, meta=META)
    assert by_argument.source == "file"
    assert by_argument.run_id == "stand-1"
    imu = by_argument.channel("imu")
    assert (imu.sensor_role, imu.placement, imu.axis) == ("response", "board", "z")
    assert imu.sample_rate_hz == pytest.approx(3200.0, rel=1e-6)
    assert imu.samples.size == 300

    # a hand-written sidecar: no source, no sample rate
    sidecar = {
        "format": "aerosafe.vibration_run",
        "version": 1,
        **META.model_dump(mode="json", exclude={"source"}),
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
    assert_same_run(load_run_csv(path, SETTINGS), by_argument)


def test_csv_column_order_bom_and_blank_lines_are_accepted(tmp_path: Path) -> None:
    rows = [f"{imu},{t},{ref}" for t, ref, imu in (row.split(",") for row in stand_rows())]
    path = tmp_path / "stand.csv"
    text = "\n".join(["imu, time_s ,shaker", *rows[:10], "", *rows[10:], "", ""])
    path.write_text("\ufeff" + text, encoding="utf-8")
    run = load_run_csv(path, SETTINGS, meta=META)
    assert [channel.name for channel in run.channels] == ["shaker", "imu"]
    assert run.channel("shaker").samples[0] == 0.0
    assert run.channel("imu").samples[0] == 1.0


def replace_row(index: int, row: str) -> Callable[[list[str]], list[str]]:
    return lambda rows: [*rows[:index], row, *rows[index + 1 :]]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda rows: rows[:100] + rows[101:], "non-uniform time step in line 102"),
        (replace_row(50, "0.0,0.0,0.0"), "not strictly increase in line 52"),
        (replace_row(7, f"{7 / 3200.0:.9f},nan,0.0"), "non-finite value in line 9"),
        (replace_row(7, f"{7 / 3200.0:.9f},0.0,inf"), "non-finite value in line 9"),
        (replace_row(20, f"{20 / 3200.0:.9f},oops,0.0"), "not a number in line 22"),
        (replace_row(20, f"{20 / 3200.0:.9f},0.0"), "2 values in line 22"),
        (lambda rows: rows[:255], "255 samples, at least 256"),
        (lambda rows: [], "0 samples, at least 256"),
    ],
    ids=["gap", "backwards", "nan", "inf", "text", "short-row", "too-short", "header-only"],
)
def test_broken_csv_rows_are_rejected(
    tmp_path: Path, edit: Callable[[list[str]], list[str]], message: str
) -> None:
    path = write_csv(tmp_path / "bad.csv", edit(stand_rows()))
    with pytest.raises(RunFormatError, match=message):
        load_run_csv(path, SETTINGS, meta=META)


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("t,shaker,imu", "'time_s' missing"),
        ("time_s,shaker,shaker", "repeated column names"),
        ("time_s,shaker,gyro", "do not match the metadata channels"),
    ],
)
def test_broken_csv_header_is_rejected(tmp_path: Path, header: str, message: str) -> None:
    path = write_csv(tmp_path / "bad.csv", stand_rows(), header)
    with pytest.raises(RunFormatError, match=message):
        load_run_csv(path, SETTINGS, meta=META)


def test_empty_csv_and_missing_metadata_are_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(RunFormatError, match="no header"):
        load_run_csv(empty, SETTINGS, meta=META)
    path = write_csv(tmp_path / "stand.csv", stand_rows())
    with pytest.raises(RunFormatError, match="channel roles are unknown"):
        load_run_csv(path, SETTINGS)


def test_dt_tolerance_is_a_parameter(tmp_path: Path) -> None:
    rows = [f"{k / 3200.0:.6f},0.0,1.0" for k in range(300)]  # microsecond clock of a logger
    path = write_csv(tmp_path / "rounded.csv", rows)
    with pytest.raises(RunFormatError, match="dt_rel_tol"):
        load_run_csv(path, SETTINGS, meta=META)
    run = load_run_csv(path, SETTINGS, meta=META, dt_rel_tol=1e-2)
    assert run.channels[0].sample_rate_hz == pytest.approx(3200.0, rel=1e-2)


def test_stated_rate_must_agree_with_time_column(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "stand.csv", stand_rows())
    stated = [c.model_copy(update={"sample_rate_hz": 1600.0}) for c in META.channels]
    with pytest.raises(RunFormatError, match="metadata state 1600 Hz"):
        load_run_csv(path, SETTINGS, meta=META.model_copy(update={"channels": stated}))


def test_rate_other_than_configured_is_logged_not_rejected(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_csv(tmp_path / "stand.csv", stand_rows())
    other = Settings(vibration=VibrationSettings(sample_rate_hz=6400.0))
    with caplog.at_level(logging.WARNING, logger="aerosafe.core.io"):
        load_run_csv(path, SETTINGS, meta=META)
        assert caplog.records == []
        run = load_run_csv(path, other, meta=META)
    assert run.channels[0].sample_rate_hz == pytest.approx(3200.0)
    assert "differs from the configured logger rate" in caplog.text


def test_missing_files_raise_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_run_csv(tmp_path / "none.csv", SETTINGS)
    with pytest.raises(FileNotFoundError):
        load_run_csv(tmp_path / "none.csv", SETTINGS, meta=META)
    with pytest.raises(FileNotFoundError):
        load_run_npz(tmp_path / "none.npz")
    save_run_npz(full_run(), tmp_path / "run.npz")
    (tmp_path / "run.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_run_npz(tmp_path / "run.npz")


def test_npz_round_trip_with_all_metadata(tmp_path: Path) -> None:
    run = full_run()
    save_run_npz(run, tmp_path / "run.npz")
    sidecar = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert (sidecar["format"], sidecar["version"]) == ("aerosafe.vibration_run", 1)
    assert "samples" not in sidecar["channels"][0]
    restored = load_run_npz(tmp_path / "run.npz")
    assert_same_run(restored, run)
    assert (restored.source, restored.temperature_c) == ("synthetic", 21.5)
    assert restored.started_at == T0

    stand = load_run_csv(write_csv(tmp_path / "s.csv", stand_rows()), SETTINGS, meta=META)
    save_run_npz(stand, tmp_path / "stand.npz")
    restored = load_run_npz(tmp_path / "stand.npz")
    assert restored.source == "file"
    assert_same_run(restored, stand)


def test_npz_keeps_channels_of_different_rate_and_any_name(tmp_path: Path) -> None:
    run = full_run()
    slow = Channel(
        name="file",  # a keyword of np.savez
        unit="m/s^2",
        sample_rate_hz=800.0,
        sensor_role="response",
        placement="frame",
        samples=np.arange(400, dtype=np.float32),
    )
    mixed = run.model_copy(update={"channels": [run.channels[0], slow]})
    save_run_npz(mixed, tmp_path / "mixed.npz")
    assert_same_run(load_run_npz(tmp_path / "mixed.npz"), mixed)
    with pytest.raises(ValueError, match="share the sample rate"):
        save_run_csv(mixed, tmp_path / "mixed.csv")
    assert not (tmp_path / "mixed.csv").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format": "aerosafe.ultrasound_recording"}, "sidecar is not"),
        ({"version": 2}, "unsupported sidecar version 2"),
        ({"true_condition": "healthy"}, "true_condition"),
        ({"channels": []}, "channels"),
    ],
)
def test_npz_with_foreign_sidecar_is_rejected(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    save_run_npz(full_run(), tmp_path / "run.npz")
    sidecar_path = tmp_path / "run.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar_path.write_text(json.dumps({**sidecar, **change}), encoding="utf-8")
    with pytest.raises(RunFormatError, match=message):
        load_run_npz(tmp_path / "run.npz")


def test_broken_npz_content_is_rejected(tmp_path: Path) -> None:
    save_run_npz(full_run(), tmp_path / "run.npz")
    np.savez(tmp_path / "run.npz", ch_000=np.zeros(10, dtype=np.float32))
    with pytest.raises(RunFormatError, match="do not match"):
        load_run_npz(tmp_path / "run.npz")
    (tmp_path / "run.json").write_text("{", encoding="utf-8")
    with pytest.raises(RunFormatError, match="not valid JSON"):
        load_run_npz(tmp_path / "run.npz")
    with pytest.raises(ValueError, match=r"\.npz"):
        load_run_npz(tmp_path / "run.csv")


def test_unreadable_run_is_not_written(tmp_path: Path) -> None:
    """A response sensor without placement could not be read back: nothing is written."""
    channel = Channel(
        name="imu", unit="m/s^2", sample_rate_hz=100.0, sensor_role="response", samples=[0.0, 1.0]
    )
    run = full_run().model_copy(update={"channels": [channel]})
    for save, name in ((save_run_npz, "run.npz"), (save_run_csv, "run.csv")):
        with pytest.raises(ValidationError, match="placement"):
            save(run, tmp_path / name)
    assert list(tmp_path.iterdir()) == []


# --- guards ---------------------------------------------------------------------------------


def test_io_does_not_import_simulator() -> None:
    tree = ast.parse(Path(io.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert "sim" not in (node.module or "").split(".")
            assert "sim" not in {alias.name for alias in node.names}
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "sim" not in alias.name.split(".")


def test_core_does_not_name_mechanical_causes() -> None:
    for module in (io, sim):
        text = Path(module.__file__).read_text(encoding="utf-8").lower()
        for word in ("loosen", "shifted", "healthy", "ослаб", "сдвин"):
            assert word not in text, (module.__name__, word)
