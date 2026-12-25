"""Validation, serialization and isolation tests for aerosafe.contracts."""

import ast
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

import aerosafe
import aerosafe.contracts
from aerosafe.contracts import (
    Assembly,
    Channel,
    ChannelMeta,
    ChannelQuality,
    QualityIssue,
    Result,
    Run,
    RunMeta,
    RunQuality,
)
from aerosafe.contracts.labels import GroundTruthLabel

NOW = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)
ANSWER_FIELDS = {"true_condition", "label", "ground_truth"}
SRC_ROOT = Path(aerosafe.__file__).parent
LABELS_MODULE = "aerosafe.contracts.labels"


def make_channel(name: str = "imu_x", **overrides: object) -> Channel:
    fields: dict[str, object] = {
        "name": name,
        "axis": "x",
        "unit": "m/s^2",
        "sample_rate_hz": 1000.0,
        "sensor_role": "response",
        "samples": np.sin(np.linspace(0.0, 20.0, 256)).astype(np.float32),
    }
    fields.update(overrides)
    return Channel.model_validate(fields)


def make_run(**overrides: object) -> Run:
    fields: dict[str, object] = {
        "run_id": "run-001",
        "assembly_id": "asm-1",
        "source": "synthetic",
        "started_at": NOW,
        "mode": "sine sweep 20-500 Hz",
        "temperature_c": 22.5,
        "channels": [
            make_channel("imu_x"),
            make_channel("ref_z", axis="z", sensor_role="reference", sample_rate_hz=2000.0),
        ],
    }
    fields.update(overrides)
    return Run.model_validate(fields)


# --- Run and Channel -------------------------------------------------------------------


def test_valid_run_with_two_channels() -> None:
    run = make_run()
    assert [channel.name for channel in run.channels] == ["imu_x", "ref_z"]
    assert run.channel("ref_z").sensor_role == "reference"
    assert run.channel("imu_x").duration_s == pytest.approx(256 / 1000.0)
    with pytest.raises(KeyError):
        run.channel("missing")


def assert_runs_equal(restored: Run, original: Run) -> None:
    assert restored.model_dump(exclude={"channels"}) == original.model_dump(exclude={"channels"})
    for restored_channel, channel in zip(restored.channels, original.channels, strict=True):
        assert restored_channel.model_dump(exclude={"samples"}) == channel.model_dump(
            exclude={"samples"}
        )
        assert restored_channel.samples.dtype == np.float32
        np.testing.assert_array_equal(restored_channel.samples, channel.samples)


def test_run_round_trip_without_loss() -> None:
    run = make_run()
    dumped = run.model_dump()
    assert isinstance(dumped["channels"][0]["samples"], list)
    assert_runs_equal(Run.model_validate(dumped), run)
    assert_runs_equal(Run.model_validate_json(run.model_dump_json()), run)


def test_run_rejects_empty_assembly_id() -> None:
    with pytest.raises(ValidationError, match="assembly_id"):
        make_run(assembly_id="")


def test_run_rejects_no_channels() -> None:
    with pytest.raises(ValidationError, match="channels"):
        make_run(channels=[])


def test_run_rejects_duplicate_channel_names() -> None:
    with pytest.raises(ValidationError, match="duplicate channel names"):
        make_run(channels=[make_channel("imu_x"), make_channel("imu_x", axis="y")])


def test_run_rejects_temperature_below_absolute_zero_and_naive_time() -> None:
    with pytest.raises(ValidationError, match="temperature_c"):
        make_run(temperature_c=-300.0)
    with pytest.raises(ValidationError, match="started_at"):
        make_run(started_at=datetime(2026, 1, 1))  # noqa: DTZ001  # naive datetime on purpose


def test_channel_rejects_empty_unit() -> None:
    with pytest.raises(ValidationError, match="unit"):
        make_channel(unit="")


@pytest.mark.parametrize("sample_rate_hz", [0.0, -100.0])
def test_channel_rejects_non_positive_sample_rate(sample_rate_hz: float) -> None:
    with pytest.raises(ValidationError, match="sample_rate_hz"):
        make_channel(sample_rate_hz=sample_rate_hz)


def test_channel_samples_are_float32_read_only() -> None:
    channel = make_channel(samples=[0.0, 1.5, -2.0])
    assert channel.samples.dtype == np.float32
    with pytest.raises(ValueError, match="read-only"):
        channel.samples[0] = 1.0


@pytest.mark.parametrize(
    "bad_samples",
    [[], [1.0, float("nan")], [[1.0, 2.0], [3.0, 4.0]]],
    ids=["empty", "nan", "2d"],
)
def test_channel_rejects_bad_samples(bad_samples: object) -> None:
    with pytest.raises(ValidationError, match="samples"):
        make_channel(samples=bad_samples)


def test_channel_vocabulary_role_placement_source() -> None:
    channel = make_channel(placement="board")
    assert (channel.sensor_role, channel.placement) == ("response", "board")
    assert make_channel().placement is None
    for bad in ({"sensor_role": "onboard"}, {"sensor_role": None}, {"placement": "antenna"}):
        with pytest.raises(ValidationError):
            make_channel(**bad)
    assert make_run(source="file").source == "file"
    with pytest.raises(ValidationError, match="source"):
        make_run(source="csv")


def test_channel_meta_requires_role_and_placement_of_response() -> None:
    assert ChannelMeta(name="shaker", unit="m/s^2", sensor_role="reference").placement is None
    with pytest.raises(ValidationError, match="must state its placement"):
        ChannelMeta(name="imu", unit="m/s^2", sensor_role="response")
    with pytest.raises(ValidationError, match="sensor_role"):
        ChannelMeta.model_validate({"name": "imu", "unit": "m/s^2", "placement": "board"})
    channel = ChannelMeta(name="shaker", unit="m/s^2", sensor_role="reference")
    with pytest.raises(ValidationError, match="duplicate channel names"):
        RunMeta(run_id="r", assembly_id="a", started_at=NOW, channels=[channel, channel])


def test_analysis_contracts_have_no_answer_fields() -> None:
    for model in (Run, Channel, RunMeta, ChannelMeta, Result):
        assert set(model.model_fields).isdisjoint(ANSWER_FIELDS), model.__name__


# --- quality -----------------------------------------------------------------------------


def test_channel_quality_usable_with_issues_is_rejected() -> None:
    issue = QualityIssue(code="gaps", detail="3 gaps longer than 10 samples")
    with pytest.raises(ValidationError, match="usable channel must not have issues"):
        ChannelQuality(channel_name="imu_x", usable=True, issues=[issue])


def test_channel_quality_unusable_without_issues_is_rejected() -> None:
    with pytest.raises(ValidationError, match="at least one issue"):
        ChannelQuality(channel_name="imu_x", usable=False)


def test_run_quality_usable_channel_names() -> None:
    quality = RunQuality(
        run_id="run-001",
        channels=[
            ChannelQuality(channel_name="imu_x", usable=True),
            ChannelQuality(
                channel_name="imu_y",
                usable=False,
                issues=[QualityIssue(code="insufficient_rate", detail="100 Hz < 400 Hz")],
            ),
        ],
    )
    assert quality.usable_channel_names == ["imu_x"]
    with pytest.raises(ValidationError):
        QualityIssue(code="unknown_code", detail="")


# --- result, assembly, labels -----------------------------------------------------------------


def test_result_valid_and_rejects_unknown_verdict() -> None:
    fields: dict[str, object] = {
        "run_id": "run-001",
        "verdict": "insufficient_data",
        "explanation": "Both causes fit the imu_x spectrum.",
        "channels_read": ["imu_x"],
        "data_read_kb": 1.0,
        "created_at": NOW,
    }
    assert Result.model_validate(fields).verdict == "insufficient_data"
    with pytest.raises(ValidationError, match="verdict"):
        Result.model_validate({**fields, "verdict": "board_cracked"})
    with pytest.raises(ValidationError, match="data_read_kb"):
        Result.model_validate({**fields, "data_read_kb": -1.0})


def test_assembly_valid_and_rejects_unknown_purpose() -> None:
    assembly = Assembly(assembly_id="asm-5", description="final", created_at=NOW, purpose="final")
    assert assembly.purpose == "final"
    assert Assembly(assembly_id="asm-1", description="", created_at=NOW).purpose is None
    with pytest.raises(ValidationError, match="purpose"):
        Assembly(assembly_id="asm-1", description="", created_at=NOW, purpose="training")


def test_ground_truth_label_valid() -> None:
    label = GroundTruthLabel(run_id="run-001", true_condition="internal_mount_changed")
    assert label.notes == ""
    with pytest.raises(ValidationError, match="true_condition"):
        GroundTruthLabel(run_id="run-001", true_condition="broken")


# --- ground truth isolation guard ----------------------------------------------------------------


def imports_labels(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == LABELS_MODULE for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module == LABELS_MODULE:
                return True
            if node.module == "aerosafe.contracts" and any(
                alias.name in {"labels", "GroundTruthLabel"} for alias in node.names
            ):
                return True
    return False


def imports_evaluation(tree: ast.AST) -> bool:
    """``aerosafe.evaluation`` knows the answer: importing it would bypass the labels guard."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        if any(f"{module}.".startswith("aerosafe.evaluation.") for module in modules):
            return True
    return False


def analysis_files() -> list[Path]:
    """Every module of the package except the labels themselves and ``evaluation``."""
    return [
        path
        for path in SRC_ROOT.rglob("*.py")
        if path != SRC_ROOT / "contracts" / "labels.py"
        and path.relative_to(SRC_ROOT).parts[0] != "evaluation"
    ]


def test_ground_truth_is_isolated_from_analysis_code() -> None:
    assert "GroundTruthLabel" not in aerosafe.contracts.__all__
    assert not hasattr(aerosafe.contracts, "GroundTruthLabel")
    files = analysis_files()
    assert {SRC_ROOT / "core" / "sim.py", SRC_ROOT / "core" / "io.py"} <= set(files)
    offenders = [
        str(path.relative_to(SRC_ROOT))
        for path in files
        for tree in [ast.parse(path.read_text(encoding="utf-8"))]
        if imports_labels(tree) or imports_evaluation(tree)
    ]
    assert offenders == []


def test_isolation_guard_detects_label_imports() -> None:
    for source in (
        "from aerosafe.contracts.labels import GroundTruthLabel",
        "import aerosafe.contracts.labels",
        "from aerosafe.contracts import GroundTruthLabel",
        "from aerosafe.contracts import labels",
    ):
        assert imports_labels(ast.parse(source)), source
    assert not imports_labels(ast.parse("from aerosafe.contracts import Run"))


def test_isolation_guard_detects_evaluation_imports() -> None:
    for source in (
        "import aerosafe.evaluation",
        "import aerosafe.evaluation.scenarios",
        "from aerosafe import evaluation",
        "from aerosafe.evaluation import scenarios",
        "from aerosafe.evaluation.scenarios import make_labeled_run",
    ):
        assert imports_evaluation(ast.parse(source)), source
    assert not imports_evaluation(ast.parse("from aerosafe.core.sim import StandSimulator"))
