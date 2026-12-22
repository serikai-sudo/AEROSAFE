"""Validation and serialization tests for aerosafe.contracts."""

from datetime import UTC, datetime

import numpy as np
import pytest
from pydantic import ValidationError

from aerosafe.contracts import (
    AScan,
    CalibrationParams,
    Defect,
    DetectionResult,
    FMCMatrix,
    HotZone,
    PartInfo,
    ScanRecord,
    SliceImage,
    ThermalFrame,
    ThermalResult,
)

NOW = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)
SAMPLE_RATE_HZ = 25e6
N_SAMPLES = 64


def make_ascan(tx: int, rx: int, n_samples: int = N_SAMPLES) -> AScan:
    samples = np.linspace(-1.0, 1.0, n_samples, dtype=np.float32)
    return AScan(
        element_tx=tx,
        element_rx=rx,
        samples=samples,
        sample_rate_hz=SAMPLE_RATE_HZ,
        timestamp=NOW,
    )


def make_fmc_ascans(n_elements: int) -> list[AScan]:
    return [make_ascan(tx, rx) for tx in range(n_elements) for rx in range(n_elements)]


def make_defect(defect_id: str = "d1", risk_score: float = 42.0) -> Defect:
    return Defect(
        id=defect_id,
        x_mm=12.5,
        depth_mm=3.2,
        size_mm=1.1,
        peak_amplitude=0.8,
        risk_score=risk_score,
    )


def make_detection() -> DetectionResult:
    return DetectionResult(
        defects=[make_defect("d1"), make_defect("d2", risk_score=90.0)],
        image_ref="slice-0007",
        detected_at=NOW,
    )


def make_slice() -> SliceImage:
    x_grid_mm = np.linspace(-10.0, 10.0, 5)
    z_grid_mm = np.linspace(0.0, 6.0, 4)
    amplitudes = np.arange(20, dtype=np.float32).reshape(4, 5)
    return SliceImage(
        amplitudes=amplitudes, x_grid_mm=x_grid_mm, z_grid_mm=z_grid_mm, position_index=7
    )


# --- valid construction -------------------------------------------------------


def test_ascan_valid() -> None:
    ascan = make_ascan(1, 2)
    assert ascan.samples.dtype == np.float32
    assert ascan.samples.shape == (N_SAMPLES,)
    assert ascan.duration_s == pytest.approx(N_SAMPLES / SAMPLE_RATE_HZ)


def test_ascan_coerces_list_to_float32() -> None:
    ascan = AScan(
        element_tx=0, element_rx=0, samples=[0.0, 1.5, -2.0], sample_rate_hz=1e6, timestamp=NOW
    )
    assert isinstance(ascan.samples, np.ndarray)
    assert ascan.samples.dtype == np.float32


def test_ascan_samples_are_read_only_copy() -> None:
    source = np.zeros(8, dtype=np.float32)
    ascan = AScan(element_tx=0, element_rx=0, samples=source, sample_rate_hz=1e6, timestamp=NOW)
    source[0] = 5.0
    assert ascan.samples[0] == 0.0
    with pytest.raises(ValueError, match="read-only"):
        ascan.samples[0] = 1.0


@pytest.mark.parametrize(
    "bad_samples",
    [np.zeros((2, 2), dtype=np.float32), np.array([], dtype=np.float32), [1.0, float("nan")]],
    ids=["2d", "empty", "nan"],
)
def test_ascan_rejects_bad_samples(bad_samples: object) -> None:
    with pytest.raises(ValidationError):
        AScan(element_tx=0, element_rx=0, samples=bad_samples, sample_rate_hz=1e6, timestamp=NOW)


def test_ascan_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationError):
        AScan(
            element_tx=0,
            element_rx=0,
            samples=[1.0],
            sample_rate_hz=1e6,
            timestamp=datetime(2026, 1, 1),  # noqa: DTZ001  # naive datetime on purpose
        )


def test_fmc_matrix_valid_and_get() -> None:
    fmc = FMCMatrix(n_elements=4, ascans=make_fmc_ascans(4))
    assert fmc.n_samples == N_SAMPLES
    assert fmc.sample_rate_hz == SAMPLE_RATE_HZ
    for tx in range(4):
        for rx in range(4):
            ascan = fmc.get(tx, rx)
            assert (ascan.element_tx, ascan.element_rx) == (tx, rx)


def test_fmc_matrix_get_out_of_range() -> None:
    fmc = FMCMatrix(n_elements=2, ascans=make_fmc_ascans(2))
    with pytest.raises(IndexError):
        fmc.get(2, 0)


def test_slice_image_valid() -> None:
    image = make_slice()
    assert image.amplitudes.shape == (4, 5)
    assert image.amplitudes.dtype == np.float32
    assert image.x_grid_mm.dtype == np.float64


def test_defect_and_detection_valid() -> None:
    detection = make_detection()
    assert [d.id for d in detection.defects] == ["d1", "d2"]
    assert len(Defect(x_mm=0.0, depth_mm=1.0, size_mm=0.5, peak_amplitude=0.1, risk_score=0).id)


def test_scan_record_and_part_info_valid() -> None:
    part = PartInfo(part_id="wing-spar-L1", description="Left wing spar fitting", created_at=NOW)
    record = ScanRecord(
        part_id=part.part_id,
        scanned_at=NOW,
        is_baseline=True,
        ambient_temp_c=18.5,
        detection=make_detection(),
    )
    assert record.notes == ""
    assert record.detection.image_ref == "slice-0007"


def test_thermal_models_valid() -> None:
    frame = ThermalFrame(
        temps_c=np.full((24, 32), 21.0, dtype=np.float32), captured_at=NOW, ambient_temp_c=20.0
    )
    assert frame.temps_c.shape == (24, 32)
    result = ThermalResult(
        hot_zones=[HotZone(row_px=3, col_px=4, height_px=2, width_px=5, max_temp_c=27.3)],
        overlay_path=None,
        channels_agree=True,
    )
    assert result.hot_zones[0].max_temp_c == pytest.approx(27.3)


# --- rejection rules ------------------------------------------------------------


def test_fmc_matrix_rejects_incomplete() -> None:
    ascans = make_fmc_ascans(4)[:-1]
    with pytest.raises(ValidationError, match="needs 16 A-scans, got 15"):
        FMCMatrix(n_elements=4, ascans=ascans)


def test_fmc_matrix_rejects_duplicate_pair() -> None:
    ascans = make_fmc_ascans(2)
    ascans[-1] = make_ascan(0, 0)
    with pytest.raises(ValidationError, match="duplicate"):
        FMCMatrix(n_elements=2, ascans=ascans)


def test_fmc_matrix_rejects_out_of_range_element() -> None:
    ascans = make_fmc_ascans(2)
    ascans[-1] = make_ascan(2, 1)
    with pytest.raises(ValidationError, match="out of range"):
        FMCMatrix(n_elements=2, ascans=ascans)


def test_fmc_matrix_rejects_mismatched_sample_count() -> None:
    ascans = make_fmc_ascans(2)
    ascans[-1] = make_ascan(1, 1, n_samples=N_SAMPLES + 1)
    with pytest.raises(ValidationError, match="same number of samples"):
        FMCMatrix(n_elements=2, ascans=ascans)


@pytest.mark.parametrize("risk_score", [-0.1, 100.1, 1e6])
def test_defect_rejects_risk_score_out_of_range(risk_score: float) -> None:
    with pytest.raises(ValidationError):
        make_defect(risk_score=risk_score)


@pytest.mark.parametrize("risk_score", [0.0, 100.0])
def test_defect_accepts_risk_score_bounds(risk_score: float) -> None:
    assert make_defect(risk_score=risk_score).risk_score == risk_score


def test_detection_rejects_duplicate_defect_ids() -> None:
    with pytest.raises(ValidationError, match="unique"):
        DetectionResult(
            defects=[make_defect("d1"), make_defect("d1")], image_ref="s", detected_at=NOW
        )


def test_slice_image_rejects_shape_mismatch() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        SliceImage(
            amplitudes=np.zeros((4, 5), dtype=np.float32),
            x_grid_mm=np.linspace(0.0, 1.0, 4),
            z_grid_mm=np.linspace(0.0, 1.0, 4),
            position_index=0,
        )


def test_slice_image_rejects_non_increasing_grid() -> None:
    with pytest.raises(ValidationError, match="strictly increasing"):
        SliceImage(
            amplitudes=np.zeros((2, 3), dtype=np.float32),
            x_grid_mm=[0.0, 2.0, 1.0],
            z_grid_mm=[0.0, 1.0],
            position_index=0,
        )


def test_contracts_are_frozen_and_strict() -> None:
    defect = make_defect()
    with pytest.raises(ValidationError):
        defect.risk_score = 10.0
    with pytest.raises(ValidationError):
        Defect.model_validate({**defect.model_dump(), "unexpected": 1})


# --- serialization ------------------------------------------------------------------


def test_scan_record_round_trip() -> None:
    record = ScanRecord(
        part_id="wing-spar-L1",
        scanned_at=NOW,
        is_baseline=False,
        ambient_temp_c=None,
        detection=make_detection(),
        notes="after 50 flight hours",
    )
    dumped = record.model_dump()
    assert ScanRecord.model_validate(dumped) == record
    assert ScanRecord.model_validate_json(record.model_dump_json()) == record


def test_numpy_fields_serialize_to_lists_and_round_trip() -> None:
    image = make_slice()
    dumped = image.model_dump()
    assert isinstance(dumped["amplitudes"], list)
    assert isinstance(dumped["amplitudes"][0], list)
    assert isinstance(dumped["x_grid_mm"], list)

    restored = SliceImage.model_validate(dumped)
    np.testing.assert_array_equal(restored.amplitudes, image.amplitudes)
    np.testing.assert_array_equal(restored.x_grid_mm, image.x_grid_mm)
    np.testing.assert_array_equal(restored.z_grid_mm, image.z_grid_mm)
    assert restored.amplitudes.dtype == np.float32

    fmc = FMCMatrix(n_elements=2, ascans=make_fmc_ascans(2))
    restored_fmc = FMCMatrix.model_validate_json(fmc.model_dump_json())
    np.testing.assert_array_equal(restored_fmc.get(1, 0).samples, fmc.get(1, 0).samples)

    frame = ThermalFrame(temps_c=[[20.0, 21.5], [22.0, 35.25]], captured_at=NOW)
    restored_frame = ThermalFrame.model_validate(frame.model_dump())
    np.testing.assert_array_equal(restored_frame.temps_c, frame.temps_c)


def test_json_schema_generation() -> None:
    for model in (AScan, FMCMatrix, SliceImage, ScanRecord, ThermalFrame, ThermalResult):
        assert model.model_json_schema()["title"] == model.__name__


# --- CalibrationParams ---------------------------------------------------------------------


def make_calibration(**overrides: object) -> CalibrationParams:
    fields: dict[str, object] = {
        "sound_speed_m_s": 6320.0,
        "electronics_delay_s": 1.2e-7,
        "detection_threshold": 0.15,
        "repeatability_cv": 0.02,
        "calibrated_at": NOW,
        "source": "aluminium step block 10/20/30 mm, 21 C, gel couplant",
    }
    fields.update(overrides)
    return CalibrationParams.model_validate(fields)


def test_calibration_params_valid() -> None:
    calibration = make_calibration()
    assert calibration.sound_speed_m_s == 6320.0
    assert make_calibration(repeatability_cv=None, electronics_delay_s=0.0).repeatability_cv is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"sound_speed_m_s": 0.0},
        {"sound_speed_m_s": -1.0},
        {"electronics_delay_s": -1e-9},
        {"detection_threshold": 0.0},
        {"repeatability_cv": -0.01},
        {"source": ""},
        {"calibrated_at": datetime(2026, 1, 1)},  # noqa: DTZ001  # naive datetime on purpose
    ],
    ids=["speed_zero", "speed_negative", "delay", "threshold", "cv", "source", "naive_time"],
)
def test_calibration_params_rejects_invalid(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_calibration(**overrides)


def test_calibration_params_round_trip() -> None:
    for calibration in (make_calibration(), make_calibration(repeatability_cv=None)):
        assert CalibrationParams.model_validate(calibration.model_dump()) == calibration
        assert CalibrationParams.model_validate_json(calibration.model_dump_json()) == calibration
