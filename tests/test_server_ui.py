"""U11 backend: simulated scans, simulated calibration, settings and overview routes."""

import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy.orm import sessionmaker

from aerosafe.config import Settings
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.scan import PartInfo
from aerosafe.platform.db import repository
from aerosafe.server import simulation
from aerosafe.server.app import create_app
from aerosafe.ultrasound.detection import detect_from_fmc
from conftest import open_history_db

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
LONG_DASH = "\u2014"


def store_settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", db_path=tmp_path / "db" / "aerosafe.db")


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(store_settings(tmp_path))) as test_client:
        yield test_client


def assert_error(response: Response, status_code: int, code: str) -> None:
    assert response.status_code == status_code, response.text
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["message"]
    assert LONG_DASH not in response.text


def create_part(client: TestClient, part_id: str) -> None:
    response = client.post(
        "/parts", json={"part_id": part_id, "description": "spar", "created_at": T0.isoformat()}
    )
    assert response.status_code == 201, response.text


def calibrate(client: TestClient) -> None:
    for step in ("two-plates", "threshold", "repeatability"):
        response = client.post(f"/calibration/{step}")
        assert response.status_code == 200, response.text


def wait_job(client: TestClient, job_id: str, timeout_s: float = 60.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state: dict[str, object] = client.get(f"/scan-jobs/{job_id}").json()
        if state["status"] != "running":
            return state
        time.sleep(0.05)
    raise AssertionError(f"scan job {job_id} did not finish in {timeout_s} s")


def scan(client: TestClient, part_id: str, **body: int) -> str:
    response = client.post(f"/parts/{part_id}/scan-sim", json=body or None)
    assert response.status_code == 202, response.text
    state = wait_job(client, response.json()["job_id"])
    assert state["status"] == "done", state
    assert state["stages_done"] == state["stages_total"] == 4
    scan_id = state["scan_id"]
    assert isinstance(scan_id, str)
    return scan_id


def test_calibration_steps_on_simulated_plates(client: TestClient) -> None:
    assert_error(client.get("/calibration"), 404, "calibration_missing")
    assert_error(client.post("/calibration/threshold"), 409, "calibration_missing")
    assert_error(client.get("/calibration/depth-check"), 404, "calibration_missing")

    first = CalibrationParams.model_validate(client.post("/calibration/two-plates").json())
    assert first.sound_speed_m_s == pytest.approx(6320.0, rel=1e-3)
    assert first.electronics_delay_s < 0.05e-6
    assert "имитация" in first.source

    threshold = CalibrationParams.model_validate(client.post("/calibration/threshold").json())
    assert threshold.detection_threshold != first.detection_threshold
    cv = CalibrationParams.model_validate(client.post("/calibration/repeatability").json())
    assert cv.repeatability_cv is not None
    assert cv.detection_threshold == threshold.detection_threshold

    again = CalibrationParams.model_validate(client.post("/calibration/two-plates").json())
    assert again.detection_threshold == threshold.detection_threshold  # step 1 keeps step 2
    assert again.repeatability_cv == cv.repeatability_cv
    assert client.get("/calibration").json()["sound_speed_m_s"] == again.sound_speed_m_s

    check = client.get("/calibration/depth-check").json()
    assert check["reference_mm"] == 35.0
    assert abs(check["measured_mm"] - 35.0) < 0.1
    assert check["passed"] is True


def test_scan_sim_runs_pipeline_and_stores_synthetic_scan(client: TestClient) -> None:
    create_part(client, "P-1")
    assert_error(client.post("/parts/P-1/scan-sim"), 409, "calibration_missing")
    assert_error(client.post("/parts/nope/scan-sim"), 404, "not_found")
    calibrate(client)

    response = client.post("/parts/P-1/scan-sim", json={"crack_points": 3, "seed": 7})
    assert response.status_code == 202
    job = response.json()
    assert job["crack_points"] == 3
    state = wait_job(client, job["job_id"])
    assert state["status"] == "done", state
    assert state["has_live_slice"] is True
    scan_id = state["scan_id"]

    stored = client.get(f"/scans/{scan_id}").json()
    assert stored["source"] == "sim"
    assert "синтетика" in stored["notes"]
    assert len(stored["detection"]["defects"]) == 1

    # stages 2 and 3 of the job are exactly detect_from_fmc on the same scene
    settings = Settings()
    params = CalibrationParams.model_validate(stored["calibration"])
    x_grid_mm, z_grid_mm = simulation.demo_grid(settings)
    fmc = simulation._fmc_source(settings, simulation.crack_scene(3), seed=7).acquire_fmc()
    image, detection = detect_from_fmc(
        fmc,
        simulation.demo_geometry(settings),
        params,
        settings,
        backwall_depth_mm=simulation.BACKWALL_MM,
        x_grid_mm=x_grid_mm,
        z_grid_mm=z_grid_mm,
        image_ref="check",
    )
    stored_slice = SliceImage.model_validate(client.get(f"/scans/{scan_id}/slice").json())
    np.testing.assert_array_equal(stored_slice.amplitudes, image.amplitudes)
    live = SliceImage.model_validate(client.get(f"/scan-jobs/{job['job_id']}/slice").json())
    np.testing.assert_array_equal(live.amplitudes, image.amplitudes)
    (expected,) = detection.defects
    (got,) = stored["detection"]["defects"]
    assert (got["x_mm"], got["size_mm"]) == pytest.approx((expected.x_mm, expected.size_mm))

    # U9: the simulated thermal frame has its hot spot over the first crack scatterer
    assert stored["has_thermal"] is True
    assert stored["channels_agree"] is True
    assert stored["thermal_confirms"] == {got["id"]: True}
    view = client.get(f"/scans/{scan_id}/thermal").json()
    (zone,) = view["zones"]
    first_scatterer_mm = simulation.crack_scene(3)[0].x_mm
    assert abs(zone["x_mm"] - first_scatterer_mm) <= 2.0
    assert view["ambient_temp_c"] == simulation.SIM_AMBIENT_C

    assert_error(client.get("/scan-jobs/nope"), 404, "not_found")
    cancel = client.post(f"/scan-jobs/{job['job_id']}/cancel")
    assert cancel.json()["status"] == "done"  # a finished job stays finished


def test_cancelled_job_stores_nothing(tmp_path: Path) -> None:
    settings = store_settings(tmp_path)
    simulation.calibrate_speed_and_delay(settings)
    with open_history_db(settings) as session:
        repository.create_part(session, PartInfo(part_id="P-1", description="spar", created_at=T0))
        job = simulation.new_scan_job(session, settings, "P-1", simulation.ScanSimRequest())
        job.cancel_requested.set()
        simulation.run_scan_job(job, settings, sessionmaker(bind=session.get_bind()))
        assert job.state().status == "cancelled"
        assert job.state().scan_id is None
        assert repository.list_scans(session, "P-1") == []


def test_overviews_show_verdicts_growth_and_forecast(client: TestClient) -> None:
    create_part(client, "WS-1")
    create_part(client, "SP-2")
    calibrate(client)
    scan_ids = [scan(client, "WS-1") for _ in range(4)]  # demo crack grows 1, 2, 3, 4 points
    scan(client, "SP-2")

    rows = {row["part"]["part_id"]: row for row in client.get("/parts-overview").json()}
    assert rows["WS-1"]["verdict"] is None
    assert rows["WS-1"]["comparison_issue"] == "baseline_missing"
    assert rows["WS-1"]["scan_count"] == 4

    client.put(f"/parts/WS-1/baseline/{scan_ids[0]}")
    rows = {row["part"]["part_id"]: row for row in client.get("/parts-overview").json()}
    assert rows["WS-1"]["verdict"] == "watch"
    assert rows["WS-1"]["last_defect_count"] == 1
    assert rows["WS-1"]["baseline_scanned_at"] is not None
    assert rows["SP-2"]["comparison_issue"] == "baseline_missing"

    overview = client.get("/parts/WS-1/overview").json()
    assert overview["baseline_scan_id"] == scan_ids[0]
    assert [row["scan"]["scan_id"] for row in overview["scans"]] == scan_ids[::-1]
    assert [row["verdict"] for row in overview["scans"]] == ["watch", "watch", "watch", "ok"]
    assert overview["latest_comparison"]["verdict"] == "watch"
    assert overview["growth_since_baseline_mm"] > 0.5
    focus = overview["focus"]
    assert len(focus["points"]) == 4
    assert focus["forecast"]["scans_to_critical"] is not None
    assert focus["forecast"]["reason"]

    no_baseline = client.get("/parts/SP-2/overview").json()
    assert no_baseline["comparison_issue"] == "baseline_missing"
    assert no_baseline["latest_comparison"] is None
    assert "эталон" in no_baseline["comparison_message"]
    assert no_baseline["focus"]["forecast"]["reason"] == "накапливаем историю: 1 из 3 сканов"
    assert_error(client.get("/parts/nope/overview"), 404, "not_found")


def test_growth_settings_come_from_backend(client: TestClient) -> None:
    body = client.get("/settings/ultrasound").json()
    us = Settings().ultrasound
    assert body == {
        "critical_size_mm": us.critical_size_mm,
        "growth_min_delta_mm": us.growth_min_delta_mm,
        "growth_significance_factor": us.growth_significance_factor,
        "forecast_min_points": us.forecast_min_points,
        "max_match_distance_mm": us.max_match_distance_mm,
    }
