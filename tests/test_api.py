"""U7-U8: FastAPI routes over the part history, comparison and growth track (TestClient)."""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from httpx import Response

from aerosafe.config import Settings
from aerosafe.contracts.defect import Defect, DetectionResult
from aerosafe.contracts.growth import ComparisonReport
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.scan import PartInfo
from aerosafe.hal import SimThermalCamera
from aerosafe.platform.db import repository
from aerosafe.platform.thermal import analyse_frame
from aerosafe.server.app import create_app
from aerosafe.ultrasound.calibration import build_calibration
from conftest import Scatterer, SyntheticPipeline, open_history_db

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
LONG_DASH = "\u2014"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(data_dir=tmp_path / "data", db_path=tmp_path / "db" / "aerosafe.db")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def slice_image() -> SliceImage:
    rng = np.random.default_rng(0)
    return SliceImage(
        amplitudes=rng.random((6, 5)).astype(np.float32),
        x_grid_mm=np.linspace(-2.0, 2.0, 5),
        z_grid_mm=np.linspace(5.0, 10.0, 6),
        position_index=3,
    )


def scan_body(part_id: str) -> dict[str, object]:
    detection = DetectionResult(
        defects=[Defect(x_mm=0.5, depth_mm=7.0, size_mm=1.5, peak_amplitude=0.9, risk_score=40.0)],
        image_ref="slice-3",
        detected_at=T0,
    )
    calibration = build_calibration(
        sound_speed_m_s=6320.0,
        electronics_delay_s=0.0,
        source="synthetic reference",
        settings=Settings(),
        detection_threshold=0.5,
    )
    return {
        "part_id": part_id,
        "scanned_at": T0.isoformat(),
        "position_index": 3,
        "source": "sim",
        "ambient_temp_c": 20.0,
        "notes": "synthetic",
        "detection": detection.model_dump(mode="json"),
        "slice": slice_image().model_dump(mode="json"),
        "calibration": calibration.model_dump(mode="json"),
    }


def create_part(client: TestClient, part_id: str) -> Response:
    return client.post(
        "/parts", json={"part_id": part_id, "description": "fitting", "created_at": T0.isoformat()}
    )


def post_scan(client: TestClient, part_id: str) -> str:
    response = client.post("/scans", json=scan_body(part_id))
    assert response.status_code == 201, response.text
    scan_id: str = response.json()["scan_id"]
    return scan_id


def assert_error(response: Response, status_code: int, code: str) -> None:
    assert response.status_code == status_code, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message"}
    assert body["error"]["code"] == code
    assert body["error"]["message"]
    assert LONG_DASH not in response.text


def test_parts_create_list_get_and_conflict(client: TestClient) -> None:
    assert create_part(client, "P-1").status_code == 201
    assert_error(create_part(client, "P-1"), 409, "part_exists")
    assert [part["part_id"] for part in client.get("/parts").json()] == ["P-1"]
    assert client.get("/parts/P-1").json()["description"] == "fitting"
    assert_error(client.get("/parts/nope"), 404, "part_not_found")


def test_scan_on_unknown_part_is_404(client: TestClient) -> None:
    assert_error(client.post("/scans", json=scan_body("nope")), 404, "not_found")
    assert_error(client.get("/parts/nope/scans"), 404, "not_found")
    assert_error(client.get("/scans/nope"), 404, "not_found")
    assert_error(client.get("/scans/nope/slice"), 404, "not_found")


def test_full_cycle_returns_same_arrays(client: TestClient) -> None:
    create_part(client, "P-1")
    scan_id = post_scan(client, "P-1")

    returned = SliceImage.model_validate(client.get(f"/scans/{scan_id}/slice").json())
    original = slice_image()
    np.testing.assert_array_equal(returned.amplitudes, original.amplitudes)
    np.testing.assert_array_equal(returned.x_grid_mm, original.x_grid_mm)
    np.testing.assert_array_equal(returned.z_grid_mm, original.z_grid_mm)
    assert returned.position_index == original.position_index

    meta = client.get(f"/scans/{scan_id}").json()
    assert meta["scan_id"] == scan_id
    assert meta["is_baseline"] is False
    assert meta["has_fmc"] is False
    assert len(meta["detection"]["defects"]) == 1
    listed = client.get("/parts/P-1/scans").json()
    assert [scan["scan_id"] for scan in listed] == [scan_id]
    assert "amplitudes" not in client.get("/parts/P-1/scans").text


def test_baseline_choice_and_foreign_scan(client: TestClient) -> None:
    create_part(client, "P-1")
    create_part(client, "P-2")
    first = post_scan(client, "P-1")
    second = post_scan(client, "P-1")
    foreign = post_scan(client, "P-2")

    response = client.put(f"/parts/P-1/baseline/{first}")
    assert response.status_code == 200
    assert response.json()["is_baseline"] is True
    client.put(f"/parts/P-1/baseline/{second}")
    flags = {scan["scan_id"]: scan["is_baseline"] for scan in client.get("/parts/P-1/scans").json()}
    assert flags == {first: False, second: True}

    assert_error(client.put(f"/parts/P-1/baseline/{foreign}"), 400, "scan_not_in_part")
    assert_error(client.put("/parts/P-1/baseline/nope"), 404, "not_found")
    assert_error(client.put(f"/parts/nope/baseline/{first}"), 404, "not_found")


def test_validation_errors_use_the_common_format(client: TestClient) -> None:
    create_part(client, "P-1")
    body = scan_body("P-1")
    body["source"] = "guess"
    assert_error(client.post("/scans", json=body), 422, "validation_error")
    body = scan_body("P-1")
    body["fmc"] = {"n_elements": 1, "ascans": []}
    assert_error(client.post("/scans", json=body), 422, "validation_error")
    assert_error(client.post("/parts", json={"part_id": ""}), 422, "validation_error")


# --- U8: comparison and growth track -------------------------------------------------------


def post_pipeline_scan(
    client: TestClient,
    pipeline: SyntheticPipeline,
    part_id: str,
    scene: tuple[Scatterer, ...],
    *,
    seed: int,
    hours: int,
) -> str:
    image, detection, calibration = pipeline.scan(scene, seed)
    body = {
        "part_id": part_id,
        "scanned_at": (T0 + timedelta(hours=hours)).isoformat(),
        "position_index": image.position_index,
        "source": "sim",
        "notes": "synthetic",
        "detection": detection.model_dump(mode="json"),
        "slice": image.model_dump(mode="json"),
        "calibration": calibration.model_dump(mode="json"),
    }
    response = client.post("/scans", json=body)
    assert response.status_code == 201, response.text
    scan_id: str = response.json()["scan_id"]
    return scan_id


def test_comparison_without_baseline_is_409(client: TestClient) -> None:
    create_part(client, "P-1")
    create_part(client, "P-2")
    scan_id = post_scan(client, "P-1")
    foreign = post_scan(client, "P-2")
    assert_error(client.get(f"/parts/P-1/comparison/{scan_id}"), 409, "baseline_missing")
    assert_error(client.get("/parts/P-1/comparison/nope"), 404, "not_found")
    assert_error(client.get(f"/parts/nope/comparison/{scan_id}"), 404, "not_found")
    client.put(f"/parts/P-1/baseline/{scan_id}")
    assert_error(client.get(f"/parts/P-1/comparison/{foreign}"), 400, "scan_not_in_part")
    assert_error(client.get("/parts/nope/track?x_mm=0&depth_mm=7"), 404, "not_found")
    assert_error(client.get("/parts/P-1/track?x_mm=0"), 422, "validation_error")


def test_comparison_and_track_full_cycle(client: TestClient, pipeline: SyntheticPipeline) -> None:
    create_part(client, "P-1")
    baseline = post_pipeline_scan(client, pipeline, "P-1", pipeline.crack(2), seed=1, hours=0)
    shifted = post_pipeline_scan(
        client, pipeline, "P-1", pipeline.crack(2, shift_x_mm=1.4), seed=2, hours=1
    )
    grown = post_pipeline_scan(client, pipeline, "P-1", pipeline.crack(4), seed=14, hours=2)
    assert client.put(f"/parts/P-1/baseline/{baseline}").status_code == 200

    response = client.get(f"/parts/P-1/comparison/{shifted}")
    assert response.status_code == 200, response.text
    report = ComparisonReport.model_validate(response.json())
    assert report.baseline_scan_id == baseline
    assert report.current_scan_id == shifted
    assert report.registration_applied
    assert report.shift_x_mm == pytest.approx(1.4, abs=0.3)
    assert [match.status for match in report.matches] == ["stable"]
    assert report.verdict == "ok"

    grown_report = client.get(f"/parts/P-1/comparison/{grown}").json()
    assert [match["status"] for match in grown_report["matches"]] == ["growing"]
    assert grown_report["verdict"] == "watch"

    track = client.get("/parts/P-1/track", params={"x_mm": 0.0, "depth_mm": 14.0})
    assert track.status_code == 200, track.text
    body = track.json()
    assert set(body) == {"points", "forecast"}
    assert [point["scan_id"] for point in body["points"]] == [baseline, shifted, grown]
    assert body["forecast"]["n_points"] == 3
    assert body["forecast"]["reason"]
    assert LONG_DASH not in track.text


# --- U9 thermal channel ---------------------------------------------------------------------


def test_scan_without_thermal_frame_has_no_thermal_data(client: TestClient) -> None:
    """Detection without a frame: no fusion is made, the scan is stored, /thermal is 404."""
    create_part(client, "P-1")
    scan_id = post_scan(client, "P-1")
    meta = client.get(f"/scans/{scan_id}").json()
    assert meta["has_thermal"] is False
    assert meta["channels_agree"] is None
    assert meta["thermal_confirms"] is None
    assert_error(client.get(f"/scans/{scan_id}/thermal"), 404, "thermal_missing")
    assert_error(client.get("/scans/nope/thermal"), 404, "not_found")


def test_thermal_route_returns_deltas_zones_and_agreement(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", db_path=tmp_path / "db" / "aerosafe.db")
    body = scan_body("P-1")
    found = DetectionResult.model_validate(body["detection"])
    frame = SimThermalCamera(
        settings.thermal, hot_spots=[(0.5, 3.0)], ambient_temp_c=18.0, seed=4
    ).capture_frame()
    fusion = analyse_frame(frame, found, settings)
    with open_history_db(settings) as session:
        repository.create_part(session, PartInfo(part_id="P-1", description="", created_at=T0))
        scan_id = repository.save_scan(
            session,
            settings,
            part_id="P-1",
            scanned_at=T0,
            image=slice_image(),
            detection=found,
            calibration=build_calibration(
                sound_speed_m_s=6320.0,
                electronics_delay_s=0.0,
                source="synthetic reference",
                settings=settings,
                detection_threshold=0.5,
            ),
            source="sim",
            position_index=3,
            thermal_frame=frame,
            thermal=fusion,
        )

    with TestClient(create_app(settings)) as client:
        meta = client.get(f"/scans/{scan_id}").json()
        assert meta["has_thermal"] is True
        assert meta["channels_agree"] is True
        assert meta["thermal_confirms"] == {found.defects[0].id: True}
        listed = client.get("/parts/P-1/scans").json()
        assert listed[0]["channels_agree"] is True

        response = client.get(f"/scans/{scan_id}/thermal")
        assert response.status_code == 200, response.text
        view = response.json()
        assert view["scan_id"] == scan_id
        assert view["ambient_temp_c"] == 18.0
        deltas_c = np.array(view["deltas_c"])
        assert deltas_c.shape == (24, 32)
        # deltas over the air, not absolute temperatures
        np.testing.assert_allclose(deltas_c, frame.temps_c - 18.0, atol=1e-3)
        assert (view["scale_mm_per_px"], view["offset_x_mm"]) == (2.5, -40.0)
        assert view["agree_radius_mm"] == 8.0
        (zone,) = view["zones"]
        assert abs(zone["x_mm"] - 0.5) <= 2.0
        assert "depth_mm" not in zone
        assert view["checks"] == [
            {
                "defect_id": found.defects[0].id,
                "confirmed": True,
                "nearest_zone_mm": pytest.approx(abs(zone["x_mm"] - 0.5)),
            }
        ]
        assert view["channels_agree"] is True
        assert LONG_DASH not in response.text
