"""U7: FastAPI routes over the part history (TestClient)."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from httpx import Response

from aerosafe.config import Settings
from aerosafe.contracts.defect import Defect, DetectionResult
from aerosafe.contracts.image import SliceImage
from aerosafe.server.app import create_app
from aerosafe.ultrasound.calibration import build_calibration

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
