"""U11 PDF report: pages, Cyrillic text, synthetic labels, route and errors."""

import io
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.scan import PartInfo
from aerosafe.platform import reporting
from aerosafe.platform.db import repository
from aerosafe.server.app import create_app
from aerosafe.server.routes_parts import report_filename
from conftest import SyntheticPipeline

T0 = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
GENERATED_AT = datetime(2026, 12, 23, 10, 0, tzinfo=UTC)
LONG_DASH = "\u2014"
GROWING, SINGLE, EMPTY, CYRILLIC = "WS-1", "SP-2", "EMPTY-3", "ЛОНЖ-4"


def save_sim_scan(
    session: Session,
    settings: Settings,
    pipeline: SyntheticPipeline,
    part_id: str,
    *,
    crack_points: int,
    day: int,
) -> str:
    image, detection, calibration = pipeline.scan(pipeline.crack(crack_points), seed=day)
    return repository.save_scan(
        session,
        settings,
        part_id=part_id,
        scanned_at=T0 + timedelta(days=day),
        image=image,
        detection=detection,
        calibration=calibration,
        source="sim",
        position_index=image.position_index,
        notes="synthetic",
    )


@pytest.fixture
def parts(
    history: tuple[Settings, Session], pipeline: SyntheticPipeline
) -> Iterator[tuple[Settings, Session]]:
    """WS-1: 4 scans of a growing crack, baseline = first; SP-2: one scan, no baseline;
    EMPTY-3: no scans; ЛОНЖ-4: one scan, Cyrillic ID."""
    settings, session = history
    for part_id in (GROWING, SINGLE, EMPTY, CYRILLIC):
        repository.create_part(
            session, PartInfo(part_id=part_id, description="синтетика", created_at=T0)
        )
    scan_ids = [
        save_sim_scan(session, settings, pipeline, GROWING, crack_points=n, day=n)
        for n in (1, 2, 3, 4)
    ]
    repository.set_baseline(session, GROWING, scan_ids[0])
    save_sim_scan(session, settings, pipeline, SINGLE, crack_points=3, day=5)
    save_sim_scan(session, settings, pipeline, CYRILLIC, crack_points=2, day=6)
    yield settings, session


def pdf_text(pdf: bytes) -> tuple[int, str]:
    reader = PdfReader(io.BytesIO(pdf))
    return len(reader.pages), "\n".join(page.extract_text() for page in reader.pages)


def test_report_with_baseline_has_comparison_pages(parts: tuple[Settings, Session]) -> None:
    settings, session = parts
    pdf = reporting.build_part_report(session, settings, GROWING, generated_at=GENERATED_AT)
    assert pdf.startswith(b"%PDF")
    n_pages, text = pdf_text(pdf)
    assert n_pages >= 3
    for expected in (
        GROWING,
        "Калибровка",
        "Имитация",
        "Ширина пятна",  # Cyrillic survives the embedded font
        "Сравнение с эталоном",
        "Растёт",
        "критический размер 10 мм",
        f"Страница 1 из {n_pages}, отчёт от 23.12.2026.",
    ):
        assert expected in text, expected
    assert "Оператор не выбрал эталон" not in text
    assert LONG_DASH not in text


def test_report_without_baseline_has_two_pages(parts: tuple[Settings, Session]) -> None:
    settings, session = parts
    pdf = reporting.build_part_report(session, settings, SINGLE, generated_at=GENERATED_AT)
    n_pages, text = pdf_text(pdf)
    assert n_pages == 2
    for expected in (SINGLE, "Калибровка", "Имитация", "Ширина пятна"):
        assert expected in text, expected
    assert "Оператор не выбрал эталон, сравнение недоступно." in text
    assert "Вердикт: эталон не выбран." in text
    assert LONG_DASH not in text


def test_report_is_reproducible_for_a_fixed_date(parts: tuple[Settings, Session]) -> None:
    settings, session = parts
    first = reporting.build_part_report(session, settings, SINGLE, generated_at=GENERATED_AT)
    second = reporting.build_part_report(session, settings, SINGLE, generated_at=GENERATED_AT)
    assert first == second


def test_report_errors(parts: tuple[Settings, Session]) -> None:
    settings, session = parts
    with pytest.raises(reporting.NoScansError):
        reporting.build_part_report(session, settings, EMPTY)
    with pytest.raises(repository.NotFoundError):
        reporting.build_part_report(session, settings, "nope")


def test_slice_png_uses_the_web_normalisation() -> None:
    amplitudes = np.array([[0.0, -1.0, 2.0], [4.0, 1.0, 0.04]], dtype=np.float32)
    image = SliceImage(
        amplitudes=amplitudes,
        x_grid_mm=np.array([0.0, 0.2, 0.4]),
        z_grid_mm=np.array([0.0, 0.2]),
        position_index=0,
    )
    png = Image.open(io.BytesIO(reporting.slice_png(image)))
    assert png.mode == "L"
    assert png.size == (3, 2)  # (nx, nz): depth grows downwards
    levels = np.asarray(png)
    # round(255 * max(a, 0) / peak), floored at the page ink level 20
    np.testing.assert_array_equal(levels, [[20, 20, 128], [255, 64, 20]])


def test_report_filename_is_ascii_safe() -> None:
    day = datetime(2026, 12, 23, 23, 30, tzinfo=UTC)
    assert report_filename("WS-0147", day) == "AEROSAFE_WS-0147_2026-12-23.pdf"
    assert report_filename("ЛОНЖ 4/5", day) == "AEROSAFE______4_5_2026-12-23.pdf"
    assert report_filename("ЛОНЖ 4/5", day).isascii()


def test_report_route(parts: tuple[Settings, Session]) -> None:
    settings, _ = parts
    with TestClient(create_app(settings)) as client:
        response = client.get(f"/parts/{GROWING}/report.pdf")
        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "application/pdf"
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        disposition = response.headers["content-disposition"]
        assert disposition == f'inline; filename="AEROSAFE_{GROWING}_{today}.pdf"'
        assert response.content.startswith(b"%PDF")

        cyrillic = client.get(f"/parts/{CYRILLIC}/report.pdf")
        assert cyrillic.status_code == 200, cyrillic.text
        assert cyrillic.headers["content-disposition"].isascii()
        assert f"AEROSAFE_____-4_{today}.pdf" in cyrillic.headers["content-disposition"]

        for path, status_code, code in (
            (f"/parts/{EMPTY}/report.pdf", 409, "no_scans"),
            ("/parts/nope/report.pdf", 404, "part_not_found"),
        ):
            error = client.get(path)
            assert error.status_code == status_code, error.text
            assert error.json()["error"]["code"] == code
            assert error.json()["error"]["message"]
            assert LONG_DASH not in error.text
