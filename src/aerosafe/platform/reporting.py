"""U11: PDF report of one part (reportlab primitives, no plotting libraries).

Pages: header with the calibration of the latest scan and the scan history; the latest scan
(slice, defects, verdict); comparison with the operator's baseline and the growth track.
Fonts are the bundled DejaVu Sans files in ``assets/fonts``: no system paths, no network.
The slice is rendered with the same normalisation as the web view (``SliceView.tsx``).
"""

import io
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, String
from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Flowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import Session

from aerosafe.config import Settings
from aerosafe.contracts.defect import Defect
from aerosafe.contracts.growth import (
    ComparisonReport,
    ComparisonVerdict,
    GrowthForecast,
    MatchedDefect,
    MatchStatus,
    TrackPoint,
)
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.recording import RecordingSource
from aerosafe.contracts.scan import StoredScan
from aerosafe.platform import growth
from aerosafe.platform.db import repository

logger = logging.getLogger(__name__)

FONT_DIR = Path(__file__).parent / "assets" / "fonts"
FONT = "DejaVuSans"
FONT_BOLD = "DejaVuSans-Bold"

# Monochrome tokens of the web UI.
INK = HexColor("#141414")
SECONDARY = HexColor("#525252")
CAPTION = HexColor("#737373")
MUTED = HexColor("#A3A3A3")
LINE = HexColor("#D4D4D4")
LINE_SOFT = HexColor("#E5E5E5")

# Same constants as web/src/components/SliceView.tsx.
SLICE_FLOOR_LEVEL = 20
BOX_MARGIN_MM = 1.0
BOX_HEIGHT_MM = 3.0

PAGE_MARGIN_PT = 18 * mm
FRAME_PADDING_PT = 6.0  # reportlab Frame default padding on each side
FOOTER_NOTE = "Ширина пятна это размер отметки на изображении, не длина трещины."
NO_BASELINE_LINE = "Оператор не выбрал эталон, сравнение недоступно."
GRID_MISMATCH_LINE = "Сетки эталона и текущего скана разные, сравнение недоступно."

VERDICT_LABEL: dict[ComparisonVerdict, str] = {
    "ok": "Годен",
    "watch": "Под наблюдением",
    "stop": "Стоп",
}
DECISION: dict[ComparisonVerdict, str] = {
    "ok": "Допустить к эксплуатации.",
    "watch": "Допустить с повторной проверкой.",
    "stop": "Отстранить до решения инженера.",
}
STATUS_LABEL: dict[MatchStatus, str] = {
    "growing": "Растёт",
    "stable": "Стабилен",
    "new": "Новый",
    "gone": "Пропал",
}
SOURCE_LABEL: dict[RecordingSource, str] = {
    "hardware": "прибор",
    "file": "файл",
    "sim": "симулятор",
}
SIM_LABEL = "Имитация"
CHECKS = ("проверка", "проверки", "проверок")
POINTS = ("точке", "точкам", "точкам")


class NoScansError(ValueError):
    """The part has no scans: there is nothing to report."""


# --- fonts and text ---------------------------------------------------------------------------


def register_fonts() -> None:
    """Register the bundled DejaVu Sans faces once per process."""
    registered = set(pdfmetrics.getRegisteredFontNames())
    for name, filename in ((FONT, "DejaVuSans.ttf"), (FONT_BOLD, "DejaVuSans-Bold.ttf")):
        if name not in registered:
            pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))


def _style(name: str, size: float, *, bold: bool = False, color: Color = INK) -> ParagraphStyle:
    return ParagraphStyle(
        name,
        fontName=FONT_BOLD if bold else FONT,
        fontSize=size,
        leading=size * 1.35,
        textColor=color,
    )


BRAND = _style("brand", 11, bold=True)
TITLE = _style("title", 20, bold=True)
SECTION = _style("section", 13, bold=True)
BODY = _style("body", 9.5)
BODY_BOLD = _style("body-bold", 9.5, bold=True)
NOTE = _style("note", 8.5, color=SECONDARY)
CELL = _style("cell", 8.5)
HEADER_CELL = _style("header-cell", 7.5, bold=True, color=CAPTION)
CARD_LABEL = _style("card-label", 7.5, color=MUTED)
CARD_TITLE = _style("card-title", 15, bold=True, color=white)
CARD_NOTE = _style("card-note", 8.5, color=MUTED)


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(text), style)


def plural(n: int, forms: tuple[str, str, str]) -> str:
    """Russian plural: ``plural(5, CHECKS) == 'проверок'``."""
    mod10, mod100 = n % 10, n % 100
    if mod10 == 1 and mod100 != 11:
        return forms[0]
    if 2 <= mod10 <= 4 and not 10 <= mod100 < 20:
        return forms[1]
    return forms[2]


def sentence(text: str) -> str:
    """Backend reasons are one lowercase line: show them as a sentence."""
    if not text:
        return text
    capital = text[0].upper() + text[1:]
    return capital if capital.endswith(".") else f"{capital}."


def _date(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%d.%m.%Y")


def _date_time(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%d.%m.%Y %H:%M")


def _mm(value_mm: float) -> str:
    return f"{value_mm:.1f} мм"


def _source(source: RecordingSource) -> str:
    label = SOURCE_LABEL[source]
    return f"{label}, {SIM_LABEL}" if source == "sim" else label


def _table(
    header: Sequence[str], rows: Sequence[Sequence[str]], widths_pt: Sequence[float]
) -> Table:
    data = [[_p(text.upper(), HEADER_CELL) for text in header]]
    data += [[_p(text, CELL) for text in row] for row in rows]
    table = Table(data, colWidths=list(widths_pt), repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.6, LINE_SOFT),
                ("LINEBELOW", (0, 0), (-1, -2), 0.6, LINE_SOFT),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _key_values(pairs: Sequence[tuple[str, str]], width_pt: float) -> Table:
    data = [[_p(name, NOTE), _p(value, BODY_BOLD)] for name, value in pairs]
    table = Table(data, colWidths=[width_pt * 0.45, width_pt * 0.55], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.6, LINE_SOFT),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


# --- slice ------------------------------------------------------------------------------------


def slice_levels(image: SliceImage) -> NDArray[np.uint8]:
    """Grey levels of the slice: max amplitude is white, the floor is the page ink #141414."""
    amplitudes = np.maximum(image.amplitudes.astype(np.float64), 0.0)
    peak = float(amplitudes.max())
    if peak <= 0.0:
        return np.full(amplitudes.shape, SLICE_FLOOR_LEVEL, dtype=np.uint8)
    levels = np.round(255.0 * amplitudes / peak)
    return np.maximum(levels, SLICE_FLOOR_LEVEL).astype(np.uint8)


def slice_png(image: SliceImage) -> bytes:
    """The slice as a greyscale PNG, one pixel per grid point, depth growing downwards."""
    buffer = io.BytesIO()
    Image.fromarray(slice_levels(image)).save(buffer, format="PNG")  # uint8 2D gives mode L
    return buffer.getvalue()


class _SliceFlowable(Flowable):
    """Slice at its physical aspect ratio with labelled defect frames drawn over it."""

    def __init__(
        self, image: SliceImage, markers: Sequence[tuple[str, Defect]], width_pt: float
    ) -> None:
        super().__init__()
        self.png = slice_png(image)
        self.markers = list(markers)
        self.x0_mm = float(image.x_grid_mm[0])
        self.z0_mm = float(image.z_grid_mm[0])
        x_range_mm = float(image.x_grid_mm[-1]) - self.x0_mm or 1.0
        z_range_mm = float(image.z_grid_mm[-1]) - self.z0_mm or 1.0
        self.scale_pt_per_mm = width_pt / x_range_mm
        self.width = width_pt
        self.height = z_range_mm * self.scale_pt_per_mm

    def wrap(self, avail_width: float, avail_height: float) -> tuple[float, float]:
        return self.width, self.height

    def draw(self) -> None:
        canvas = self.canv
        canvas.drawImage(ImageReader(io.BytesIO(self.png)), 0, 0, self.width, self.height)
        canvas.setStrokeColor(white)
        canvas.setFillColor(white)
        canvas.setLineWidth(0.8)
        canvas.setFont(FONT_BOLD, 7)
        scale = self.scale_pt_per_mm
        for label, defect in self.markers:
            width_mm = defect.size_mm + 2 * BOX_MARGIN_MM
            left = (defect.x_mm - self.x0_mm - width_mm / 2) * scale
            top = self.height - (defect.depth_mm - self.z0_mm - BOX_HEIGHT_MM / 2) * scale
            canvas.rect(left, top - BOX_HEIGHT_MM * scale, width_mm * scale, BOX_HEIGHT_MM * scale)
            if label:
                canvas.drawString(left, top + 2.5, label)


def _grid_caption(image: SliceImage) -> str:
    x = image.x_grid_mm
    z = image.z_grid_mm
    return (
        f"Глубина {z[0]:.0f}..{z[-1]:.0f} мм, x {x[0]:.0f}..{x[-1]:.0f} мм, "
        f"шаг сетки {x[1] - x[0] if x.size > 1 else 0.0:.1f} мм."
    )


# --- growth chart -----------------------------------------------------------------------------


def growth_chart(
    points: Sequence[TrackPoint],
    forecast: GrowthForecast,
    critical_mm: float,
    *,
    width_pt: float,
    height_pt: float,
) -> Drawing:
    """Spot width per scan: solid line through the scans, dashed one-step forecast, dashed
    critical size. Same geometry rules as ``GrowthChart.tsx``."""
    left, right, top, bottom = 34.0, 10.0, 12.0, 22.0
    drawing = Drawing(width_pt, height_pt)
    sizes = [point.size_mm for point in points]
    last_mm = sizes[-1] if sizes else 0.0
    has_forecast = forecast.scans_to_critical is not None and bool(points)
    projected_mm = last_mm + forecast.slope_mm_per_scan
    steps = len(points) - 1 + (1 if has_forecast else 0)
    y_min = max(0.0, float(np.floor(min([*sizes, last_mm]) - 0.5)))
    y_max = max([critical_mm, *sizes, projected_mm if has_forecast else 0.0])
    plot_w = width_pt - left - right
    plot_h = height_pt - top - bottom

    def x(index: int) -> float:
        return left + (index / steps * plot_w if steps > 0 else plot_w / 2)

    def y(value_mm: float) -> float:
        return bottom + (value_mm - y_min) / ((y_max - y_min) or 1.0) * plot_h

    drawing.add(Line(left, bottom, left, height_pt - top, strokeColor=LINE))
    drawing.add(Line(left, bottom, width_pt - right, bottom, strokeColor=LINE))
    drawing.add(
        Line(
            left,
            y(critical_mm),
            width_pt - right,
            y(critical_mm),
            strokeColor=MUTED,
            strokeDashArray=[4, 4],
        )
    )
    label = f"критический размер {critical_mm:.0f} мм"
    caption = String(left + 4, y(critical_mm) + 4, label, fontName=FONT, fontSize=7)
    caption.fillColor = CAPTION
    drawing.add(caption)
    for value_mm, text in ((critical_mm, f"{critical_mm:.0f}"), (y_min, f"{y_min:.1f}")):
        tick = String(left - 4, y(value_mm) - 2.5, text, fontName=FONT, fontSize=7)
        tick.textAnchor = "end"
        tick.fillColor = CAPTION
        drawing.add(tick)
    last_index = len(points) - 1
    if has_forecast:
        drawing.add(
            Line(
                x(last_index),
                y(last_mm),
                x(last_index + 1),
                y(projected_mm),
                strokeColor=SECONDARY,
                strokeWidth=1.5,
                strokeDashArray=[5, 4],
            )
        )
    if len(points) > 1:
        coords = [c for i, p in enumerate(points) for c in (x(i), y(p.size_mm))]
        drawing.add(PolyLine(coords, strokeColor=INK, strokeWidth=1.5))
    for index, point in enumerate(points):
        fill = INK if index == last_index else white
        drawing.add(
            Circle(
                x(index), y(point.size_mm), 3.2, fillColor=fill, strokeColor=INK, strokeWidth=1.2
            )
        )
        day = String(x(index), bottom - 12, point.scanned_at.astimezone(UTC).strftime("%d.%m"))
        day.fontName, day.fontSize, day.textAnchor, day.fillColor = FONT, 7, "middle", CAPTION
        drawing.add(day)
    return drawing


# --- page footer ------------------------------------------------------------------------------


class _NumberedCanvas(Canvas):
    """Canvas that knows the page count: the footer of every page says "N из M"."""

    def __init__(self, *args: object, report_date: str, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._report_date = report_date
        self._page_states: list[dict[str, object]] = []

    def showPage(self) -> None:  # noqa: N802  # reportlab API name
        self._page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._page_states)
        for state in self._page_states:
            self.__dict__.update(state)
            self._footer(total)
            super().showPage()
        super().save()

    def _footer(self, total: int) -> None:
        width_pt, _ = A4
        self.setStrokeColor(LINE_SOFT)
        left = PAGE_MARGIN_PT + FRAME_PADDING_PT
        self.line(left, 16 * mm, width_pt - left, 16 * mm)
        self.setFillColor(CAPTION)
        self.setFont(FONT, 7.5)
        self.drawString(left, 12 * mm, FOOTER_NOTE)
        self.drawString(
            left,
            8.5 * mm,
            f"Страница {self._pageNumber} из {total}, отчёт от {self._report_date}.",
        )


# --- report sections --------------------------------------------------------------------------


def _focus_match(report: ComparisonReport) -> MatchedDefect | None:
    """The pair the chart follows: a growing pair first, else the riskiest current defect."""
    with_current = [m for m in report.matches if m.current_defect is not None]
    growing = [m for m in with_current if m.status == "growing"]
    pool = growing or with_current
    if not pool:
        return None
    return max(pool, key=lambda m: m.current_defect.risk_score if m.current_defect else 0.0)


def _header_section(
    part_id: str,
    description: str,
    scans: Sequence[StoredScan],
    baseline: StoredScan | None,
    generated_at: datetime,
    content_w: float,
) -> list[Flowable]:
    latest = scans[0]
    calibration = latest.calibration
    cv = calibration.repeatability_cv
    rows = [
        [
            _date_time(scan.scanned_at),
            _source(scan.source),
            str(len(scan.detection.defects)),
            f"{max((d.risk_score for d in scan.detection.defects), default=0.0):.0f}",
            "эталон" if baseline is not None and scan.scan_id == baseline.scan_id else "",
        ]
        for scan in scans
    ]
    return [
        _p("AEROSAFE", BRAND),
        Spacer(1, 6),
        _p(f"Отчёт по детали {part_id}", TITLE),
        Spacer(1, 4),
        _p(description or "Описание не задано.", BODY),
        _p(
            f"Дата отчёта {_date_time(generated_at)} UTC, сканов в истории {len(scans)}.",
            NOTE,
        ),
        Spacer(1, 14),
        _p("Калибровка последнего скана", SECTION),
        Spacer(1, 6),
        _key_values(
            [
                ("Скорость звука", f"{calibration.sound_speed_m_s:.0f} м/с"),
                ("Задержка электроники", f"{calibration.electronics_delay_s * 1e6:.2f} мкс"),
                ("Порог детекции", f"{calibration.detection_threshold:.1f}"),
                ("Повторяемость, CV", "не измерена" if cv is None else f"{cv * 100:.2f}%"),
                ("Дата калибровки", _date_time(calibration.calibrated_at)),
                ("Источник", calibration.source),
            ],
            content_w,
        ),
        Spacer(1, 14),
        _p("История сканов", SECTION),
        Spacer(1, 6),
        _table(
            ["Дата, UTC", "Источник", "Дефекты", "Макс. риск", "Эталон"],
            rows,
            [content_w * f for f in (0.24, 0.30, 0.14, 0.16, 0.16)],
        ),
    ]


def _latest_scan_section(
    latest: StoredScan,
    image: SliceImage,
    report: ComparisonReport | None,
    issue_line: str | None,
    content_w: float,
) -> list[Flowable]:
    defects = latest.detection.defects
    markers = [(f"D{i + 1}", d) for i, d in enumerate(defects)]
    if report is not None:
        verdict = f"Вердикт: {VERDICT_LABEL[report.verdict]}. {DECISION[report.verdict]}"
    elif issue_line == GRID_MISMATCH_LINE:
        verdict = "Вердикт не вынесен: сетки эталона и текущего скана разные."
    else:
        verdict = "Вердикт: эталон не выбран."
    rows = [
        [
            f"D{i + 1}",
            _mm(d.x_mm),
            _mm(d.depth_mm),
            _mm(d.size_mm),
            f"{d.peak_amplitude:.1f}",
            f"{d.risk_score:.0f}",
        ]
        for i, d in enumerate(defects)
    ]
    flow: list[Flowable] = [
        _p(f"Последний скан, {_date_time(latest.scanned_at)} UTC", SECTION),
        _p(f"Источник: {_source(latest.source)}.", NOTE),
        Spacer(1, 8),
        _SliceFlowable(image, markers, content_w),
        Spacer(1, 4),
        _p(_grid_caption(image), NOTE),
        Spacer(1, 10),
        _p(verdict, BODY_BOLD),
        Spacer(1, 10),
    ]
    if rows:
        flow.append(
            _table(
                ["ID", "Позиция x", "Глубина", "Ширина пятна", "Амплитуда", "Риск"],
                rows,
                [content_w * f for f in (0.1, 0.18, 0.18, 0.2, 0.18, 0.16)],
            )
        )
    else:
        flow.append(_p("Детекция не нашла дефектов в зоне анализа.", BODY))
    return flow


def _forecast_card(forecast: GrowthForecast | None, width_pt: float) -> Table:
    if forecast is None:
        title, note = "Прогноза нет", "В текущем скане нет дефекта для трека."
    elif forecast.scans_to_critical is not None:
        n = forecast.scans_to_critical
        title = f"Осталось {n} {plural(n, CHECKS)}"
        note = (
            f"Рост {forecast.slope_mm_per_scan:.2f} мм за скан, прогноз построен по "
            f"{forecast.n_points} {plural(forecast.n_points, POINTS)}."
        )
    else:
        title, note = "Прогноза нет", sentence(forecast.reason)
    card = Table(
        [[_p("ПРОГНОЗ", CARD_LABEL)], [_p(title, CARD_TITLE)], [_p(note, CARD_NOTE)]],
        colWidths=[width_pt],
    )
    card.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), INK),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (0, 0), 10),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
            ]
        )
    )
    return card


def _comparison_section(
    session: Session,
    settings: Settings,
    part_id: str,
    report: ComparisonReport,
    baseline: StoredScan,
    latest: StoredScan,
    content_w: float,
) -> list[Flowable]:
    gap = 10.0
    half_w = (content_w - gap) / 2
    baseline_image = repository.load_slice(session, settings, baseline.scan_id)
    current_image = repository.load_slice(session, settings, latest.scan_id)
    current_markers = [
        (f"D{i + 1}", m.current_defect)
        for i, m in enumerate(report.matches)
        if m.current_defect is not None and m.status in ("growing", "new")
    ]
    shift = (
        f"совмещение по фазовой корреляции, сдвиг x {report.shift_x_mm:.1f} мм."
        if report.registration_applied
        else "совмещение не применялось, на одном из срезов нет дефектов."
    )
    slices = Table(
        [
            [
                _p(f"Эталон, {_date(baseline.scanned_at)}", BODY_BOLD),
                _p(f"Текущий скан, {_date(latest.scanned_at)}", BODY_BOLD),
            ],
            [_p("Выбран оператором.", NOTE), _p(sentence(shift), NOTE)],
            [
                _SliceFlowable(baseline_image, [], half_w),
                _SliceFlowable(current_image, current_markers, half_w),
            ],
        ],
        colWidths=[half_w + gap, half_w],
        hAlign="LEFT",
    )
    slices.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )

    focus = _focus_match(report)
    focus_label = f"D{report.matches.index(focus) + 1}" if focus is not None else "D1"
    card_w = 58 * mm
    chart_w = content_w - card_w - gap
    forecast: GrowthForecast | None = None
    if focus is not None and focus.current_defect is not None:
        points = growth.build_track(
            session,
            settings,
            part_id,
            around_x_mm=focus.current_defect.x_mm,
            around_depth_mm=focus.current_defect.depth_mm,
        )
        forecast = growth.forecast(points, settings)
        chart: Flowable = growth_chart(
            points,
            forecast,
            settings.ultrasound.critical_size_mm,
            width_pt=chart_w,
            height_pt=62 * mm,
        )
    else:
        chart = _p("В текущем скане нет дефекта для трека.", BODY)
    growth_row = Table(
        [[chart, _forecast_card(forecast, card_w)]],
        colWidths=[chart_w + gap, card_w],
        hAlign="LEFT",
    )
    growth_row.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )

    def width(defect: Defect | None) -> str:
        return f"ширина {_mm(defect.size_mm)}" if defect is not None else "нет"

    rows = [
        [
            f"D{i + 1}",
            width(m.baseline_defect),
            width(m.current_defect),
            _mm(m.distance_mm) if m.distance_mm is not None else "нет",
            STATUS_LABEL[m.status],
        ]
        for i, m in enumerate(report.matches)
    ]
    matches: Flowable = (
        _table(
            ["Пара", "Эталон", "Текущий", "Расстояние", "Статус"],
            rows,
            [content_w * f for f in (0.12, 0.24, 0.24, 0.2, 0.2)],
        )
        if rows
        else _p("Ни в эталоне, ни в текущем скане дефектов нет.", BODY)
    )
    return [
        _p("Сравнение с эталоном", SECTION),
        _p(f"Вердикт: {VERDICT_LABEL[report.verdict]}. {DECISION[report.verdict]}", NOTE),
        Spacer(1, 8),
        slices,
        Spacer(1, 14),
        KeepTogether(
            [
                _p(f"Рост ширины пятна {focus_label} по сканам", BODY_BOLD),
                Spacer(1, 6),
                growth_row,
                Spacer(1, 4),
                _p("Пунктир это линейный прогноз, точки это измеренные сканы.", NOTE),
            ]
        ),
        Spacer(1, 14),
        KeepTogether([_p("Сопоставление дефектов", BODY_BOLD), Spacer(1, 6), matches]),
    ]


# --- entry point ------------------------------------------------------------------------------


def build_part_report(
    session: Session,
    settings: Settings,
    part_id: str,
    *,
    generated_at: datetime | None = None,
) -> bytes:
    """PDF report of ``part_id``: header and calibration, latest scan, comparison and growth.

    Raises ``repository.NotFoundError`` for an unknown part and ``NoScansError`` for a part
    without scans. Without a baseline the comparison page is replaced by one line.
    """
    part = repository.get_part(session, part_id)
    if part is None:
        raise repository.NotFoundError(f"part '{part_id}' not found")
    scans = repository.list_scans(session, part_id)
    if not scans:
        raise NoScansError(f"у детали '{part_id}' нет сканов, отчёт строить не из чего")
    register_fonts()
    moment = generated_at or datetime.now(UTC)
    latest = scans[0]
    baseline = repository.get_baseline(session, part_id)

    report: ComparisonReport | None = None
    issue_line: str | None = None
    try:
        report = growth.compare_scans(session, settings, part_id, current_scan_id=latest.scan_id)
    except growth.BaselineMissingError:
        issue_line = NO_BASELINE_LINE
    except growth.GridMismatchError:
        issue_line = GRID_MISMATCH_LINE

    page_w, _ = A4
    content_w = page_w - 2 * PAGE_MARGIN_PT - 2 * FRAME_PADDING_PT
    story: list[Flowable] = _header_section(
        part.part_id, part.description, scans, baseline, moment, content_w
    )
    story.append(PageBreak())
    latest_image = repository.load_slice(session, settings, latest.scan_id)
    story += _latest_scan_section(latest, latest_image, report, issue_line, content_w)
    if report is not None and baseline is not None:
        story.append(PageBreak())
        story += _comparison_section(
            session, settings, part_id, report, baseline, latest, content_w
        )
    else:
        story += [Spacer(1, 16), _p(issue_line or NO_BASELINE_LINE, BODY_BOLD)]

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=PAGE_MARGIN_PT,
        rightMargin=PAGE_MARGIN_PT,
        topMargin=PAGE_MARGIN_PT,
        bottomMargin=24 * mm,
        title=f"AEROSAFE {part.part_id}",
        author="AEROSAFE",
        invariant=1,
    )
    document.build(story, canvasmaker=partial(_NumberedCanvas, report_date=_date(moment)))
    pdf = buffer.getvalue()
    logger.info("report of part %s built: %d scans, %d bytes", part_id, len(scans), len(pdf))
    return pdf
