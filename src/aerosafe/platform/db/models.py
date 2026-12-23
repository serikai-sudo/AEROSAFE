"""SQLAlchemy 2.0 tables of the ultrasound branch: parts, scans, defects.

Arrays are never stored here: scans keep the paths of their NPZ files relative to
``settings.data_dir``. There is no delete: the history only grows.
"""

from datetime import UTC, datetime

from sqlalchemy import DateTime, Dialect, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator


class UTCDateTime(TypeDecorator[datetime]):
    """Timezone-aware datetime stored as UTC; SQLite drops tzinfo, it is restored on read."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("naive datetime cannot be stored, use an aware one")
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        return None if value is None else value.replace(tzinfo=UTC)


class Base(DeclarativeBase):
    """Declarative base of the ultrasound tables."""


class PartRow(Base):
    __tablename__ = "parts"

    part_id: Mapped[str] = mapped_column(String, primary_key=True)
    description: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime)

    scans: Mapped[list["UltrasoundScanRow"]] = relationship(back_populates="part")


class UltrasoundScanRow(Base):
    __tablename__ = "ultrasound_scans"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    part_id: Mapped[str] = mapped_column(ForeignKey("parts.part_id"), index=True)
    scanned_at: Mapped[datetime] = mapped_column(UTCDateTime)
    position_index: Mapped[int] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String)
    ambient_temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_baseline: Mapped[bool] = mapped_column(default=False)
    fmc_npz_path: Mapped[str | None] = mapped_column(String, nullable=True)
    slice_npz_path: Mapped[str] = mapped_column(String)
    calibration_json: Mapped[str] = mapped_column(Text)
    processing_json: Mapped[str] = mapped_column(Text)
    notes: Mapped[str] = mapped_column(Text, default="")
    detection_image_ref: Mapped[str] = mapped_column(String)
    detected_at: Mapped[datetime] = mapped_column(UTCDateTime)
    # U9 thermal channel: NULL when the scan has no thermal frame
    thermal_npz_path: Mapped[str | None] = mapped_column(String, nullable=True)
    channels_agree: Mapped[bool | None] = mapped_column(nullable=True)

    part: Mapped[PartRow] = relationship(back_populates="scans")
    defects: Mapped[list["ScanDefectRow"]] = relationship(
        back_populates="scan", order_by="ScanDefectRow.rank"
    )


class ScanDefectRow(Base):
    __tablename__ = "scan_defects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scan_id: Mapped[str] = mapped_column(ForeignKey("ultrasound_scans.id"), index=True)
    defect_id: Mapped[str] = mapped_column(String)
    rank: Mapped[int] = mapped_column(Integer)
    x_mm: Mapped[float] = mapped_column(Float)
    depth_mm: Mapped[float] = mapped_column(Float)
    size_mm: Mapped[float] = mapped_column(Float)
    peak_amplitude: Mapped[float] = mapped_column(Float)
    risk_score: Mapped[float] = mapped_column(Float)
    thermal_confirms: Mapped[bool | None] = mapped_column(nullable=True)

    scan: Mapped[UltrasoundScanRow] = relationship(back_populates="defects")
