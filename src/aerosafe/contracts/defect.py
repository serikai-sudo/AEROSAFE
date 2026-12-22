"""Defects found on a reconstructed slice."""

from uuid import uuid4

from pydantic import AwareDatetime, Field, model_validator

from aerosafe.contracts.base import Contract


class Defect(Contract):
    """Single indication: position, size, echo strength and risk score (0..100)."""

    id: str = Field(default_factory=lambda: uuid4().hex, min_length=1)
    x_mm: float
    depth_mm: float = Field(ge=0.0)
    size_mm: float = Field(gt=0.0)
    peak_amplitude: float = Field(ge=0.0)
    risk_score: float = Field(ge=0.0, le=100.0)


class DetectionResult(Contract):
    """Output of defect detection on one slice; ``image_ref`` identifies that slice."""

    defects: list[Defect]
    image_ref: str = Field(min_length=1)
    detected_at: AwareDatetime

    @model_validator(mode="after")
    def _check_unique_ids(self) -> "DetectionResult":
        ids = [defect.id for defect in self.defects]
        if len(ids) != len(set(ids)):
            raise ValueError("defect ids must be unique within a detection result")
        return self
