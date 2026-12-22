"""Ground truth for evaluation ONLY.

Labels are stored and used exclusively by evaluation code (``aerosafe.evaluation``) to
score the analysis. Analysis modules (hal, core, platform, server) never import this
module. It is deliberately not exported from ``aerosafe.contracts``: import it by full
path, ``from aerosafe.contracts.labels import GroundTruthLabel``.
"""

from typing import Literal

from pydantic import Field

from aerosafe.contracts.base import Contract

TrueCondition = Literal[
    "healthy",
    "internal_mount_changed",
    "housing_seat_changed",
    "both_changed",
]


class GroundTruthLabel(Contract):
    """What was actually done to the assembly before run ``run_id``."""

    run_id: str = Field(min_length=1)
    true_condition: TrueCondition
    notes: str = ""
