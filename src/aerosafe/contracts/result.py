"""Diagnostic result shown to the engineer."""

from typing import Literal

from pydantic import AwareDatetime, Field

from aerosafe.contracts.base import Contract

Verdict = Literal[
    "as_baseline",
    "change_detected",
    "internal_mount",
    "housing_seat",
    "insufficient_data",
]


class Result(Contract):
    """Verdict for one run, with what was read to reach it.

    ``change_detected`` means a change was found but the cause is not resolved;
    ``insufficient_data`` means the data cannot support any conclusion.
    """

    run_id: str = Field(min_length=1)
    verdict: Verdict
    explanation: str
    channels_read: list[str]
    data_read_kb: float = Field(ge=0.0)
    created_at: AwareDatetime
