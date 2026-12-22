"""Record quality verdicts: which channels are fit for analysis and why not."""

from typing import Literal

from pydantic import Field, model_validator

from aerosafe.contracts.base import Contract

QualityCode = Literal[
    "non_monotonic_time",
    "gaps",
    "duplicates",
    "out_of_range",
    "rate_mismatch",
    "insufficient_rate",
]


class QualityIssue(Contract):
    """One problem found in a channel record."""

    code: QualityCode
    detail: str


class ChannelQuality(Contract):
    """Quality verdict for one channel: a usable channel has no issues, an unusable one
    always states at least one reason."""

    channel_name: str = Field(min_length=1)
    usable: bool
    issues: list[QualityIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_consistency(self) -> "ChannelQuality":
        if self.usable and self.issues:
            raise ValueError("a usable channel must not have issues")
        if not self.usable and not self.issues:
            raise ValueError("an unusable channel must state at least one issue")
        return self


class RunQuality(Contract):
    """Quality verdicts for all channels of one run."""

    run_id: str = Field(min_length=1)
    channels: list[ChannelQuality]

    @model_validator(mode="after")
    def _check_unique_channel_names(self) -> "RunQuality":
        names = [channel.channel_name for channel in self.channels]
        if len(names) != len(set(names)):
            raise ValueError("channel names in a run quality report must be unique")
        return self

    @property
    def usable_channel_names(self) -> list[str]:
        return [channel.channel_name for channel in self.channels if channel.usable]
