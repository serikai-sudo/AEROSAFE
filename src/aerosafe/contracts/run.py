"""One recording session and its sensor channels: the only input of the analysis."""

from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from aerosafe.contracts.base import ABSOLUTE_ZERO_C, Contract, Float32Array1D

Axis = Literal["x", "y", "z"]
SensorRole = Literal["onboard", "reference"]
RunSource = Literal["synthetic", "csv", "replay"]


class Channel(Contract):
    """Uniformly sampled signal of one sensor axis.

    ``sensor_role`` separates the satellite's own sensors (``onboard``) from lab-only
    reference sensors (``reference``) that a flight unit would not have.
    """

    name: str = Field(min_length=1)
    axis: Axis | None = None
    unit: str = Field(min_length=1)
    sample_rate_hz: float = Field(gt=0.0)
    sensor_role: SensorRole
    samples: Float32Array1D

    @property
    def duration_s(self) -> float:
        return self.samples.size / self.sample_rate_hz


class Run(Contract):
    """One recording of an assembly.

    Deliberately has no field with the correct answer (what is broken): analysis input
    must not contain it. Ground truth lives in ``contracts.labels`` and is read only by
    evaluation code. ``source="synthetic"`` marks simulated data, which the UI must label.
    """

    run_id: str = Field(min_length=1)
    assembly_id: str = Field(min_length=1)
    source: RunSource
    started_at: AwareDatetime
    mode: str = ""
    temperature_c: float | None = Field(default=None, gt=ABSOLUTE_ZERO_C)
    channels: list[Channel] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique_channel_names(self) -> "Run":
        names = [channel.name for channel in self.channels]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate channel names: {duplicates}")
        return self

    def channel(self, name: str) -> Channel:
        """Return the channel called ``name``; raises KeyError if absent."""
        for channel in self.channels:
            if channel.name == name:
                return channel
        raise KeyError(f"run {self.run_id!r} has no channel {name!r}")
