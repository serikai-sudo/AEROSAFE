"""One recording session and its sensor channels: the only input of the analysis."""

from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from aerosafe.contracts.base import ABSOLUTE_ZERO_C, Contract, Float32Array1D

Axis = Literal["x", "y", "z"]
SensorRole = Literal["response", "reference"]
Placement = Literal["board", "holder", "frame"]
RunSource = Literal["synthetic", "file", "replay"]


def _require_unique(names: list[str]) -> None:
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate channel names: {duplicates}")


class Channel(Contract):
    """Uniformly sampled signal of one sensor axis.

    ``sensor_role`` separates the sensors on the satellite model (``response``) from the
    stand sensor that measures the excitation (``reference``), which a flight unit would
    not have. ``placement`` says where on the model the sensor sits; ``None`` means the
    shaker table or an unknown place.
    """

    name: str = Field(min_length=1)
    axis: Axis | None = None
    unit: str = Field(min_length=1)
    sample_rate_hz: float = Field(gt=0.0)
    sensor_role: SensorRole
    placement: Placement | None = None
    samples: Float32Array1D

    @property
    def duration_s(self) -> float:
        return self.samples.size / self.sample_rate_hz


class Run(Contract):
    """One recording of an assembly.

    Deliberately has no field with the correct answer (what is broken): analysis input
    must not contain it. Ground truth lives in ``contracts.labels`` and is read only by
    evaluation code. ``source="synthetic"`` marks simulated data, which the UI must label;
    ``source="file"`` is a recording of the stand read from a file.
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
        _require_unique([channel.name for channel in self.channels])
        return self

    def channel(self, name: str) -> Channel:
        """Return the channel called ``name``; raises KeyError if absent."""
        for channel in self.channels:
            if channel.name == name:
                return channel
        raise KeyError(f"run {self.run_id!r} has no channel {name!r}")


class ChannelMeta(Contract):
    """``Channel`` without samples: what the person at the stand states about a sensor.

    The role is mandatory, and a sensor on the model (``response``) must say where it sits.
    ``sample_rate_hz`` may be omitted when the file itself carries time.
    """

    name: str = Field(min_length=1)
    axis: Axis | None = None
    unit: str = Field(min_length=1)
    sample_rate_hz: float | None = Field(default=None, gt=0.0)
    sensor_role: SensorRole
    placement: Placement | None = None

    @model_validator(mode="after")
    def _check_response_placement(self) -> "ChannelMeta":
        if self.sensor_role == "response" and self.placement is None:
            raise ValueError(f"response channel {self.name!r} must state its placement")
        return self


class RunMeta(Contract):
    """``Run`` without samples: the content of the JSON sidecar next to a data file.

    Like ``Run`` it has no field with the correct answer.
    """

    run_id: str = Field(min_length=1)
    assembly_id: str = Field(min_length=1)
    source: RunSource = "file"
    started_at: AwareDatetime
    mode: str = ""
    temperature_c: float | None = Field(default=None, gt=ABSOLUTE_ZERO_C)
    channels: list[ChannelMeta] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique_channel_names(self) -> "RunMeta":
        _require_unique([channel.name for channel in self.channels])
        return self
