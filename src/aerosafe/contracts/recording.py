"""Single ultrasonic recording (one A-scan from a file, the simulator or the hardware)."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import AwareDatetime, Field

from aerosafe.contracts.base import Contract, Float32Array1D

RecordingSource = Literal["file", "sim", "hardware"]


class UltrasoundRecording(Contract):
    """Uniformly sampled echo voltage of one channel.

    ``t0_s`` is the time of the first sample relative to the trigger; it may be negative
    when the oscilloscope keeps a pre-trigger part. ``source="sim"`` marks simulated
    data, which the interface must label as synthetic.
    """

    voltage_v: Float32Array1D
    sample_rate_hz: float = Field(gt=0.0)
    t0_s: float = Field(allow_inf_nan=False)
    source: RecordingSource
    specimen_id: str | None = None
    thickness_mm: float | None = Field(default=None, gt=0.0)
    gain_db: float | None = Field(default=None, allow_inf_nan=False)
    channel_note: str = ""
    recorded_at: AwareDatetime

    @property
    def duration_s(self) -> float:
        return self.voltage_v.size / self.sample_rate_hz

    @property
    def time_s(self) -> NDArray[np.float64]:
        """Read-only sample times: ``t0_s + k / sample_rate_hz``."""
        time_s = self.t0_s + np.arange(self.voltage_v.size, dtype=np.float64) / self.sample_rate_hz
        time_s.setflags(write=False)
        return time_s
