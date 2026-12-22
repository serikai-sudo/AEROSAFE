"""Hardware abstraction layer: interfaces every real or simulated device implements."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from aerosafe.contracts.ascan import FMCMatrix
from aerosafe.contracts.thermal import ThermalFrame


class Pulser(ABC):
    """High-voltage pulser that excites one piezo element at a time."""

    @abstractmethod
    def fire(self, element_index: int) -> None:
        """Send one excitation pulse to element ``element_index``."""


class Digitizer(ABC):
    """ADC that records the echo on the active receive element."""

    @property
    @abstractmethod
    def sample_rate_hz(self) -> float:
        """Sampling rate of the ADC in hertz."""

    @abstractmethod
    def capture(self, n_samples: int) -> NDArray[np.float32]:
        """Record ``n_samples`` samples after the trigger, returned as a 1D float32 array."""


class MotionAxis(ABC):
    """Stepper axis that moves the array along the scan path."""

    @property
    @abstractmethod
    def position_index(self) -> int:
        """Current array position along the scan path, 0 at home."""

    @abstractmethod
    def home(self) -> None:
        """Move to the home position and reset ``position_index`` to 0."""

    @abstractmethod
    def step(self, n_steps: int) -> None:
        """Move by ``n_steps`` scan positions; negative values move back."""


class ThermalCamera(ABC):
    """Thermal camera of the independent second channel."""

    @abstractmethod
    def capture_frame(self) -> ThermalFrame:
        """Capture one temperature frame in degrees Celsius."""


class AmbientTempSensor(ABC):
    """Air temperature sensor used for thermal and acoustic compensation."""

    @abstractmethod
    def read_temp_c(self) -> float:
        """Return the ambient temperature in degrees Celsius."""


class FMCSource(ABC):
    """Single entry point of the pipeline for ultrasonic data (F1).

    A hardware implementation will be composed of a Pulser and a Digitizer; the
    simulator implements it directly.
    """

    @abstractmethod
    def acquire_fmc(self, position_index: int = 0) -> FMCMatrix:
        """Acquire a complete Full Matrix Capture at scan position ``position_index``."""
