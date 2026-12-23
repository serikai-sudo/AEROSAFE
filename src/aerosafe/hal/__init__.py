"""Hardware abstraction layer (HAL)."""

from aerosafe.hal.base import (
    AmbientTempSensor,
    Digitizer,
    FMCSource,
    MotionAxis,
    Pulser,
    ThermalCamera,
)
from aerosafe.hal.thermal_sim import SimThermalCamera

__all__ = [
    "AmbientTempSensor",
    "Digitizer",
    "FMCSource",
    "MotionAxis",
    "Pulser",
    "SimThermalCamera",
    "ThermalCamera",
]
