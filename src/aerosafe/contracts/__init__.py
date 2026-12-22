"""Data contracts: the only allowed way to pass data between AEROSAFE modules.

``GroundTruthLabel`` is intentionally not exported here: it is for evaluation only and is
imported by full path from ``aerosafe.contracts.labels``.
"""

from aerosafe.contracts.assembly import Assembly, AssemblyPurpose
from aerosafe.contracts.base import Contract, Float32Array1D, Float32Array2D, Float64Array1D
from aerosafe.contracts.quality import ChannelQuality, QualityCode, QualityIssue, RunQuality
from aerosafe.contracts.result import Result, Verdict
from aerosafe.contracts.run import Axis, Channel, Run, RunSource, SensorRole

__all__ = [
    "Assembly",
    "AssemblyPurpose",
    "Axis",
    "Channel",
    "ChannelQuality",
    "Contract",
    "Float32Array1D",
    "Float32Array2D",
    "Float64Array1D",
    "QualityCode",
    "QualityIssue",
    "Result",
    "Run",
    "RunQuality",
    "RunSource",
    "SensorRole",
    "Verdict",
]
