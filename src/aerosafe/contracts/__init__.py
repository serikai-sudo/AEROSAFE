"""Data contracts: the only allowed way to pass data between AEROSAFE modules.

Holds the contracts of both branches of plan v4.0: CubeSat vibration diagnostics
(P-branch) and the ultrasonic scanner (U-branch).

``GroundTruthLabel`` is intentionally not exported here: it is for evaluation only and is
imported by full path from ``aerosafe.contracts.labels``.
"""

from aerosafe.contracts.ascan import AScan, FMCMatrix
from aerosafe.contracts.assembly import Assembly, AssemblyPurpose
from aerosafe.contracts.base import Contract, Float32Array1D, Float32Array2D, Float64Array1D
from aerosafe.contracts.calibration import CalibrationParams
from aerosafe.contracts.defect import Defect, DetectionResult
from aerosafe.contracts.fusion import (
    DefectThermalCheck,
    StoredThermal,
    ThermalFusion,
    ThermalZone,
)
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.growth import (
    ComparisonReport,
    ComparisonVerdict,
    GrowthForecast,
    MatchedDefect,
    MatchStatus,
    TrackPoint,
)
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.quality import ChannelQuality, QualityCode, QualityIssue, RunQuality
from aerosafe.contracts.recording import RecordingSource, UltrasoundRecording
from aerosafe.contracts.result import Result, Verdict
from aerosafe.contracts.run import (
    Axis,
    Channel,
    ChannelMeta,
    Placement,
    Run,
    RunMeta,
    RunSource,
    SensorRole,
)
from aerosafe.contracts.scan import PartInfo, ScanRecord, StoredScan
from aerosafe.contracts.thermal import HotZone, ThermalFrame, ThermalResult

__all__ = [
    "AScan",
    "ArrayGeometry",
    "Assembly",
    "AssemblyPurpose",
    "Axis",
    "CalibrationParams",
    "Channel",
    "ChannelMeta",
    "ChannelQuality",
    "ComparisonReport",
    "ComparisonVerdict",
    "Contract",
    "Defect",
    "DefectThermalCheck",
    "DetectionResult",
    "FMCMatrix",
    "Float32Array1D",
    "Float32Array2D",
    "Float64Array1D",
    "GrowthForecast",
    "HotZone",
    "MatchStatus",
    "MatchedDefect",
    "PartInfo",
    "Placement",
    "QualityCode",
    "QualityIssue",
    "RecordingSource",
    "Result",
    "Run",
    "RunMeta",
    "RunQuality",
    "RunSource",
    "ScanRecord",
    "SensorRole",
    "SliceImage",
    "StoredScan",
    "StoredThermal",
    "ThermalFrame",
    "ThermalFusion",
    "ThermalResult",
    "ThermalZone",
    "TrackPoint",
    "UltrasoundRecording",
    "Verdict",
]
