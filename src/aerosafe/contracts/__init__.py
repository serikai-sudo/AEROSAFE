"""Data contracts: the only allowed way to pass data between AEROSAFE modules."""

from aerosafe.contracts.ascan import AScan, FMCMatrix
from aerosafe.contracts.base import Contract, Float32Array1D, Float32Array2D, Float64Array1D
from aerosafe.contracts.defect import Defect, DetectionResult
from aerosafe.contracts.geometry import ArrayGeometry
from aerosafe.contracts.image import SliceImage
from aerosafe.contracts.scan import PartInfo, ScanRecord
from aerosafe.contracts.thermal import HotZone, ThermalFrame, ThermalResult

__all__ = [
    "AScan",
    "ArrayGeometry",
    "Contract",
    "Defect",
    "DetectionResult",
    "FMCMatrix",
    "Float32Array1D",
    "Float32Array2D",
    "Float64Array1D",
    "HotZone",
    "PartInfo",
    "ScanRecord",
    "SliceImage",
    "ThermalFrame",
    "ThermalResult",
]
