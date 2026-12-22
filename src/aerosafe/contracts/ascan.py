"""Raw ultrasonic echoes: single A-scans and the Full Matrix Capture (FMC) set."""

from pydantic import AwareDatetime, Field, PrivateAttr, model_validator

from aerosafe.contracts.base import Contract, Float32Array1D


class AScan(Contract):
    """One digitized echo: element ``element_tx`` fires, element ``element_rx`` listens."""

    element_tx: int = Field(ge=0)
    element_rx: int = Field(ge=0)
    samples: Float32Array1D
    sample_rate_hz: float = Field(gt=0.0)
    timestamp: AwareDatetime

    @property
    def duration_s(self) -> float:
        return self.samples.size / self.sample_rate_hz


class FMCMatrix(Contract):
    """Complete FMC set: exactly one A-scan for every (tx, rx) pair of ``n_elements``.

    All A-scans must share sample rate and sample count, since TFM indexes them by time.
    """

    n_elements: int = Field(ge=1)
    ascans: list[AScan]

    _index: dict[tuple[int, int], AScan] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _check_complete(self) -> "FMCMatrix":
        expected_count = self.n_elements**2
        if len(self.ascans) != expected_count:
            raise ValueError(
                f"FMC with {self.n_elements} elements needs {expected_count} A-scans, "
                f"got {len(self.ascans)}"
            )
        index: dict[tuple[int, int], AScan] = {}
        for ascan in self.ascans:
            pair = (ascan.element_tx, ascan.element_rx)
            if ascan.element_tx >= self.n_elements or ascan.element_rx >= self.n_elements:
                raise ValueError(f"element pair {pair} out of range for {self.n_elements} elements")
            if pair in index:
                raise ValueError(f"duplicate A-scan for element pair {pair}")
            index[pair] = ascan
        first = self.ascans[0]
        for ascan in self.ascans[1:]:
            if ascan.sample_rate_hz != first.sample_rate_hz:
                raise ValueError("all A-scans must share the same sample_rate_hz")
            if ascan.samples.size != first.samples.size:
                raise ValueError("all A-scans must have the same number of samples")
        self._index = index
        return self

    @property
    def sample_rate_hz(self) -> float:
        return self.ascans[0].sample_rate_hz

    @property
    def n_samples(self) -> int:
        return self.ascans[0].samples.size

    def get(self, tx: int, rx: int) -> AScan:
        """Return the A-scan for transmitter ``tx`` and receiver ``rx``."""
        try:
            return self._index[(tx, rx)]
        except KeyError:
            raise IndexError(
                f"element pair ({tx}, {rx}) out of range for {self.n_elements} elements"
            ) from None
