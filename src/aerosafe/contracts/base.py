"""Shared base model and numpy array field types for all contracts.

Array fields are validated into read-only, finite, non-empty numpy arrays of a fixed
dtype and rank, and serialized by ``model_dump``/``model_dump_json`` as nested lists,
so ``Model.model_validate(model.model_dump())`` round-trips.
"""

from collections.abc import Callable
from typing import Annotated, Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, PlainSerializer, PlainValidator, WithJsonSchema

ABSOLUTE_ZERO_C = -273.15


class Contract(BaseModel):
    """Base for every inter-module data contract: immutable, no unknown fields."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")


def _array_validator(
    ndim: int, dtype: type[np.floating[Any]]
) -> Callable[[object], NDArray[np.floating[Any]]]:
    dtype_name = np.dtype(dtype).name

    def validate(value: object) -> NDArray[np.floating[Any]]:
        try:
            array = np.array(value, dtype=dtype, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"cannot convert to {dtype_name} array: {exc}") from exc
        if array.ndim != ndim:
            raise ValueError(f"expected {ndim}D array, got {array.ndim}D")
        if array.size == 0:
            raise ValueError("array must not be empty")
        if not np.all(np.isfinite(array)):
            raise ValueError("array must contain only finite values")
        array.setflags(write=False)
        return array

    return validate


def _array_to_list(array: NDArray[np.floating[Any]]) -> list[Any]:
    nested: list[Any] = array.tolist()
    return nested


def _array_json_schema(ndim: int) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "number"}
    for _ in range(ndim):
        schema = {"type": "array", "items": schema}
    return schema


Float32Array1D = Annotated[
    NDArray[np.float32],
    PlainValidator(_array_validator(1, np.float32)),
    PlainSerializer(_array_to_list, return_type=list),
    WithJsonSchema(_array_json_schema(1)),
]
Float32Array2D = Annotated[
    NDArray[np.float32],
    PlainValidator(_array_validator(2, np.float32)),
    PlainSerializer(_array_to_list, return_type=list),
    WithJsonSchema(_array_json_schema(2)),
]
Float64Array1D = Annotated[
    NDArray[np.float64],
    PlainValidator(_array_validator(1, np.float64)),
    PlainSerializer(_array_to_list, return_type=list),
    WithJsonSchema(_array_json_schema(1)),
]
