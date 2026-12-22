"""Physical test assembly: one build of the satellite model on the shaker."""

from typing import Literal

from pydantic import AwareDatetime, Field

from aerosafe.contracts.base import Contract

AssemblyPurpose = Literal["development", "tuning", "final"]


class Assembly(Contract):
    """One assembly of the model.

    ``purpose`` keeps the P10 split honest: assemblies 1-3 for development, 4 for tuning
    thresholds, 5-6 for the final blind check only.
    """

    assembly_id: str = Field(min_length=1)
    description: str
    created_at: AwareDatetime
    purpose: AssemblyPurpose | None = None
