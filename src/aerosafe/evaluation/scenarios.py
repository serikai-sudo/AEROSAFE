"""P1: labelled synthetic runs, what was done to the model and what the stand would record.

This is the only place where modal numbers are tied to a mechanical cause. All numbers
below are working hypotheses until the real stand is measured:

* ``healthy``: board mode at 450 Hz, holder mode at 120 Hz seen by every sensor;
* ``loosened_board_mount``: the mount of the board is softer and rubs, its mode drops to
  380 Hz, moves 1.6 times more and is damped more; the holder is untouched;
* ``shifted_holder_seat``: the whole model sits softer in the holder, the holder mode drops
  from 120 to 100 Hz on EVERY sensor; the board is untouched.
"""

import hashlib
from typing import Literal

from aerosafe.config import Settings
from aerosafe.contracts.labels import GroundTruthLabel, TrueCondition
from aerosafe.contracts.run import Placement, Run
from aerosafe.core.sim import Mode, ResponseChannel, StandSimulator

Scenario = Literal["healthy", "loosened_board_mount", "shifted_holder_seat"]

ASSEMBLY_ID = "sim-assembly"
STAND_MODE = "band noise"

BOARD_MODE = Mode(freq_hz=450.0, zeta=0.03, gain=0.4)
LOOSENED_BOARD_MODE = Mode(freq_hz=380.0, zeta=0.04, gain=0.4 * 1.6)
HOLDER_FREQ_HZ = 120.0
SHIFTED_HOLDER_FREQ_HZ = 100.0
HOLDER_ZETA = 0.04
# Share of the holder mode in the motion of each sensor; the channel is named by its place.
HOLDER_GAINS: tuple[tuple[Placement, float], ...] = (
    ("board", 0.6),
    ("holder", 1.0),
    ("frame", 0.8),
)

TRUE_CONDITIONS: dict[Scenario, TrueCondition] = {
    "healthy": "healthy",
    "loosened_board_mount": "internal_mount_changed",
    "shifted_holder_seat": "housing_seat_changed",
}


def scenario_channels(scenario: Scenario) -> list[ResponseChannel]:
    """Modal parameters of the three response sensors in ``scenario``."""
    if scenario not in TRUE_CONDITIONS:
        raise ValueError(f"unknown scenario {scenario!r}, expected one of {list(TRUE_CONDITIONS)}")
    board_mode = LOOSENED_BOARD_MODE if scenario == "loosened_board_mount" else BOARD_MODE
    holder_freq_hz = SHIFTED_HOLDER_FREQ_HZ if scenario == "shifted_holder_seat" else HOLDER_FREQ_HZ
    channels: list[ResponseChannel] = []
    for placement, gain in HOLDER_GAINS:
        modes = [Mode(freq_hz=holder_freq_hz, zeta=HOLDER_ZETA, gain=gain)]
        if placement == "board":
            modes.append(board_mode)
        channels.append(ResponseChannel(name=placement, placement=placement, modes=modes))
    return channels


def make_labeled_run(
    scenario: Scenario, settings: Settings, seed: int
) -> tuple[Run, GroundTruthLabel]:
    """Synthetic run of ``scenario`` and, separately, its correct answer.

    Nothing in the run tells the scenario: the id is a hash, the rest is the same for all.
    """
    channels = scenario_channels(scenario)
    digest = hashlib.sha256(f"{scenario}:{seed}".encode()).hexdigest()
    run = StandSimulator(channels, settings).simulate_run(
        seed=seed, run_id=f"sim-{digest[:12]}", assembly_id=ASSEMBLY_ID, mode=STAND_MODE
    )
    label = GroundTruthLabel(
        run_id=run.run_id,
        true_condition=TRUE_CONDITIONS[scenario],
        notes=f"synthetic scenario {scenario}, seed {seed}",
    )
    return run, label
