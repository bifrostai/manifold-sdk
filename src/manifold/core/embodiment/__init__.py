"""A robot's canonical action space and what it reports about itself.

An Embodiment owns one canonical action space (the single representation it is
defined in) plus its proprioception (the state it reports each step: end-effector
pose, joint angles, a mobile base's pose and torso joints). It is reusable across
benchmarks. The cameras and task signals a benchmark adds live in `sensor.py` and
`benchmark.py`.

The action space is one typed spec carrying its conventions: rotation format,
gripper polarity, frame, and delta-vs-absolute. A whole-body action is a
`CompositeActionSpace` of such specs, one per body part, then an optional mode
slot. Two action spaces are compatible when equal, or when an adapter bridges them
(see `adapter.py`, `check.py`).

The pieces live in submodules — `spec` (the shared value-spec base),
`proprioception`, and `action_space` — and are re-exported here.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from manifold.core.embodiment.action_space import (
    ActionGroup,
    ActionSpace,
    BodyActionSpace,
    BodyPart,
    Command,
    CompositeActionSpace,
    EEActionSpace,
    JointActionSpace,
    ModeCut,
    SignalActionSpace,
    TaskSignal,
    UnifiedActionSpace,
)
from manifold.core.embodiment.end_effector import EndEffector, EndEffectorType
from manifold.core.embodiment.proprioception import (
    EEObservationSpec,
    GripperObservationSpec,
    JointObservationSpec,
    Proprioception,
)
from manifold.core.embodiment.spec import ValueSpec


class Embodiment(BaseModel):
    """A robot: its canonical action space and its proprioception.

    Reusable across benchmarks. A benchmark references an embodiment and adds
    sensors and task signals; a policy declares the action space it was trained
    to drive, which a check compares against this embodiment's `action`.

    `name` tells a benchmark's embodiments apart. A catalogue embodiment's name is a
    member of `EmbodimentName`, and any other embodiment takes any name. Pairing
    compares the action and the proprioception, never the name.

    `end_effectors` lists what ends each of the robot's arms, such as a gripper or a
    dexterous hand, and no two share a name. An empty list declares a robot with none.
    It is None when the embodiment does not declare them. A benchmark does not send it
    to the policy, so a policy on an older SDK never receives a type that it does not
    know.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    action: ActionSpace
    proprioception: Proprioception
    end_effectors: tuple[EndEffector, ...] | None = None

    @field_validator("end_effectors")
    @classmethod
    def _require_distinct_end_effector_names(
        cls, end_effectors: tuple[EndEffector, ...] | None
    ) -> tuple[EndEffector, ...] | None:
        """Refuse two end effectors with one name."""
        names = [end_effector.name for end_effector in end_effectors or ()]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"end effector names {repeated} appear more than once")
        return end_effectors


__all__ = [
    "ActionGroup",
    "ActionSpace",
    "BodyActionSpace",
    "BodyPart",
    "Command",
    "CompositeActionSpace",
    "EEActionSpace",
    "EEObservationSpec",
    "Embodiment",
    "EndEffector",
    "EndEffectorType",
    "GripperObservationSpec",
    "JointActionSpace",
    "JointObservationSpec",
    "ModeCut",
    "Proprioception",
    "SignalActionSpace",
    "TaskSignal",
    "UnifiedActionSpace",
    "ValueSpec",
]
