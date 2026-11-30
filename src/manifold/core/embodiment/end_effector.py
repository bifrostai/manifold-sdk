"""What ends each of a robot's arms: a gripper or a dexterous hand."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from manifold.lib.compat import StrEnum


class EndEffectorType(StrEnum):
    """What ends one of the robot's arms."""

    GRIPPER = "gripper"
    HAND = "hand"


class EndEffector(BaseModel):
    """One end effector of the robot, such as the `left` hand.

    `name` tells the robot's end effectors apart, such as `left` and `right`.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    end_effector_type: EndEffectorType


__all__ = ["EndEffector", "EndEffectorType"]
