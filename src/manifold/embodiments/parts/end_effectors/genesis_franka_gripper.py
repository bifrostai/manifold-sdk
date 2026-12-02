"""The Franka Panda gripper: closed by a negative value, reporting its two finger joints."""

from __future__ import annotations

from manifold.core.conventions import GripperFormat
from manifold.core.embodiment import GripperObservationSpec
from manifold.core.embodiment.robot import Gripper

GENESIS_FRANKA_GRIPPER = Gripper(
    name="genesis_franka_gripper",
    action=GripperFormat.SIGNED,
    observation=GripperObservationSpec(dim=2),
)
