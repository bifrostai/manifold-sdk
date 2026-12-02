"""The Franka Panda gripper as the joint-space Franka drives it: a binary command.

The joint-proprio gripper is a single scalar in [0, 1] (0 = open, 1 = closed),
declared `UNSIGNED_OPEN_LOW` to model that range and polarity.
"""

from __future__ import annotations

from manifold.core.conventions import GripperFormat
from manifold.core.embodiment.robot import Gripper

FRANKA_JOINT_GRIPPER = Gripper(
    name="franka_joint_gripper",
    action=GripperFormat.BINARY,
    observation=GripperFormat.UNSIGNED_OPEN_LOW,
)
