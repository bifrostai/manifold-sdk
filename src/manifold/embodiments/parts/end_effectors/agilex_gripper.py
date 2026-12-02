"""The parallel gripper on each ALOHA AgileX arm.

The gripper value is the opening fraction RoboTwin uses for both the command and the
observation: 1 is fully open and 0 is fully closed, continuous in between, so it is
UNSIGNED on both sides.
"""

from __future__ import annotations

from manifold.core.conventions import GripperFormat
from manifold.core.embodiment.robot import Gripper

AGILEX_GRIPPER = Gripper(
    name="agilex_gripper",
    action=GripperFormat.UNSIGNED,
    observation=GripperFormat.UNSIGNED,
)
