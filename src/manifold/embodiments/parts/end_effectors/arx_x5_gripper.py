"""The parallel gripper on each ARX X5 arm.

The gripper value is an opening fraction for both the command and the observation:
1 is fully open and 0 is fully closed, continuous in between, so it is UNSIGNED on both
sides.
"""

from __future__ import annotations

from manifold.core.conventions import GripperFormat
from manifold.core.embodiment.robot import Gripper

ARX_X5_GRIPPER = Gripper(
    name="arx_x5_gripper",
    action=GripperFormat.UNSIGNED,
    observation=GripperFormat.UNSIGNED,
)
