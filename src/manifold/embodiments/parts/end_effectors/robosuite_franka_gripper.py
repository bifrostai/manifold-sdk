"""The Franka Panda gripper as robosuite drives it for LIBERO.

The gripper value is signed and opens on the LOW value: the lerobot LIBERO env opens
the gripper at -1 and closes it at +1, so the convention is SIGNED_OPEN_LOW (not the
high-opens SIGNED).
"""

from __future__ import annotations

from manifold.core.conventions import GripperFormat
from manifold.core.embodiment import GripperObservationSpec
from manifold.core.embodiment.robot import Gripper

# robosuite's parallel-jaw Franka reports both finger joint positions, nested in the
# EE value (mirroring the gripper field on the action side).
ROBOSUITE_FRANKA_GRIPPER = Gripper(
    name="robosuite_franka_gripper",
    action=GripperFormat.SIGNED_OPEN_LOW,
    observation=GripperObservationSpec(dim=2),
)
