"""Franka Panda driven in end-effector deltas in the world frame.

Each delta is a position, then an XYZ Euler rotation, which the controller adds to the
end effector's world pose. The arm reports its pose in the world frame.
"""

from __future__ import annotations

from manifold.core.conventions import Frame, RotationFormat
from manifold.core.embodiment import EEActionSpace, EEObservationSpec
from manifold.core.embodiment.robot import Arm

GENESIS_FRANKA_ARM = Arm(
    name="genesis_franka_arm",
    action=EEActionSpace(rotation=RotationFormat.EULER_XYZ, frame=Frame.WORLD, delta=True),
    pose=EEObservationSpec(rotation=RotationFormat.QUATERNION, frame=Frame.WORLD),
    joints=None,
)
