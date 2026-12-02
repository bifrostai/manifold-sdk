"""WidowX arm driven in end-effector deltas.

Each delta is a 3-D position, then a 3-D euler-XYZ rotation. The arm reports its
end-effector pose in the robot base frame, with rotation as a scalar-last quaternion.
"""

from __future__ import annotations

from manifold.core.conventions import Frame, RotationFormat
from manifold.core.embodiment import EEActionSpace, EEObservationSpec
from manifold.core.embodiment.robot import Arm

WIDOWX_ARM = Arm(
    name="widowx_arm",
    action=EEActionSpace(rotation=RotationFormat.EULER_XYZ, delta=True),
    pose=EEObservationSpec(rotation=RotationFormat.QUATERNION, frame=Frame.BASE),
    joints=None,
)
