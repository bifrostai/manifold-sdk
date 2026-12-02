"""A mobile base."""

from __future__ import annotations

from manifold.core.conventions import Frame, RotationFormat
from manifold.core.embodiment import BodyActionSpace, BodyPart, Command, EEObservationSpec
from manifold.core.embodiment.robot import Base

# A base that moves to an absolute target in its mount frame, forward, sideways and in
# yaw. A zero target puts the base on the point where the robot is mounted in the
# scene. It reports its pose in the world frame.
MOBILE_BASE = Base(
    name="mobile_base",
    action=BodyActionSpace(
        part=BodyPart.MOBILE_BASE, dof=3, command=Command.ABSOLUTE, frame=Frame.MOUNT
    ),
    pose=EEObservationSpec(rotation=RotationFormat.QUATERNION, frame=Frame.WORLD),
)
