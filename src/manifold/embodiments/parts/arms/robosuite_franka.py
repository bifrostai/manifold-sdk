"""Franka Panda driven in end-effector deltas, as robosuite runs it for LIBERO.

Each delta is a 3-D position, then a 3-D axis-angle rotation, under robosuite's
operational-space control.
"""

from __future__ import annotations

from manifold.core.conventions import RotationFormat
from manifold.core.embodiment import EEActionSpace, EEObservationSpec
from manifold.core.embodiment.robot import Arm

ROBOSUITE_FRANKA_ARM = Arm(
    name="robosuite_franka_arm",
    action=EEActionSpace(rotation=RotationFormat.AXIS_ANGLE, delta=True),
    # The env's TRUE native ee_pose: robosuite/LIBERO reports the end-effector
    # orientation as a scalar-last (x, y, z, w) QUATERNION, not axis-angle — so
    # the embodiment declares QUATERNION here (ADR-0001, decision 7: the embodiment records
    # the env's native form, and the pairing pipeline bridges it to whatever the
    # policy consumes).
    pose=EEObservationSpec(rotation=RotationFormat.QUATERNION),
    joints=None,
)
