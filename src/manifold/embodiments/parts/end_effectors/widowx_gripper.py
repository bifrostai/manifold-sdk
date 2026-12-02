"""The WidowX gripper: a signed value, with its closedness nested in the ee_pose."""

from __future__ import annotations

from manifold.core.conventions import GripperFormat
from manifold.core.embodiment import GripperObservationSpec
from manifold.core.embodiment.robot import Gripper

WIDOWX_GRIPPER = Gripper(
    name="widowx_gripper",
    action=GripperFormat.SIGNED,
    observation=GripperObservationSpec(dim=1),
)
