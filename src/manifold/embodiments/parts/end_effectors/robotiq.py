"""The Robotiq 2F-85 gripper of the DROID assembly, as RoboLab drives it.

The gripper is BINARY_OPEN_LOW, the README's convention for every binary gripper
RoboLab ships: "a scalar per gripper, `> 0.5` closes, `<= 0.5` opens".

Proprioception is the 7 arm joint angles and one gripper scalar (clipped to [0, 1],
with Gaussian observation noise). Note the polarity: the README calls this a gripper
*open* fraction, but `gripper_pos` is `finger_joint / (pi / 4)` where the open
command is `finger_joint = 0.0` and the close command is `pi / 4`, and its own
docstring reads "Returns gripper position as 0 for open and 1 for closed". The code
governs, so it is declared UNSIGNED_OPEN_LOW.
"""

from __future__ import annotations

from manifold.core.conventions import GripperFormat
from manifold.core.embodiment.robot import Gripper

ROBOTIQ_GRIPPER = Gripper(
    name="robotiq_gripper",
    action=GripperFormat.BINARY_OPEN_LOW,
    observation=GripperFormat.UNSIGNED_OPEN_LOW,
)
