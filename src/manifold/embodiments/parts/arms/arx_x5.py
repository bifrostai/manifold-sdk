"""One arm of the two-armed ARX X5, six joints in absolute joint targets.

The targets are the joint positions the controller drives to, not increments. Two of
these arms with a gripper on each compose to the ALOHA layout: the left arm's 6 joint
angles, the left gripper, the right arm's 6 joint angles, the right gripper.
"""

from __future__ import annotations

from manifold.core.embodiment import JointActionSpace, JointObservationSpec
from manifold.core.embodiment.robot import Arm

ARX_X5_ARM = Arm(
    name="arx_x5_arm",
    action=JointActionSpace(dof=6, delta=False),
    pose=None,
    joints=JointObservationSpec(dof=6),
)
