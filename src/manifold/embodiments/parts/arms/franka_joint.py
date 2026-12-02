"""Franka Panda driven in absolute joint targets (joint-space control mode).

The action is 7 joint-angle targets. The values are absolute, not deltas. The arm
reports both its 7 joint angles and its end-effector pose as proprioception.

Why both proprio channels: a joint-space policy checkpoint is conditioned on
`observation/joint_position` (7) + `observation/gripper_position` (1), not the
end-effector pose — so the benchmark must publish joint-angle proprio or a
joint-space policy cannot pair. We keep `ee_pose` too: the runtime already has
the EE pose on hand, so it is published too, which lets an EE-space policy pair
against the same benchmark.
"""

from __future__ import annotations

from manifold.core.conventions import Frame, RotationFormat
from manifold.core.embodiment import EEObservationSpec, JointActionSpace, JointObservationSpec
from manifold.core.embodiment.robot import Arm

FRANKA_JOINT_ARM = Arm(
    name="franka_joint_arm",
    action=JointActionSpace(dof=7, delta=False),
    # The runner sources the EE pose in the robot base_link frame (not the fixed
    # world/table frame). Declare ``Frame.BASE`` so the published contract matches
    # the data actually sent: an EE-space policy must declare ``Frame.BASE`` to
    # pair, and a WORLD-frame policy is correctly rejected by ``first_unmet``
    # rather than silently fed base-frame values.
    pose=EEObservationSpec(rotation=RotationFormat.AXIS_ANGLE, frame=Frame.BASE),
    joints=JointObservationSpec(dof=7),
)
