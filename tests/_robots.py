"""The robots that the tests pair with, under the names that registered versions use.

Each robot that parts describe is composed from them. RoboCasa's PandaOmron and
DexBench's RBY1 are written out, because their simulators fix layouts that parts cannot
express.
"""

from __future__ import annotations

from manifold.core.conventions import Frame, GripperFormat, RotationFormat
from manifold.core.embodiment import (
    BodyActionSpace,
    BodyPart,
    Command,
    CompositeActionSpace,
    EEActionSpace,
    EEObservationSpec,
    Embodiment,
    EndEffector,
    EndEffectorType,
    GripperObservationSpec,
    JointActionSpace,
    JointObservationSpec,
    ModeCut,
    Proprioception,
)
from manifold.core.embodiment.robot import Robot, compose
from manifold.core.names import EmbodimentName
from manifold.embodiments.parts import (
    AGILEX_ARM,
    AGILEX_GRIPPER,
    DROID_ARM,
    FRANKA_JOINT_ARM,
    FRANKA_JOINT_GRIPPER,
    ROBOSUITE_FRANKA_ARM,
    ROBOSUITE_FRANKA_GRIPPER,
    ROBOTIQ_GRIPPER,
    WIDOWX_ARM,
    WIDOWX_GRIPPER,
)


def _registered(embodiment: Embodiment, name: EmbodimentName) -> Embodiment:
    """`embodiment` under the name that registered versions of it use."""
    return embodiment.model_copy(update={"name": name})


FRANKA_EE_DELTA = _registered(
    compose(Robot(arm=ROBOSUITE_FRANKA_ARM, end_effector=ROBOSUITE_FRANKA_GRIPPER)),
    EmbodimentName.FRANKA_EE_DELTA,
)
FRANKA_JOINT_ABSOLUTE = _registered(
    compose(Robot(arm=FRANKA_JOINT_ARM, end_effector=FRANKA_JOINT_GRIPPER)),
    EmbodimentName.FRANKA_JOINT_ABSOLUTE,
)
DROID_JOINT_ABSOLUTE = _registered(
    compose(Robot(arm=DROID_ARM, end_effector=ROBOTIQ_GRIPPER)),
    EmbodimentName.DROID_JOINT_ABSOLUTE,
)
WIDOWX_EE_DELTA = _registered(
    compose(Robot(arm=WIDOWX_ARM, end_effector=WIDOWX_GRIPPER)),
    EmbodimentName.WIDOWX_EE_DELTA,
)
_AGILEX = Robot(arm=AGILEX_ARM, end_effector=AGILEX_GRIPPER)
ALOHA_AGILEX_JOINT_ABSOLUTE = _registered(
    compose(_AGILEX, _AGILEX), EmbodimentName.ALOHA_AGILEX_JOINT_ABSOLUTE
)

# Mobile Franka (PandaOmron) driven as a whole body: arm, base, torso and mode.
#
# A Franka Panda arm on an Omron holonomic base with a torso lift, under robosuite's
# HybridMobileBase controller. An action is 12 floats, read in this order:
#
#     [ arm: EE pos delta (3) | EE rot delta (3, axis-angle) | gripper (1)
#       | base: velocity forward, side, yaw (3) | torso: lift delta (1) | mode (1) ]
#
# The mode slot sets what the arm's delta is added to: its previous target when
# high, its measured pose when low. RoboCasa365's gym wrapper cuts it at 0.5.
#
# The robot reports the base-relative EE pose with its two finger joints, the arm
# joints, the base pose in the world and the torso lift. The env reports both
# orientations as scalar-last (x, y, z, w) quaternions (robot0_base_to_eef_quat,
# robot0_base_quat); per ADR 0001, decision 7, the pairing pipeline re-encodes them
# for a policy that reads another form.
PANDA_OMRON_WHOLE_BODY = Embodiment(
    name=EmbodimentName.PANDA_OMRON_WHOLE_BODY,
    action=CompositeActionSpace(
        groups=(
            # robosuite's PandaGripper closes at +1 and opens at -1.
            EEActionSpace(
                rotation=RotationFormat.AXIS_ANGLE,
                gripper=GripperFormat.SIGNED_OPEN_LOW,
                frame=Frame.BASE,
                delta=True,
            ),
            BodyActionSpace(
                part=BodyPart.MOBILE_BASE,
                dof=3,
                command=Command.VELOCITY,
                frame=Frame.BASE,
            ),
            BodyActionSpace(part=BodyPart.TORSO, dof=1, command=Command.DELTA),
        ),
        mode_slot=ModeCut.BINARY_0_5,
    ),
    proprioception=Proprioception(
        ee_pose=EEObservationSpec(
            rotation=RotationFormat.QUATERNION,
            gripper=GripperObservationSpec(dim=2),
            frame=Frame.BASE,
        ),
        joint_pos=JointObservationSpec(dof=7),
        base_pose=EEObservationSpec(rotation=RotationFormat.QUATERNION, frame=Frame.WORLD),
        torso_pos=JointObservationSpec(dof=1),
    ),
    end_effectors=(EndEffector(name="0", end_effector_type=EndEffectorType.GRIPPER),),
)

# Rainbow Robotics RB-Y1 with two Wuji2 hands, in absolute joint targets.
#
# A bimanual mobile humanoid: two 7-joint arms, a 2-joint neck, a 6-joint torso, and a
# 20-joint Wuji2 hand on each arm. An action and the reported state both list 62 joint
# positions in radians: the left arm, the right arm, the neck, the 40 hand joints, then
# the torso. The wheels of the mobile base are not in the vector.
#
# The hands are joints, not grippers, so no `GripperFormat` applies. `arm_count` stays 1
# because the arms, neck, hands and torso do not split into equal arms, so the vector
# is a single block of 62 joints.
#
# The targets are absolute: the vector is the joint positions that the controller drives
# to, not increments, so no `Frame` applies to the action.
RBY1_WUJI2_JOINT_ABSOLUTE = Embodiment(
    name=EmbodimentName.RBY1_WUJI2_JOINT_ABSOLUTE,
    action=JointActionSpace(dof=62, gripper=None, arm_count=1, delta=False),
    proprioception=Proprioception(
        joint_pos=JointObservationSpec(dof=62, gripper=None, arm_count=1),
    ),
    end_effectors=(
        EndEffector(name="left", end_effector_type=EndEffectorType.HAND),
        EndEffector(name="right", end_effector_type=EndEffectorType.HAND),
    ),
)

ALL = (
    ALOHA_AGILEX_JOINT_ABSOLUTE,
    DROID_JOINT_ABSOLUTE,
    FRANKA_EE_DELTA,
    FRANKA_JOINT_ABSOLUTE,
    PANDA_OMRON_WHOLE_BODY,
    RBY1_WUJI2_JOINT_ABSOLUTE,
    WIDOWX_EE_DELTA,
)
