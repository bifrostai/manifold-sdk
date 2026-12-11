import pytest

import manifold.embodiments.parts as parts
from manifold.core.conventions import Frame, GripperFormat, RotationFormat
from manifold.core.embodiment import (
    BodyActionSpace,
    BodyPart,
    Command,
    CompositeActionSpace,
    EEActionSpace,
    EEObservationSpec,
    EndEffector,
    EndEffectorType,
    GripperObservationSpec,
    JointActionSpace,
    JointObservationSpec,
    Proprioception,
    SignalActionSpace,
    TaskSignal,
)
from manifold.core.embodiment.robot import Arm, Gripper, Robot, compose
from manifold.embodiments.parts import (
    ALLEGRO_HAND,
    ARX_X5_ARM,
    ARX_X5_GRIPPER,
    GENESIS_FRANKA_ARM,
    GENESIS_FRANKA_GRIPPER,
    LEAP_HAND,
    MOBILE_BASE,
    ROBOSUITE_FRANKA_ARM,
    ROBOSUITE_FRANKA_GRIPPER,
)

_ARM = EEActionSpace(rotation=RotationFormat.EULER_XYZ, frame=Frame.WORLD, delta=True)
_ARM_WITH_GRIPPER = _ARM.model_copy(update={"gripper": GripperFormat.SIGNED})
_HAND = JointActionSpace(dof=16, delta=True)
_BASE = BodyActionSpace(
    part=BodyPart.MOBILE_BASE, dof=3, command=Command.ABSOLUTE, frame=Frame.MOUNT
)
_POSE = EEObservationSpec(rotation=RotationFormat.QUATERNION, frame=Frame.WORLD)


def test_a_robot_with_a_hand_reads_its_arm_then_its_hand():
    embodiment = compose(Robot(arm=GENESIS_FRANKA_ARM, end_effector=LEAP_HAND))

    assert embodiment.name == "genesis_franka_arm_leap_hand"
    assert embodiment.action == CompositeActionSpace(groups=(_ARM, _HAND))
    assert embodiment.proprioception == Proprioception(
        ee_pose=_POSE, joint_pos=JointObservationSpec(dof=16)
    )
    assert embodiment.end_effectors == (
        EndEffector(name="0", end_effector_type=EndEffectorType.HAND),
    )


def test_two_alike_arms_with_grippers_make_one_group_of_two_arms():
    robot = Robot(arm=GENESIS_FRANKA_ARM, end_effector=GENESIS_FRANKA_GRIPPER)

    embodiment = compose(robot, robot)

    assert embodiment.name == "2x_genesis_franka_arm_genesis_franka_gripper"
    assert embodiment.action == _ARM_WITH_GRIPPER.model_copy(update={"arm_count": 2})
    assert embodiment.proprioception == Proprioception(
        ee_pose=_POSE.model_copy(update={"gripper": GripperObservationSpec(dim=2), "arm_count": 2})
    )
    assert [end.end_effector_type for end in embodiment.end_effectors or ()] == [
        EndEffectorType.GRIPPER,
        EndEffectorType.GRIPPER,
    ]


def test_a_mobile_robot_moves_its_base_then_its_arm_and_reports_the_base_pose():
    embodiment = compose(
        Robot(arm=GENESIS_FRANKA_ARM, end_effector=GENESIS_FRANKA_GRIPPER, base=MOBILE_BASE)
    )

    assert embodiment.name == "mobile_base_genesis_franka_arm_genesis_franka_gripper"
    assert embodiment.action == CompositeActionSpace(groups=(_BASE, _ARM_WITH_GRIPPER))
    assert embodiment.proprioception == Proprioception(
        ee_pose=_POSE.model_copy(update={"gripper": GripperObservationSpec(dim=2)}),
        base_pose=_POSE,
    )


def test_two_mobile_robots_read_each_base_and_arm_in_turn_and_report_each_base_pose():
    robot = Robot(arm=GENESIS_FRANKA_ARM, end_effector=LEAP_HAND, base=MOBILE_BASE)

    embodiment = compose(robot, robot)

    assert embodiment.name == "2x_mobile_base_genesis_franka_arm_leap_hand"
    assert embodiment.action == CompositeActionSpace(
        groups=(_BASE, _ARM, _HAND, _BASE, _ARM, _HAND)
    )
    assert embodiment.proprioception == Proprioception(
        ee_pose=_POSE.model_copy(update={"arm_count": 2}),
        joint_pos=JointObservationSpec(dof=32, arm_count=2),
        base_pose=_POSE.model_copy(update={"arm_count": 2}),
    )


def test_compose_refuses_robots_of_which_only_some_have_a_mobile_base():
    with pytest.raises(ValueError, match="different arms, grippers, hands or bases"):
        compose(
            Robot(arm=GENESIS_FRANKA_ARM, end_effector=LEAP_HAND, base=MOBILE_BASE),
            Robot(arm=GENESIS_FRANKA_ARM, end_effector=LEAP_HAND),
        )


def test_a_held_arm_takes_no_values_and_still_reports_its_pose():
    embodiment = compose(Robot(arm=GENESIS_FRANKA_ARM.held(), end_effector=ALLEGRO_HAND))

    assert embodiment.name == "genesis_franka_arm_held_allegro_hand"
    assert embodiment.action == _HAND
    assert embodiment.proprioception == Proprioception(
        ee_pose=_POSE, joint_pos=JointObservationSpec(dof=16)
    )


def test_signals_follow_the_robots_values_and_name_the_embodiment():
    strike = TaskSignal(name="strike_ready", threshold=0.5)

    embodiment = compose(Robot(arm=GENESIS_FRANKA_ARM, end_effector=LEAP_HAND), signals=(strike,))

    assert embodiment.name == "genesis_franka_arm_leap_hand_strike_ready"
    assert embodiment.action == CompositeActionSpace(
        groups=(_ARM, _HAND, SignalActionSpace(signals=(strike,)))
    )


def test_robots_of_different_parts_take_different_names():
    genesis = compose(Robot(arm=GENESIS_FRANKA_ARM, end_effector=GENESIS_FRANKA_GRIPPER))
    robosuite = compose(Robot(arm=ROBOSUITE_FRANKA_ARM, end_effector=ROBOSUITE_FRANKA_GRIPPER))

    assert genesis.name != robosuite.name


def test_each_shipped_part_takes_its_constant_in_lower_case_as_its_name():
    named = {constant: getattr(parts, constant).name for constant in parts.__all__}

    assert named == {constant: constant.lower() for constant in parts.__all__}


def test_compose_refuses_no_robots():
    with pytest.raises(ValueError, match="at least one robot"):
        compose()


def test_compose_refuses_robots_that_end_in_different_hands():
    with pytest.raises(ValueError, match="different arms, grippers, hands or bases"):
        compose(
            Robot(arm=GENESIS_FRANKA_ARM, end_effector=LEAP_HAND),
            Robot(arm=GENESIS_FRANKA_ARM, end_effector=ALLEGRO_HAND),
        )


def test_compose_refuses_robots_whose_arms_report_poses_differently():
    other_arm = Arm(
        name="franka_local",
        action=GENESIS_FRANKA_ARM.action,
        pose=_POSE.model_copy(update={"frame": Frame.BASE}),
        joints=None,
    )

    with pytest.raises(ValueError, match="different arms, grippers, hands or bases"):
        compose(
            Robot(arm=GENESIS_FRANKA_ARM, end_effector=LEAP_HAND),
            Robot(arm=other_arm, end_effector=LEAP_HAND),
        )


_JOINT_ARM = Arm(
    name="arm",
    action=JointActionSpace(dof=6),
    pose=None,
    joints=JointObservationSpec(dof=6),
)


def test_two_alike_joint_arms_make_one_group_that_counts_every_joint():
    gripper = Gripper(
        name="gripper", action=GripperFormat.UNSIGNED, observation=GripperFormat.UNSIGNED
    )
    robot = Robot(arm=_JOINT_ARM, end_effector=gripper)

    embodiment = compose(robot, robot)

    assert embodiment.action == JointActionSpace(
        dof=12, gripper=GripperFormat.UNSIGNED, arm_count=2
    )
    assert embodiment.proprioception == Proprioception(
        joint_pos=JointObservationSpec(dof=12, gripper=GripperFormat.UNSIGNED, arm_count=2)
    )


def test_two_arx_x5_arms_drive_and_report_fourteen_absolute_joint_values():
    arx_x5 = Robot(arm=ARX_X5_ARM, end_effector=ARX_X5_GRIPPER)

    embodiment = compose(arx_x5, arx_x5)

    assert embodiment.action == JointActionSpace(
        dof=12, gripper=GripperFormat.UNSIGNED, arm_count=2, delta=False
    )
    assert embodiment.proprioception == Proprioception(
        joint_pos=JointObservationSpec(dof=12, gripper=GripperFormat.UNSIGNED, arm_count=2)
    )


def test_compose_refuses_a_gripper_that_reports_where_its_arm_reports_nothing():
    in_the_pose = Gripper(
        name="gripper", action=GripperFormat.SIGNED, observation=GripperObservationSpec(dim=2)
    )

    with pytest.raises(ValueError, match="reports its state where arm reports nothing"):
        compose(Robot(arm=_JOINT_ARM, end_effector=in_the_pose))


def test_compose_refuses_a_held_arm_that_ends_in_a_gripper():
    with pytest.raises(ValueError, match="held still, so it cannot end in a gripper"):
        compose(Robot(arm=GENESIS_FRANKA_ARM.held(), end_effector=GENESIS_FRANKA_GRIPPER))


def test_compose_refuses_an_arm_that_reports_its_joints_and_ends_in_a_hand():
    with pytest.raises(ValueError, match="cannot end in a hand"):
        compose(Robot(arm=_JOINT_ARM, end_effector=LEAP_HAND))
