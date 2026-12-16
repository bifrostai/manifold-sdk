"""A robot built from parts, and the embodiment of one or more robots driven together.

A `Robot` is an optional mobile base, an arm, and the gripper or dexterous hand that
ends the arm. `compose` derives an embodiment's action, proprioception, end effectors
and name from its robots, so that a benchmark or a policy describes its robot in its
own code. `manifold.embodiments.parts` holds the parts that the SDK ships.
"""

from __future__ import annotations

from dataclasses import dataclass

from manifold.core.conventions import GripperFormat
from manifold.core.embodiment import (
    ActionGroup,
    ActionSpace,
    BodyActionSpace,
    CompositeActionSpace,
    EEActionSpace,
    EEObservationSpec,
    Embodiment,
    EndEffector,
    EndEffectorType,
    GripperObservationSpec,
    JointActionSpace,
    JointObservationSpec,
    Proprioception,
    SignalActionSpace,
    TaskSignal,
)


@dataclass(frozen=True)
class Base:
    """A mobile base: the values that move it and the pose that it reports."""

    name: str
    action: BodyActionSpace
    pose: EEObservationSpec


@dataclass(frozen=True)
class Arm:
    """An arm: the values that drive it, and its pose and joints, if it reports them.

    `action` drives the arm's end effector or its joints, and is None for an arm that
    the robot holds still. Neither `action`, `pose` nor `joints` has a gripper: the
    gripper that ends the arm adds its own.
    """

    name: str
    action: EEActionSpace | JointActionSpace | None
    pose: EEObservationSpec | None
    joints: JointObservationSpec | None

    def held(self) -> Arm:
        """This arm held still, which reports what it reported and takes no values."""
        return Arm(name=f"{self.name}_held", action=None, pose=self.pose, joints=self.joints)


@dataclass(frozen=True)
class Gripper:
    """A parallel gripper: the value that drives it and how it reports its state.

    A `GripperObservationSpec` reports the fingers inside the arm's pose. A
    `GripperFormat` reports one value after the arm's joints.
    """

    name: str
    action: GripperFormat
    observation: GripperObservationSpec | GripperFormat


@dataclass(frozen=True)
class Hand:
    """A dexterous hand: the joint values that drive it, which it also reports."""

    name: str
    action: JointActionSpace


@dataclass(frozen=True)
class Robot:
    """An arm, the gripper or hand that ends it, and the base that carries it, if any."""

    arm: Arm
    end_effector: Gripper | Hand
    base: Base | None = None

    @property
    def name(self) -> str:
        """The robot's parts, from the base to the end of the arm."""
        parts = (self.base, self.arm, self.end_effector)
        return "_".join(part.name for part in parts if part is not None)

    def action_groups(self) -> tuple[ActionGroup, ...]:
        """The robot's values, in the order that it reads them: base, arm, then hand."""
        groups: list[ActionGroup] = []
        if self.base is not None:
            groups.append(self.base.action)
        if self.arm.action is not None:
            gripper = self.end_effector.action if isinstance(self.end_effector, Gripper) else None
            groups.append(self.arm.action.model_copy(update={"gripper": gripper}))
        if isinstance(self.end_effector, Hand):
            groups.append(self.end_effector.action)
        return tuple(groups)


def compose(*robots: Robot, signals: tuple[TaskSignal, ...] = ()) -> Embodiment:
    """The embodiment of `robots`, driven together in the order given.

    The action is each robot's values in turn, then `signals` for the task. Two or more
    alike arms with grippers and nothing else make one arm group of several arms. The
    proprioception reports each arm's pose and joints, then each hand's joints, and
    each base's pose. The end effectors are named by position, from "0". The name joins the robots'
    names with `_and_`, or prefixes one name with the count when the robots are alike,
    and then adds the signals' names. A robot's name joins its parts' names, so robots
    of different parts have different names.

    Raises:
        ValueError: If no robot is given, if the robots report from different arms,
            grippers, hands or bases, if a gripper reports its state where its arm reports
            nothing, if a held arm ends in a gripper, or if an arm that reports its
            joints ends in a hand.
    """
    if not robots:
        raise ValueError("compose needs at least one robot")
    first = robots[0]
    if any(_reports(robot) != _reports(first) for robot in robots):
        raise ValueError("the robots report from different arms, grippers, hands or bases")
    if isinstance(first.end_effector, Gripper) and not _can_report(first.arm, first.end_effector):
        raise ValueError(
            f"{first.end_effector.name} reports its state where {first.arm.name} reports nothing"
        )
    if isinstance(first.end_effector, Gripper) and first.arm.action is None:
        # The gripper's value sits in the arm's group, which a held arm does not have.
        raise ValueError(f"{first.arm.name} is held still, so it cannot end in a gripper")
    if isinstance(first.end_effector, Hand) and first.arm.joints is not None:
        raise ValueError(f"{first.arm.name} reports its joints, so it cannot end in a hand")
    return Embodiment(
        name=_name(robots, signals),
        action=_action(robots, signals),
        proprioception=_proprioception(robots),
        end_effectors=tuple(
            EndEffector(name=str(position), end_effector_type=_end_effector_type(robot))
            for position, robot in enumerate(robots)
        ),
    )


def _reports(
    robot: Robot,
) -> tuple[EEObservationSpec | None, JointObservationSpec | None, Gripper | Hand, Base | None]:
    return robot.arm.pose, robot.arm.joints, robot.end_effector, robot.base


def _can_report(arm: Arm, gripper: Gripper) -> bool:
    if isinstance(gripper.observation, GripperObservationSpec):
        return arm.pose is not None
    return arm.joints is not None


def _name(robots: tuple[Robot, ...], signals: tuple[TaskSignal, ...]) -> str:
    names = [robot.name for robot in robots]
    if len(names) == 1:
        robots_name = names[0]
    elif len(set(names)) == 1:
        robots_name = f"{len(names)}x_{names[0]}"
    else:
        robots_name = "_and_".join(names)
    return "_".join([robots_name, *(signal.name for signal in signals)])


def _action(robots: tuple[Robot, ...], signals: tuple[TaskSignal, ...]) -> ActionSpace:
    groups = tuple(group for robot in robots for group in robot.action_groups())
    if not signals and _are_alike_arms(groups):
        return _arms(groups)
    if signals:
        groups = (*groups, SignalActionSpace(signals=signals))
    only = groups[0]
    if len(groups) == 1 and isinstance(only, EEActionSpace | JointActionSpace):
        return only
    return CompositeActionSpace(groups=groups)


def _are_alike_arms(groups: tuple[ActionGroup, ...]) -> bool:
    first = groups[0]
    is_arm = isinstance(first, EEActionSpace | JointActionSpace)
    return is_arm and all(group == first for group in groups)


def _arms(groups: tuple[ActionGroup, ...]) -> EEActionSpace | JointActionSpace:
    """One group for alike arms. A joint group counts the joints of every arm."""
    first = groups[0]
    count = len(groups)
    if isinstance(first, JointActionSpace):
        return first.model_copy(update={"dof": first.dof * count, "arm_count": count})
    assert isinstance(first, EEActionSpace)
    return first.model_copy(update={"arm_count": count})


def _proprioception(robots: tuple[Robot, ...]) -> Proprioception:
    first = robots[0]
    count = len(robots)
    observation = (
        first.end_effector.observation if isinstance(first.end_effector, Gripper) else None
    )
    fingers = observation if isinstance(observation, GripperObservationSpec) else None
    gripper_value = observation if isinstance(observation, GripperFormat) else None
    pose = first.arm.pose
    return Proprioception(
        ee_pose=(
            pose.model_copy(update={"gripper": fingers, "arm_count": count})
            if pose is not None
            else None
        ),
        joint_pos=_joints(robots, gripper_value),
        base_pose=(
            first.base.pose.model_copy(update={"arm_count": count})
            if first.base is not None
            else None
        ),
    )


def _joints(
    robots: tuple[Robot, ...], gripper: GripperFormat | None
) -> JointObservationSpec | None:
    """The joints that the robots report: each arm's with its gripper, or each hand's."""
    first = robots[0]
    count = len(robots)
    joints = first.arm.joints
    if joints is not None:
        return joints.model_copy(
            update={"dof": joints.dof * count, "gripper": gripper, "arm_count": count}
        )
    if isinstance(first.end_effector, Hand):
        return JointObservationSpec(dof=first.end_effector.action.dof * count, arm_count=count)
    return None


def _end_effector_type(robot: Robot) -> EndEffectorType:
    return (
        EndEffectorType.GRIPPER if isinstance(robot.end_effector, Gripper) else EndEffectorType.HAND
    )
