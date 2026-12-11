"""What a robot reports about its own state: end-effector pose, joints, base and torso."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from manifold.core.conventions import (
    Frame,
    GripperFormat,
    RotationFormat,
    ee_step_layout,
)
from manifold.core.embodiment.spec import ValueSpec


class GripperObservationSpec(ValueSpec):
    """The gripper finger joint state nested in an end-effector observation.

    One value carries `dim` finger joint positions (qpos) — 2 for a parallel-jaw
    gripper (the two opposing fingers), as robosuite's Franka publishes.

    This is observed gripper *proprioception*: where the fingers actually are.
    It is distinct from the action-side `GripperFormat` (the polarity and range of
    a *commanded* gripper value), and mirrors it structurally: just as the gripper
    is a field of `EEActionSpace`, this is the gripper field of `EEObservationSpec`.

    `encoding` is optional and defaults to None — the long-standing case where the
    value is raw finger qpos with no declared polarity/range, untouched at the seam.
    When a benchmark instead reports the grasp as a single scalar in one of the
    `GripperFormat` ranges (e.g. SIMPLER's `1 - closedness` openness in [0, 1]), it
    declares that encoding here, and `ObservedGripperAdapter` can bridge it to the
    encoding the policy was trained to read. Setting `encoding` does not change
    `expected_length`; it annotates what the `dim` values mean.
    """

    dim: int = Field(default=2, ge=1)
    encoding: GripperFormat | None = None

    def expected_length(self) -> int:
        """Floats in one gripper value: the `dim` finger joint positions."""
        return self.dim


class EEObservationSpec(ValueSpec):
    """The end-effector state the robot reports.

    Each arm contributes, in order: 3 floats for Cartesian position (xyz, meters),
    the rotation (3, 4, or 6 floats per `rotation`), and that arm's finger joint
    positions if `gripper` is set (`gripper.dim` floats, for example 2 for a
    parallel-jaw gripper). A value holds `arm_count` of those groups back to back.

    `arm_count` counts the arms. When `gripper` is set, each arm has a gripper.
    `gripper.dim` counts the fingers on a gripper. Those are three separate numbers,
    and none of them stands in for another. A bimanual robot with parallel-jaw
    grippers therefore reports 2 x 2 = 4 finger values, which come from two grippers
    of two fingers.
    """

    rotation: RotationFormat
    gripper: GripperObservationSpec | None = None
    arm_count: int = Field(default=1, ge=1)
    frame: Frame = Frame.WORLD

    def per_arm_length(self) -> int:
        """Floats one arm contributes: position, rotation, then its gripper's fingers."""
        pose_len = sum(ee_step_layout(self.rotation, None))
        return pose_len + (self.gripper.dim if self.gripper is not None else 0)

    def expected_length(self) -> int:
        """Floats in one EE value: every arm's position, rotation and finger qpos."""
        return self.per_arm_length() * self.arm_count


class JointObservationSpec(ValueSpec):
    """The joint angles the robot reports: `dof` angles across `arm_count` arms.

    The layout matches `JointActionSpace`. Each arm's `dof // arm_count` joints are
    followed by that arm's gripper, if `gripper` is set. The robot reports its state
    in the same layout that it accepts commands in.
    """

    dof: int = Field(ge=1)
    gripper: GripperFormat | None = None
    arm_count: int = Field(default=1, ge=1)

    def per_arm_length(self) -> int:
        """Floats one arm contributes: its joints, then its gripper if set."""
        return self.dof // self.arm_count + (1 if self.gripper else 0)

    def expected_length(self) -> int:
        """Floats in one joint value: every joint, then one gripper per arm if set."""
        return self.dof + (self.arm_count if self.gripper else 0)

    @model_validator(mode="after")
    def _check_dof_divides_across_arms(self) -> JointObservationSpec:
        """Refuse a `dof` that cannot split into `arm_count` equal arms."""
        if self.dof % self.arm_count:
            raise ValueError(f"dof={self.dof} does not divide into {self.arm_count} equal arms")
        return self


class Proprioception(BaseModel):
    """What the robot reports about its own state each step.

    Set `ee_pose`, `joint_pos`, `base_pose`, `torso_pos`, or any combination. All may
    be left unset for a robot that reports no proprioception. `base_pose` is the pose
    of each mobile base, declared as an end-effector pose with no gripper, in the frame
    that it is expressed in. Its `arm_count` counts the bases, whose poses sit back to
    back in the order of the action's base groups. `torso_pos` holds the joints
    between a mobile base and its arms, such as a lift, with no gripper. Each field's
    name is the key that its value travels under in `Observation.state`. Gripper
    finger state, when reported, is nested in the end-effector value
    (`EEObservationSpec.gripper`), mirroring the action side where the gripper is a
    field of `EEActionSpace`.
    """

    model_config = ConfigDict(frozen=True)

    ee_pose: EEObservationSpec | None = None
    joint_pos: JointObservationSpec | None = None
    base_pose: EEObservationSpec | None = None
    torso_pos: JointObservationSpec | None = None

    @classmethod
    def spec_fields(cls) -> tuple[str, ...]:
        """The fields, each holding one spec or None."""
        return tuple(cls.model_fields)

    @classmethod
    def pose_fields(cls) -> tuple[str, ...]:
        """The fields whose spec is a pose, a position then a rotation."""
        return ("ee_pose", "base_pose")

    @model_validator(mode="after")
    def _check_base_has_no_gripper(self) -> Proprioception:
        """Refuse a base pose with a gripper: each base reports a pose only."""
        base = self.base_pose
        if base is not None and base.gripper is not None:
            raise ValueError("base_pose reports a pose for each base, with no gripper")
        return self

    @model_validator(mode="after")
    def _check_torso_is_one_chain(self) -> Proprioception:
        """Refuse a torso with a gripper or more than one arm: it holds joints only."""
        torso = self.torso_pos
        if torso is not None and (torso.gripper is not None or torso.arm_count != 1):
            raise ValueError("torso_pos holds the torso joints only: no gripper, one chain")
        return self

    def first_unmet(self, available: Proprioception) -> str | None:
        """The first component this needs that `available` does not match, or None.

        Used to check that a benchmark publishes the proprioception a policy
        consumes: `self` is what the policy requires, `available` is what is offered.
        The `ee_pose` comparison includes its nested gripper, so a policy that
        needs gripper qpos is unmet against a benchmark whose ee_pose lacks it.
        """
        for name in self.spec_fields():
            needed = getattr(self, name)
            if needed is not None and getattr(available, name) != needed:
                return name
        return None


__all__ = [
    "EEObservationSpec",
    "GripperObservationSpec",
    "JointObservationSpec",
    "Proprioception",
]
