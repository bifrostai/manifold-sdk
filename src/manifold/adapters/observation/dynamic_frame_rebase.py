"""Rebase a reported end-effector pose into another frame using a runtime base pose.

The static `FrameRebaseAdapter` applies a *constant* change of basis baked into the
adapter at construction. This adapter instead reads the transform at runtime from a
named state channel on each observation — the robot's `base_pose` for the current
step — and rebases the `ee_pose` from the world frame into the base frame by the
homogeneous transform ``ee_in_base = inv(base_pose) @ ee_pose``.

This reproduces the SIMPLER/GR00T-Bridge runner's `_ee_pose` math exactly: the
runner reads the world-frame TCP pose and the world-frame robot base pose off the
unwrapped env and composes ``inv(base_pose) @ ee_pose`` before publishing. Here that
same math is moved to the seam: the runner publishes the world-frame `ee_pose` plus
the `base_pose` on a side channel, and this adapter performs the rebase, transforming
both position and rotation. The rotation is decoded to a matrix (via `lib.rotation`),
rotated by the base orientation's inverse, and re-encoded in the `ee_pose`'s current
rotation format; position is the translated, rotated offset. Each arm's gripper
slot, and every other channel, pass through untouched.

The base pose is read from `base_pose_channel` (default ``"base_pose"``). When that
channel is a proprioception field declared as a base pose, the declared spec
decides its form: the value is decoded in the declared rotation format, a value of any
other length is an error, and the adapter applies only when the declared base frame
is `source_frame`. Any other channel has no declared form, so its value may be
either a flat 16-element row-major 4x4 homogeneous matrix, or a 7-element
``[x, y, z, qx, qy, qz, qw]`` position+quaternion (scalar-last, matching the SDK's
QUATERNION convention). Because the rebase is a rigid transform, the rotation
re-encoding loses nothing, so it is declared lossless.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel
from scipy.spatial.transform import Rotation

from manifold.core.adapter import ObservationAdapter
from manifold.core.conventions import Frame, ee_step_layout
from manifold.core.embodiment import EEObservationSpec
from manifold.core.observation_space import ObservationSpace
from manifold.core.values import Observation
from manifold.lib.rotation import from_matrix, to_matrix


def _homogeneous(value: Any, spec: EEObservationSpec | None = None) -> np.ndarray:
    """Coerce a base-pose channel value to a 4x4 homogeneous matrix.

    With a declared `spec`, the value is its position then its rotation. Without
    one, accepts a 16-element row-major 4x4 flat array (or a (4, 4) array), or a
    7-element ``[x, y, z, qx, qy, qz, qw]`` position+quaternion (scalar-last).
    """
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if spec is not None:
        if array.size != spec.expected_length():
            raise ValueError(
                f"base_pose is declared as {spec.expected_length()} floats "
                f"({spec.rotation} rotation), got {array.size}"
            )
        pos_len, rot_len, _ = ee_step_layout(spec.rotation, None)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = to_matrix(array[pos_len : pos_len + rot_len].tolist(), spec.rotation)
        matrix[:3, 3] = array[:pos_len]
        return matrix
    if array.size == 16:
        return array.reshape(4, 4)
    if array.size == 7:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = Rotation.from_quat(array[3:7]).as_matrix()
        matrix[:3, 3] = array[:3]
        return matrix
    raise ValueError(
        f"base pose must be a 4x4 (16) matrix or a 7-element pos+quat, got length {array.size}"
    )


class DynamicFrameRebaseAdapter(ObservationAdapter):
    """Rebase the `ee_pose` from `source_frame` to `target_frame` via a runtime base pose."""

    from_spec: ClassVar[type[BaseModel]] = ObservationSpace
    to_spec: ClassVar[type[BaseModel]] = ObservationSpace
    lossless: ClassVar[bool] = True

    def __init__(
        self,
        source_frame: Frame,
        target_frame: Frame,
        *,
        base_pose_channel: str = "base_pose",
    ) -> None:
        self.source_frame = source_frame
        self.target_frame = target_frame
        self.base_pose_channel = base_pose_channel

    def applies(self, source: BaseModel) -> bool:
        """True when the reported pose, and a declared base pose, are in `source_frame`."""
        if not isinstance(source, ObservationSpace):
            return False
        ee_pose = source.proprioception.ee_pose
        base_pose = self._declared_base(source)
        return (
            ee_pose is not None
            and ee_pose.frame == self.source_frame
            and (base_pose is None or base_pose.frame == self.source_frame)
        )

    def _declared_base(self, source: ObservationSpace) -> EEObservationSpec | None:
        """The declared spec of the channel that this reads, if it is a declared base pose."""
        spec = getattr(source.proprioception, self.base_pose_channel, None)
        return spec if isinstance(spec, EEObservationSpec) else None

    def produce(self, source: BaseModel) -> ObservationSpace:
        """The same spec with its `ee_pose` frame set to the target frame."""
        spec = self._spec(source)
        ee_pose = spec.proprioception.ee_pose
        if ee_pose is None:
            raise TypeError("DynamicFrameRebaseAdapter needs a proprioception with an ee_pose")
        new_proprio = spec.proprioception.model_copy(
            update={"ee_pose": ee_pose.model_copy(update={"frame": self.target_frame})}
        )
        return spec.with_proprioception(new_proprio)

    def adapt(self, observation: Any, *, source: BaseModel) -> Observation:
        """Rebase the `ee_pose` by ``inv(base_pose) @ ee_pose``; other channels pass through."""
        spec = self._spec(source)
        ee_pose = spec.proprioception.ee_pose
        if ee_pose is None:
            raise TypeError("DynamicFrameRebaseAdapter needs a proprioception with an ee_pose")
        if self.base_pose_channel not in observation.state:
            raise KeyError(
                f"DynamicFrameRebaseAdapter needs a {self.base_pose_channel!r} state channel"
            )
        bases = self._bases(observation.state[self.base_pose_channel], self._declared_base(spec))
        if len(bases) not in (1, ee_pose.arm_count):
            raise ValueError(
                f"{len(bases)} base poses cannot rebase {ee_pose.arm_count} arms: give one "
                "base, or one for each arm"
            )

        values = [float(v) for v in observation.state["ee_pose"]]
        # The loop below reads exactly `arm_count` arms. If the value is longer than
        # the spec declares, the extra arms would be dropped without any error, so
        # check the length first and raise.
        ee_pose.validate_value(values)
        pos_len, rot_len, _ = ee_step_layout(ee_pose.rotation, None)
        # The layout repeats one arm's values. If the whole value were treated as a
        # single arm, only arm 0 would be transformed, and the other arms would pass
        # through untouched. The two arms of the robot would then disagree.
        per_arm = ee_pose.per_arm_length()
        # A single base pose places every arm, as the base of a robot with two arms
        # does. With a base for each arm, each arm is rebased against its own robot's.
        reencoded: list[float] = []
        for arm in range(ee_pose.arm_count):
            inverse_base = np.linalg.inv(bases[arm if len(bases) > 1 else 0])
            arm_values = values[arm * per_arm : (arm + 1) * per_arm]
            ee = np.eye(4, dtype=np.float64)
            ee[:3, :3] = to_matrix(arm_values[pos_len : pos_len + rot_len], ee_pose.rotation)
            ee[:3, 3] = np.asarray(arm_values[:pos_len], dtype=np.float64)

            ee_in_target = inverse_base @ ee
            reencoded += (
                ee_in_target[:3, 3].tolist()
                + from_matrix(ee_in_target[:3, :3], ee_pose.rotation)
                + arm_values[pos_len + rot_len :]
            )

        # Pass through every other state channel (including the base pose channel
        # itself) unchanged; only ee_pose is rebased.
        state = {**observation.state, "ee_pose": np.asarray(reencoded, dtype=np.float32)}
        return replace(observation, state=state)

    @staticmethod
    def _bases(value: Any, spec: EEObservationSpec | None) -> list[np.ndarray]:
        """Each base's pose as a 4x4 matrix, in the order of the declared bases."""
        if spec is None or spec.arm_count == 1:
            return [_homogeneous(value, spec)]
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        if array.size != spec.expected_length():
            raise ValueError(
                f"base_pose is declared as {spec.expected_length()} floats "
                f"({spec.arm_count} bases), got {array.size}"
            )
        one = spec.model_copy(update={"arm_count": 1})
        per_base = one.expected_length()
        return [
            _homogeneous(array[index * per_base : (index + 1) * per_base], one)
            for index in range(spec.arm_count)
        ]

    @staticmethod
    def _spec(source: BaseModel) -> ObservationSpace:
        if not isinstance(source, ObservationSpace):
            raise TypeError("DynamicFrameRebaseAdapter transforms an ObservationSpace source only")
        return source


__all__ = ["DynamicFrameRebaseAdapter"]
