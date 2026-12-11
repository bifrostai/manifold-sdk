"""DROID (Franka Panda + Robotiq 2F-85) in absolute joint targets.

The DROID assembly as RoboLab's `robolab/robots/README.md` describes it: a Franka
Panda arm with a Robotiq 2F-85 gripper, tagged `benchmark-default`, with high PD
gains and gravity disabled on the arm. That README lists DROID and a stock Franka
Panda as *separate* robots — the stock entry keeps the factory finger gripper and
reports "EE frame pose and finger joint positions", which is what the robosuite Franka
parts model — so these are their own parts rather than a reuse of either Franka's.

The README gives DROID three action configs, and this models the first, which the
suite's standard registration binds (`registrations/droid/`, jointpos):

    DroidJointPositionActionCfg   7 arm joint targets + binary gripper       8
    DroidIKActionCfg              absolute EE pose (x, y, z, qw, qx, qy, qz)  8
    DroidRelIKActionCfg           relative EE pose (dx, dy, dz, d-euler)      7

The targets are absolute, not deltas: `JointPositionActionCfg(use_default_offset=False)`
commands the angle itself, and the config's own docstring reads "Joint-space arm +
gripper actions; no Cartesian frame" — so no `Frame` applies to the action.

`ee_pose` carries the rotated control frame (`eef_*`), not the gripper mount flange
(`ee_*`). RoboLab publishes both, and at the pinned commit they are co-located —
observed identical to four decimals — differing only in orientation, so the choice
is a rotation convention rather than a position one. `eef_frame` is the one upstream
treats as canonical (its own IK demo converts `eef_frame` targets into `base_link`
actions), and it is declared on the robot config rather than per task, so every task
in the suite reports it.

Two conventions the runner reconciles rather than this declaration:

The README fixes quaternion order globally — "Quaternions are `(w, x, y, z)`" —
while `RotationFormat.QUATERNION` is scalar-last `(x, y, z, w)`. The runner reorders
before the value goes on the wire, as the SIMPLER and Arena runners do for the same
Isaac convention, so the declaration stays scalar-last and matches the wire. A
scalar-first `RotationFormat` variant is rejected: the wire carries one order,
converted at the edge.

`Frame.WORLD` because that is what the pinned commit reports: `eef_pos` subtracts
`env_origins` from a world position and `eef_quat` is `target_quat_w` outright, so
the pose is the environment's own world frame, not the robot root. Upstream has
since moved `ee_pos`/`ee_quat` to the robot-root frame, which would be `Frame.BASE`.
A policy requiring base-frame values pairs
through `FrameRebaseAdapter`; one fed base-frame values under a WORLD label would
fail silently, which is why the frame is named from the code rather than assumed.
"""

from __future__ import annotations

from manifold.core.conventions import Frame, RotationFormat
from manifold.core.embodiment import EEObservationSpec, JointActionSpace, JointObservationSpec
from manifold.core.embodiment.robot import Arm

DROID_ARM = Arm(
    name="droid_arm",
    action=JointActionSpace(dof=7, delta=False),
    pose=EEObservationSpec(rotation=RotationFormat.QUATERNION, frame=Frame.WORLD),
    joints=JointObservationSpec(dof=7),
)
