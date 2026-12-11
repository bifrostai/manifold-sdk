"""Robot parts to build a `Robot` from, for `compose`.

Each part declares the values that drive it and what it reports, as one controller
drives it. A part that a second controller drives differently is a second part, such
as the Franka arm of robosuite and the Franka arm driven in joint angles. `bases`,
`arms` and `end_effectors` hold the three kinds of part.
"""

from __future__ import annotations

from manifold.embodiments.parts.arms import (
    AGILEX_ARM,
    ARX_X5_ARM,
    DROID_ARM,
    FRANKA_JOINT_ARM,
    GENESIS_FRANKA_ARM,
    ROBOSUITE_FRANKA_ARM,
    WIDOWX_ARM,
)
from manifold.embodiments.parts.bases import MOBILE_BASE
from manifold.embodiments.parts.end_effectors import (
    AGILEX_GRIPPER,
    ALLEGRO_HAND,
    ARX_X5_GRIPPER,
    FRANKA_JOINT_GRIPPER,
    GENESIS_FRANKA_GRIPPER,
    LEAP_HAND,
    ROBOSUITE_FRANKA_GRIPPER,
    ROBOTIQ_GRIPPER,
    WIDOWX_GRIPPER,
)

__all__ = [
    "AGILEX_ARM",
    "AGILEX_GRIPPER",
    "ALLEGRO_HAND",
    "ARX_X5_ARM",
    "ARX_X5_GRIPPER",
    "DROID_ARM",
    "FRANKA_JOINT_ARM",
    "FRANKA_JOINT_GRIPPER",
    "GENESIS_FRANKA_ARM",
    "GENESIS_FRANKA_GRIPPER",
    "LEAP_HAND",
    "MOBILE_BASE",
    "ROBOSUITE_FRANKA_ARM",
    "ROBOSUITE_FRANKA_GRIPPER",
    "ROBOTIQ_GRIPPER",
    "WIDOWX_ARM",
    "WIDOWX_GRIPPER",
]
