"""Robot parts to build a `Robot` from, for `compose`.

Each part declares the values that drive it and what it reports, as one controller
drives it. A part that a second controller drives differently is a second part.
`bases`, `arms` and `end_effectors` hold the three kinds of part.
"""

from __future__ import annotations

from manifold.embodiments.parts.arms import GENESIS_FRANKA_ARM
from manifold.embodiments.parts.bases import MOBILE_BASE
from manifold.embodiments.parts.end_effectors import ALLEGRO_HAND, GENESIS_FRANKA_GRIPPER, LEAP_HAND

__all__ = [
    "ALLEGRO_HAND",
    "GENESIS_FRANKA_ARM",
    "GENESIS_FRANKA_GRIPPER",
    "LEAP_HAND",
    "MOBILE_BASE",
]
