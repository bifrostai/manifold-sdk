"""Arms, each as one controller drives it."""

from __future__ import annotations

from manifold.embodiments.parts.arms.agilex import AGILEX_ARM
from manifold.embodiments.parts.arms.arx_x5 import ARX_X5_ARM
from manifold.embodiments.parts.arms.droid import DROID_ARM
from manifold.embodiments.parts.arms.franka_joint import FRANKA_JOINT_ARM
from manifold.embodiments.parts.arms.genesis_franka import GENESIS_FRANKA_ARM
from manifold.embodiments.parts.arms.robosuite_franka import ROBOSUITE_FRANKA_ARM
from manifold.embodiments.parts.arms.widowx import WIDOWX_ARM

__all__ = [
    "AGILEX_ARM",
    "ARX_X5_ARM",
    "DROID_ARM",
    "FRANKA_JOINT_ARM",
    "GENESIS_FRANKA_ARM",
    "ROBOSUITE_FRANKA_ARM",
    "WIDOWX_ARM",
]
