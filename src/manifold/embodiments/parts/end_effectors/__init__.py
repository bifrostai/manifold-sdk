"""What ends an arm: grippers and dexterous hands."""

from __future__ import annotations

from manifold.embodiments.parts.end_effectors.agilex_gripper import AGILEX_GRIPPER
from manifold.embodiments.parts.end_effectors.allegro import ALLEGRO_HAND
from manifold.embodiments.parts.end_effectors.franka_joint_gripper import FRANKA_JOINT_GRIPPER
from manifold.embodiments.parts.end_effectors.genesis_franka_gripper import GENESIS_FRANKA_GRIPPER
from manifold.embodiments.parts.end_effectors.leap import LEAP_HAND
from manifold.embodiments.parts.end_effectors.robosuite_franka_gripper import (
    ROBOSUITE_FRANKA_GRIPPER,
)
from manifold.embodiments.parts.end_effectors.robotiq import ROBOTIQ_GRIPPER
from manifold.embodiments.parts.end_effectors.widowx_gripper import WIDOWX_GRIPPER

__all__ = [
    "AGILEX_GRIPPER",
    "ALLEGRO_HAND",
    "FRANKA_JOINT_GRIPPER",
    "GENESIS_FRANKA_GRIPPER",
    "LEAP_HAND",
    "ROBOSUITE_FRANKA_GRIPPER",
    "ROBOTIQ_GRIPPER",
    "WIDOWX_GRIPPER",
]
