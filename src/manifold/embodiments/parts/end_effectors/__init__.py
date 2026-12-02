"""What ends an arm: grippers and dexterous hands."""

from __future__ import annotations

from manifold.embodiments.parts.end_effectors.allegro import ALLEGRO_HAND
from manifold.embodiments.parts.end_effectors.genesis_franka_gripper import GENESIS_FRANKA_GRIPPER
from manifold.embodiments.parts.end_effectors.leap import LEAP_HAND

__all__ = ["ALLEGRO_HAND", "GENESIS_FRANKA_GRIPPER", "LEAP_HAND"]
