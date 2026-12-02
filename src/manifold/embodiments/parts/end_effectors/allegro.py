"""The Allegro hand, driven in deltas of its 16 joints."""

from __future__ import annotations

from manifold.core.embodiment import JointActionSpace
from manifold.core.embodiment.robot import Hand

ALLEGRO_HAND = Hand(name="allegro_hand", action=JointActionSpace(dof=16, delta=True))
