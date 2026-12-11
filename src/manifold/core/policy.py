"""What a policy declares about itself, so a pairing can be checked.

A PolicySignature is the policy side of a pairing: the action space it was trained
to emit, how many actions a single inference call predicts and executes, the
composite observation it consumes (proprioception, the cameras with their
conventions, and whether it needs a language instruction).
`check_compatibility` compares this against a benchmark before any rollout.

This declares the signature only; the serving harness lives in
`manifold.recipes.serving`.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from manifold.core.benchmark import ActionRange
from manifold.core.embodiment import ActionSpace, Proprioception
from manifold.core.observation_space import ObservationSpace
from manifold.core.sensor import Camera


class PolicySignature(BaseModel):
    """The policy side of a pairing.

    `action_space` is the space the policy natively emits; it is compatible with
    a benchmark when it equals the benchmark embodiment's canonical action space
    or a supplied adapter bridges it. The consumed observation is declared as its
    channels — the proprioception, the cameras (each a typed `Camera` carrying the
    conventions the policy consumes: orientation, channel_order, shape, dtype,
    modality), and whether it needs an instruction; the benchmark must publish a
    form that supplies every consumed channel, or an observation adapter bridges
    it. `observation_space` composes those channels into the same shape a
    `Benchmark` publishes, so matching stays at the channel seam.

    `chunk_size` is the number of actions that the model predicts in a call. The
    `action_space` describes the layout of each action. `execution_steps` is the
    number of those actions that run before the next call. A policy that
    predicts 10 actions and executes 5 declares `chunk_size=10,
    execution_steps=5`. The server then calls the model once every 5 steps and
    returns a stored action at the steps in between. Both fields default to 1.

    `action_range` is the range of the action that the policy sends, with one entry
    for each value of `action_space`. Its `scale` is how far one unit of each value
    moves the robot, as in `Benchmark.action_range`. When the benchmark also states a
    range with the same number of values, pairing refuses a different scale. Pairing
    does not compare `low` or `high`. It is None when the policy states no range
    (ADR 0013).

    This models only the *encoding* the policy consumes and emits — shape and
    conventions. **Normalization** (the per-field statistics the policy was
    trained with) is not modeled here: it is policy-internal, so the
    serving wrapper must normalize inputs and un-normalize outputs with the stats
    the checkpoint expects. A mismatch — notably the right scheme but the wrong
    stats — is not caught by `check_compatibility` and fails silently. See
    ADR-0001.
    """

    model_config = ConfigDict(frozen=True)

    action_space: ActionSpace
    proprioception: Proprioception = Field(default_factory=Proprioception)
    cameras: list[Camera] = Field(default_factory=list)
    instruction: bool = True
    chunk_size: int = 1
    execution_steps: int = 1
    action_range: ActionRange | None = None

    @model_validator(mode="after")
    def _check_action_range_length(self) -> PolicySignature:
        """Require the action range to have one entry for each value of the action."""
        expected = self.action_space.expected_length()
        if self.action_range is not None and len(self.action_range.low) != expected:
            raise ValueError(
                f"action_range has {len(self.action_range.low)} values and the action "
                f"space has {expected}"
            )
        return self

    @model_validator(mode="after")
    def _check_chunk_fields(self) -> PolicySignature:
        if not 1 <= self.execution_steps <= self.chunk_size:
            raise ValueError(
                f"`execution_steps` must be between 1 and `chunk_size` (got "
                f"execution_steps={self.execution_steps}, chunk_size={self.chunk_size}); "
                "a call cannot execute more actions than it predicts"
            )
        return self

    @property
    def observation_space(self) -> ObservationSpace:
        """The composite observation this policy consumes.

        A view over the channel fields, mirroring `Benchmark.observation_space`:
        the fields stay the source of truth, this is not stored.
        """
        return ObservationSpace(
            proprioception=self.proprioception,
            cameras=tuple(self.cameras),
            instruction=self.instruction,
        )


__all__ = ["PolicySignature"]
