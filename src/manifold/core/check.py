"""Judge whether a policy can run a benchmark, from their specs, before any rollout.

`check_compatibility` compares a PolicySignature against a Benchmark, given a
pipeline, and returns a Report: whether they are compatible, and if not, why. It
proves two things:

1. Observation: folding the pipeline's observation chain over the benchmark's
   published observation spec yields a form that supplies every channel the
   policy consumes — proprioception, each camera (with matching conventions),
   and an instruction if required. This single check subsumes the former
   separate sensor and instruction checks.
2. Action: folding the pipeline's action chain over the policy's action space
   reaches the benchmark embodiment's canonical action space, and the policy and
   the benchmark agree on the scale of each action value where both state one
   and the pipeline keeps the number of values (ADR 0013).

The pipeline is supplied by the caller; `check_compatibility` does not decide
pairing strategy and does not search. A pass means the declared contracts are
compatible. It does not promise the policy performs well: whether the policy is
in-distribution for this benchmark is empirical, and only a rollout can show it.
`check_compatibility` reads specs; it runs nothing. To confirm a pairing by
running synthetic data through the pipeline, see `verify`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from manifold.core.adapter import ActionAdapter, ObservationAdapter
from manifold.core.benchmark import ActionRange, Benchmark
from manifold.core.observation_space import ObservationSpace
from manifold.core.pipeline import Pipeline
from manifold.core.policy import PolicySignature
from manifold.lib.compat import StrEnum

# The relative difference below which two scales count as equal, so that a scale
# computed by arithmetic, such as 1 / 20, equals the same scale written out.
_SCALE_TOLERANCE = 1e-6


def _check_action(
    policy_action: BaseModel,
    bench_action: BaseModel,
    chain: Sequence[ActionAdapter],
) -> str | None:
    current = policy_action
    for adapter in chain:
        if type(current) is not adapter.from_spec or not adapter.applies(current):
            return f"action: {type(adapter).__name__} cannot transform {type(current).__name__}"
        current = adapter.produce(current)
    if current == bench_action:
        return None
    return (
        f"action space mismatch: the pipeline yields {type(current).__name__}"
        f"({_field_summary(current)}), benchmark expects {type(bench_action).__name__}"
        f"({_field_summary(bench_action)})"
    )


def _check_observation(
    bench_obs: ObservationSpace,
    policy_consumes: ObservationSpace,
    chain: Sequence[ObservationAdapter],
) -> str | None:
    current: BaseModel = bench_obs
    for adapter in chain:
        if type(current) is not adapter.from_spec or not adapter.applies(current):
            return (
                f"observation: {type(adapter).__name__} cannot transform {type(current).__name__}"
            )
        current = adapter.produce(current)
    if not isinstance(current, ObservationSpace):
        return (
            f"observation: the pipeline produced {type(current).__name__}, "
            f"expected ObservationSpace"
        )
    unmet = policy_consumes.first_unmet(current)
    if unmet is not None:
        return f"observation: {unmet}"
    return None


def _scales(action_range: ActionRange) -> tuple[float, ...]:
    """The scale of each value, with 1 for each value when the range states none."""
    if action_range.scale is None:
        return (1.0,) * len(action_range.low)
    return action_range.scale


def _check_action_scale(policy: PolicySignature, benchmark: Benchmark) -> str | None:
    if policy.action_range is None or benchmark.action_range is None:
        return None
    policy_scales = _scales(policy.action_range)
    benchmark_scales = _scales(benchmark.action_range)
    if len(policy_scales) != len(benchmark_scales):
        return None
    if all(
        math.isclose(sent, read, rel_tol=_SCALE_TOLERANCE)
        for sent, read in zip(policy_scales, benchmark_scales, strict=True)
    ):
        return None
    return (
        f"action scale mismatch: the policy sends values at scale {policy_scales}, "
        f"benchmark {benchmark.name} reads them at scale {benchmark_scales}; scale the "
        "policy's output to the benchmark's units, or state the benchmark's scale in "
        "PolicySignature.action_range if the policy already sends them"
    )


def _action_scale_warning(policy: PolicySignature, benchmark: Benchmark) -> str | None:
    if benchmark.action_range is None:
        return None
    if policy.action_range is None:
        if benchmark.action_range.scale is None:
            return None
        return (
            f"the policy states no action range, and benchmark {benchmark.name} reads "
            f"each action value at scale {benchmark.action_range.scale}; set "
            "PolicySignature.action_range so that pairing can compare the scales"
        )
    sent = len(policy.action_range.low)
    read = len(benchmark.action_range.low)
    if sent == read:
        return None
    return (
        f"the pipeline turns the policy's {sent} action values into the benchmark's "
        f"{read}, so pairing does not compare their scales"
    )


def _field_summary(spec: BaseModel) -> str:
    return ", ".join(f"{name}={value!r}" for name, value in spec.model_dump(mode="json").items())


class Compatibility(StrEnum):
    """How a policy relates to a benchmark."""

    COMPATIBLE = "compatible"  # forms already match; no pipeline needed.
    COMPATIBLE_VIA_PIPELINE = "compatible_via_pipeline"  # the supplied pipeline bridges them.
    INCOMPATIBLE = "incompatible"  # the supplied pipeline does not bridge the gap.


@dataclass(frozen=True)
class Report:
    """The result of a compatibility check.

    `reasons` lists every mismatch found, and is non-empty exactly when `status`
    is INCOMPATIBLE. `warnings` lists what the check could not compare, such as an
    action scale that only the benchmark states; a warning does not refuse the
    pairing. `lossless` is set exactly when a pipeline was needed
    (COMPATIBLE_VIA_PIPELINE), and says whether every adapter in it is a
    lossless representation conversion (safe to apply automatically) or at least
    one is lossy (a caller opted in by supplying it). `ok` is True unless the
    pairing is incompatible.
    """

    status: Compatibility
    reasons: list[str] = field(default_factory=list)
    lossless: bool | None = None
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if (self.status is Compatibility.INCOMPATIBLE) != bool(self.reasons):
            raise ValueError("reasons must be non-empty exactly when status is incompatible")
        if (self.status is Compatibility.COMPATIBLE_VIA_PIPELINE) != (self.lossless is not None):
            raise ValueError("lossless must be set exactly when status is compatible_via_pipeline")

    @property
    def ok(self) -> bool:
        """True unless the pairing is incompatible."""
        return self.status is not Compatibility.INCOMPATIBLE


def check_compatibility(
    policy: PolicySignature,
    benchmark: Benchmark,
    pipeline: Pipeline | None = None,
) -> Report:
    """Compare a policy against a benchmark, given a pipeline, and report compatibility."""
    if pipeline is None:
        pipeline = Pipeline()
    candidate_reasons = (
        _check_observation(
            benchmark.observation_space,
            policy.observation_space,
            pipeline.observation,
        ),
        _check_action(policy.action_space, benchmark.embodiment.action, pipeline.action),
        _check_action_scale(policy, benchmark),
    )
    reasons = [reason for reason in candidate_reasons if reason is not None]
    warning = _action_scale_warning(policy, benchmark)
    warnings = [warning] if warning is not None else []
    if reasons:
        return Report(status=Compatibility.INCOMPATIBLE, reasons=reasons, warnings=warnings)
    transforms = (*pipeline.observation, *pipeline.action)
    if not transforms:
        return Report(status=Compatibility.COMPATIBLE, warnings=warnings)
    return Report(
        status=Compatibility.COMPATIBLE_VIA_PIPELINE,
        lossless=all(transform.lossless for transform in transforms),
        warnings=warnings,
    )


__all__ = ["Compatibility", "Report", "check_compatibility"]
