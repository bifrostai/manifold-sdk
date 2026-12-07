# 0013 - Pairing compares the scale of each action value

Status: Accepted

## Context

Some benchmarks scale each action value. LIBERO moves the arm 0.05 m for each unit.
Pairing does not check the scale, so a policy that sends metres pairs with LIBERO
and the arm moves the wrong distance.

The `Benchmark` docstring says that pairing does not compare `action_range`. This
record makes pairing compare its scale.

## Decision

A policy signature states the range of the action that the policy sends, in
`PolicySignature.action_range`, with the same `ActionRange` type that a benchmark
uses.

When the policy and the benchmark both state a range with the same number of values,
pairing compares their scales and refuses the pairing when they differ. The message
gives both scales and the remedy. A scale of None counts as 1 for every value, and
two scales that differ by less than one part in a million count as equal.

Pairing does not compare `low` and `high`. The benchmark's controller clips each
value to its own bounds, so a policy with other bounds still sends values in the right
unit.

## Warnings

Pairing adds a warning to its report in two cases, and the policy server writes it
to its log:

- The policy states no range, and the benchmark states a scale.
- The pipeline changes the number of action values, as `BasePinWiden` does, so the
  values cannot be compared one by one.

A benchmark that states no range declares nothing to compare, so pairing neither
compares nor warns.

The first warning becomes a refusal once every published policy wrap whose pipeline
keeps the number of values states its range.

## Alternatives considered

- **A scaling adapter in the pipeline.** ADR 0001 bridges a mismatch with an
  adapter. No adapter can choose the scale without knowing which unit the policy
  sends, and that is the fact that a policy without `action_range` does not state.
  Once the policy states it, a scaling adapter can bridge a refused pairing, and the
  check must then carry the scale through each adapter.
- **Scale on the action space.** Pairing compares action spaces by plain equality,
  so every policy that states no scale would fail to pair.

## Consequences

The signature that a policy server sends in reply to GET_SIGNATURE gains a
top-level `action_range` key. Its readers, the Manifold CLI and
`request_policy_cameras` on the benchmark side, read other keys by name, so the key
is additive under the rule in `wire/bridge.py`. HELLO already carried
`Benchmark.action_range`. `BRIDGE_PROTOCOL_VERSION` stays the same.
