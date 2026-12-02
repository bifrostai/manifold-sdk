# 0013 - An embodiment is composed from robot parts

Status: Pending

## Context

Every embodiment is a catalogue entry: a file, an exported constant and a member of
`EmbodimentName`. A benchmark that varies its robot from task to task combines a few
parts in many ways. One arm with a gripper or one of two hands, alone or in pairs,
fixed or on a mobile base, already makes ten combinations. Each one would need its own
entry, although each is the same few groups in a different order.

Pairing compares the action and the proprioception and never reads the name. The name
only tells one benchmark's embodiments apart, and a policy server finds a pairing by
it.

## Decision: names are free

An embodiment's name is any non-empty string, as a task signal's is. `EmbodimentName`
keeps the names that registered versions already use, and no new name is added to it.

A policy server pairs with a benchmark by its robot: it takes the pairing of that
benchmark whose robot has the same action and proprioception. It reads the robot's
name only to choose between two pairings of the same robot.

## Decision: a robot is built from parts

A `Robot` is an arm, the gripper or hand that ends it, and an optional mobile base.
An arm is driven in end-effector deltas or in joint angles. `compose` makes the
embodiment of one or more robots and derives its action, proprioception, end effectors
and name from their parts. Each part's name is unique, so robots of different parts
have different names. `manifold.embodiments.parts` declares shared parts, each as one
controller drives it.

The SDK ships parts and no embodiments. A benchmark or a policy composes its robot in
its own code. It writes the robot out in full only when its simulator fixes a layout
that parts cannot express, such as one vector of every joint of a humanoid.

## Consequences

A benchmark or a policy builds a new combination, a new part or a new signal in its
own code, with no SDK change.

Every policy and benchmark that imported a catalogue embodiment composes it instead. A
policy on an older SDK refuses an embodiment or a signal whose name it does not list,
so every policy and benchmark moves to this SDK.

`compose` follows the layouts that the catalogue used: alike arms with grippers and no
signals form one arm group of several arms, and only a single robot reports its base's
pose.
A combination outside those rules is written out in full.
