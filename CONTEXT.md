# manifold-sdk domain model

Terms the contract relies on. Add a term when it resolves in design discussion;
keep the definition to what distinguishes it from its neighbours.

## The replay

**replay** - the Rerun recording of one episode, which a runner builds from that
episode's replay log once it ends. The SDK defines the log; the recording is
the consumer's.
_Avoid_: recording, rollout video, trace

**replay log** - the per-episode file of simulator state a benchmark extracts
for the replay, holding scene geometry, per-step body poses and contacts.
Written beside the rollup in the results directory, and read there by the runner,
so it is never part of the stream the two sides exchange, and no policy signature
declares it. Reuses the wire's framing: length-prefixed msgpack frames, appended
as the episode runs. See ADR 0003 and ADR 0005.
_Avoid_: telemetry, info, sidecar, trace

**scene body** - one named rigid body in a replay log, carrying a visual mesh and
a pose per step. The unit a replay's rendered scene is assembled from, covering
the arm's links and the gripper's fingers as well as the objects and fixtures,
because nothing reading a log distinguishes them. See ADR 0004.
_Avoid_: link, geom, entity

**Manifold event** - one typed thing that happened on a replay log's step: a fact,
such as an object being grasped, starting or stopping to hold, or an occurrence,
such as the gripper hitting the table. A benchmark records what it observed;
grading decides what it means. See ADR 0009.
_Avoid_: latch, log line, tracker message

**success signal** - the per-step flag saying the benchmark's task is satisfied.
Replay data rather than a contract channel, since no policy consumes it, so a
replay log declares it and `Benchmark` does not. Distinct from an episode's
recorded `success`, which is the rollup's verdict once the episode ends.
_Avoid_: reward, done, terminated

## Serving

**remote driver** - a driver whose endpoint does not hold a model and answers each
forward by calling an inference server it dials over the network. The signature,
the native layouts and the session are unchanged, so a policy served this way is
not a distinct kind of version: only `forward` differs.
_Avoid_: proxy policy, hosted policy, remote policy

## The embodiment

**whole-body action** - the action of a robot that moves more than its arms: its
arm, torso and mobile-base groups, each a complete spec, back to back in the
order that the robot reads them in, then an optional mode slot. Declared as a
`CompositeActionSpace`, as PandaOmron's is. See ADR 0010.
_Avoid_: full-body action

**mode slot** - the last value of a whole-body action, such as the mode value of
robosuite's HybridMobileBase action. On its high
side each arm's delta is added to the arm's previous target, and on its low side
to its measured pose. Every part of the body acts on every step. See ADR 0010.
_Avoid_: control mode, base mode, base switch

**task signal** - a value that a policy sends to the task, not to the robot, such as
TennisRally's `strike_ready`. Each signal has a name and a threshold, and it is on
while its value is above the threshold. The benchmark passes the value on each step
unchanged, and the task decides what an on signal does. Declared in a
`SignalActionSpace` group of a whole-body action. See ADR 0010.
_Avoid_: trigger, flag, command bit

**robot** - an arm, the gripper or hand that ends it, and the mobile base that
carries it, if any, each a part from `manifold.embodiments.parts`. `compose` makes the embodiment
of one or more robots and derives its action, proprioception, end effectors and
name, so a benchmark or a policy builds its robot in its own code. See ADR 0013.
_Avoid_: assembly, rig

**base pose** - the pose of a mobile robot's base: a position then a rotation, in a
declared frame. A robot of several mobile bases reports one pose for each, in the order
of the action's base groups. Sent under the `base_pose` state key. See ADR 0010.
_Avoid_: base position, base rotation, odometry
