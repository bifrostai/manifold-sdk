"""Tests for a benchmark version whose tasks use several embodiments."""

from __future__ import annotations

import socket
import threading
import types
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
from pydantic import ValidationError

from manifold.benchmark import BenchmarkConfig, ResetResult, StepResult, _client
from manifold.benchmark.__main__ import _render_only_policy_cameras
from manifold.benchmark._client import (
    Client,
    _ClientPolicyConnection,
    request_policy_cameras,
    robot_key,
)
from manifold.benchmark._service import make_service
from manifold.benchmark.hooks import _fill_optional_hooks
from manifold.benchmark.simulators.genesis import GenesisSimulator
from manifold.core.benchmark import Benchmark
from manifold.core.embodiment.robot import Robot, compose
from manifold.core.names import CameraName
from manifold.core.pipeline import Pipeline
from manifold.core.policy import PolicySignature
from manifold.core.sensor import Camera, Mount
from manifold.core.values import Action, Observation
from manifold.embodiments.parts import GENESIS_FRANKA_ARM, GENESIS_FRANKA_GRIPPER
from manifold.recipes import (
    Pairing,
    launch_server,
    read_pairings,
    serve,
)
from manifold.replay import EpisodeStartedEvent, GraspedEvent, GripperTouchingEvent, read_replay_log
from manifold.sensors import agentview, wrist
from manifold.wire import FrameChannel, FrameType
from tests._robots import FRANKA_EE_DELTA, FRANKA_JOINT_ABSOLUTE
from tests.test_benchmark_runtime import (
    _LOGGER,
    _observation,
    _PadSimulator,
    _Policy,
    _raw_config,
    _run_client,
    _Session,
    _task,
)


def _key(robot) -> str:
    """The key under which `request_policy_cameras` lists `robot`."""
    return robot_key(robot.model_dump(mode="json"))


_FRANKA = Robot(arm=GENESIS_FRANKA_ARM, end_effector=GENESIS_FRANKA_GRIPPER)
TWO_FRANKAS = compose(_FRANKA, _FRANKA)


_GENESIS = {
    "name": "genesis",
    "path": "gym_env.unwrapped",
    "robot": "agent.robot",
    "arm_joints": ["joint1"],
    "gripper_joints": ["finger_joint1", "finger_joint2"],
    "touch_links": {"hand": "gripper"},
}

_PADS = [
    {"body": "left_finger", "offset": [0.0, 0.0, 0.05]},
    {"body": "right_finger", "offset": [0.0, 0.0, 0.05]},
]


def _arm_entry() -> dict[str, Any]:
    """The first embodiment: a Franka in joint positions with an agentview camera."""
    return {
        "embodiment": FRANKA_JOINT_ABSOLUTE.model_dump(mode="json"),
        "sensors": [{"name": "agentview", "shape": [4, 4, 3]}],
        "action_range": {"low": [-1.0] * 8, "high": [1.0] * 8},
    }


def _ee_entry() -> dict[str, Any]:
    """The second embodiment: a Franka in end-effector deltas with a wrist camera too."""
    return {
        "embodiment": FRANKA_EE_DELTA.model_dump(mode="json"),
        "sensors": [
            {"name": "agentview", "shape": [4, 4, 3]},
            {"name": "wrist", "shape": [4, 4, 3]},
        ],
        "action_range": None,
    }


def _spec(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """A spec that lists `entries`, with the first entry at the top level."""
    first = entries[0]
    return {"name": "ladder", **first, "instruction": True, "embodiments": entries}


def test_a_spec_of_several_embodiments_gives_the_spec_of_each():
    benchmark = Benchmark.model_validate({**_spec([_arm_entry(), _ee_entry()]), "max_steps": 9})

    ee = benchmark.for_embodiment("franka_ee_delta")

    assert benchmark.embodiment_names == ("franka_joint_absolute", "franka_ee_delta")
    assert ee.embodiment == FRANKA_EE_DELTA
    assert [str(sensor.name) for sensor in ee.sensors] == ["agentview", "wrist"]
    assert (ee.action_range, ee.embodiments) == (None, None)
    assert (ee.name, ee.instruction, ee.max_steps) == ("ladder", True, 9)
    assert benchmark.for_embodiment("franka_joint_absolute") == benchmark.model_copy(
        update={"embodiments": None}
    )


def test_a_spec_of_one_robot_is_its_own_spec_and_serialises_a_null_embodiments():
    benchmark = Benchmark.model_validate(_spec([_arm_entry()]) | {"embodiments": None})

    assert benchmark.for_embodiment("franka_joint_absolute") is benchmark
    assert benchmark.embodiment_names == ("franka_joint_absolute",)
    assert benchmark.model_dump(mode="json")["embodiments"] is None


def test_the_spec_of_an_unlisted_embodiment_is_refused():
    benchmark = Benchmark.model_validate(_spec([_arm_entry(), _ee_entry()]))

    with pytest.raises(ValueError, match="no embodiment 'widowx_ee_delta'"):
        benchmark.for_embodiment("widowx_ee_delta")


def test_two_entries_with_one_embodiment_name_are_refused():
    with pytest.raises(ValidationError, match="appear more than once"):
        Benchmark.model_validate(_spec([_arm_entry(), _ee_entry(), _ee_entry()]))


def test_a_top_level_that_differs_from_the_first_entry_is_refused():
    spec = _spec([_arm_entry(), _ee_entry()])
    spec["sensors"] = _ee_entry()["sensors"]

    with pytest.raises(ValidationError, match="\\['sensors'\\] must equal the first entry"):
        Benchmark.model_validate(spec)


def test_an_entry_whose_action_range_does_not_fit_its_action_is_refused():
    ee = _ee_entry() | {"action_range": {"low": [-1.0] * 8, "high": [1.0] * 8}}

    with pytest.raises(ValidationError, match="action_range has 8 values and the action has 7"):
        Benchmark.model_validate(_spec([_arm_entry(), ee]))


def _several_config(**changes: Any) -> dict[str, Any]:
    """A raw config with a Genesis simulator and a spec of two embodiments."""
    raw = _raw_config({"type": "single"})
    raw["simulator"] = _GENESIS
    raw["replay"] = {"cameras": ["agentview"], "finger_pads": _PADS}
    raw["spec"] = _spec([_arm_entry(), _ee_entry()])
    return raw | changes


def test_the_config_of_an_embodiment_takes_its_replay_and_simulator_values():
    raw = _several_config(
        embodiments={
            "franka_ee_delta": {
                "replay": {"cameras": ["agentview", "wrist"], "finger_pads": []},
                "simulator": {"robot": "agents.1.robot", "touch_links": {"link7": "arm"}},
            }
        }
    )
    config = BenchmarkConfig.model_validate(raw)

    ee = config.for_embodiment("franka_ee_delta")
    arm = config.for_embodiment("franka_joint_absolute")

    assert ee.spec == config.spec.for_embodiment("franka_ee_delta")
    assert ee.replay.finger_pads == ()
    assert ee.replay.cameras == ("agentview", "wrist")
    assert ee.simulator is not None
    assert ee.simulator.model_dump() == {
        **_GENESIS,
        "arm_joints": ("joint1",),
        "gripper_joints": ("finger_joint1", "finger_joint2"),
        "robot": "agents.1.robot",
        "touch_links": {"hand": "gripper", "link7": "arm"},
        "other_robots": (),
    }
    assert ee.embodiments is None
    assert arm.simulator == config.simulator
    assert arm.replay == config.replay


def test_the_config_refuses_values_for_an_embodiment_that_the_spec_does_not_list():
    raw = _several_config(
        embodiments={"widowx_ee_delta": {"replay": {"finger_pads": []}, "simulator": {}}}
    )

    with pytest.raises(ValidationError, match="lists \\['widowx_ee_delta'\\], which spec"):
        BenchmarkConfig.model_validate(raw)


def test_the_config_refuses_simulator_values_that_break_the_simulator_config():
    raw = _several_config(
        embodiments={
            "franka_ee_delta": {"replay": {"finger_pads": []}, "simulator": {"robots": "x"}}
        }
    )

    with pytest.raises(ValidationError, match="robots"):
        BenchmarkConfig.model_validate(raw)


_ISAAC_SIM = {
    "name": "isaacsim",
    "path": "env",
    "app": {},
    "robot": "robot",
    "max_position_iterations": None,
    "env_spacing": None,
    "camera_far_clip": None,
    "touch_links": None,
}


@pytest.mark.parametrize(
    "embodiments",
    [None, {"franka_ee_delta": {"replay": {"finger_pads": []}, "simulator": {}}}],
    ids=["without values for each embodiment", "with values for each embodiment"],
)
def test_the_config_refuses_several_embodiments_with_an_isaac_sim_simulator(embodiments):
    raw = _several_config(embodiments=embodiments, simulator=_ISAAC_SIM)

    with pytest.raises(ValidationError, match="isaacsim simulator reads one robot"):
        BenchmarkConfig.model_validate(raw)


def test_the_config_accepts_one_embodiment_with_an_isaac_sim_simulator():
    raw = _several_config(simulator=_ISAAC_SIM)
    raw["spec"] = _spec([_arm_entry()]) | {"embodiments": None}

    assert BenchmarkConfig.model_validate(raw).spec.embodiment_names == ("franka_joint_absolute",)


_WRIST = {"name": "wrist", "shape": [4, 4, 3]}


@pytest.mark.parametrize(
    "changes",
    [
        # An embodiment's own replay cameras name a camera that it does not publish.
        {
            "embodiments": {
                "franka_joint_absolute": {"replay": {"cameras": ["wrist"]}, "simulator": {}}
            }
        },
        # The replay cameras name a camera that only the first embodiment publishes.
        {
            "replay": {"cameras": ["wrist"], "finger_pads": _PADS},
            "spec": _spec(
                [
                    _arm_entry() | {"sensors": [*_arm_entry()["sensors"], _WRIST]},
                    _ee_entry() | {"sensors": [{"name": "agentview", "shape": [4, 4, 3]}]},
                ]
            ),
        },
    ],
    ids=["an embodiment's own replay cameras", "the config's replay cameras"],
)
def test_each_replay_camera_must_be_a_sensor_of_the_embodiment_that_records_it(
    changes: dict[str, Any],
):
    with pytest.raises(ValidationError, match=r"in spec\.sensors: \['wrist'\]"):
        BenchmarkConfig.model_validate(_several_config(**changes))


def test_the_live_view_camera_must_be_a_camera_of_every_embodiment():
    # The second embodiment gives its own replay cameras, so its own config loads, but the
    # live view streams the first replay camera, which it does not publish.
    raw = _several_config(
        embodiments={"franka_ee_delta": {"replay": {"cameras": ["wrist"]}, "simulator": {}}}
    )
    raw["spec"] = _spec(
        [_arm_entry(), _ee_entry() | {"sensors": [{"name": "wrist", "shape": [4, 4, 3]}]}]
    )

    with pytest.raises(ValidationError, match="'agentview', which must be an RGB camera"):
        BenchmarkConfig.model_validate(raw)


# The Client, run against a fake task session and fake policy connections.


def _client_config(num_envs: int, **changes: Any) -> BenchmarkConfig:
    """A config without a simulator, whose spec lists the two embodiments."""
    raw = _raw_config({"type": "single"}, num_envs=num_envs)
    raw["spec"] = _spec([_arm_entry(), _ee_entry()])
    return BenchmarkConfig.model_validate(raw | changes)


def _hooks(embodiment_of: Any) -> types.SimpleNamespace:
    """Hooks whose episode `i` uses the embodiment `embodiment_of(i)` and succeeds at once."""

    def on_reset(config, env, task_config, episode_idx, logger):
        return ResetResult(
            _observation(episode_idx),
            instruction="lift the toy",
            task_id=task_config["task_id"],
            attributes={"seed": str(episode_idx)},
            events=(),
            max_steps=None,
            embodiment=embodiment_of(episode_idx),
        )

    def on_step(config, env, task_config, action, logger):
        return StepResult(_observation(0), success=True, done=True, events=())

    return types.SimpleNamespace(
        env_key=lambda config, task_config, logger: None,
        on_load=lambda config, task_config, logger: types.SimpleNamespace(),
        on_reset=on_reset,
        on_step=on_step,
    )


class _NamedPolicy(_Policy):
    """A fake policy connection that keeps the embodiment of its spec and counts its calls."""

    def __init__(self, address: str, benchmark: Benchmark, image_format: str) -> None:
        super().__init__(address, benchmark, image_format)
        self.embodiment = str(benchmark.embodiment.name)
        self.embodiments = benchmark.embodiments
        self.infers = 0
        self.closed = False

    def infer(self, observation):
        self.infers += 1
        return super().infer(observation)

    def close(self) -> None:
        self.closed = True


def _by_parity(episode_idx: int) -> str:
    return "franka_joint_absolute" if episode_idx % 2 == 0 else "franka_ee_delta"


def test_the_client_opens_a_connection_for_each_env_and_embodiment(tmp_path, monkeypatch):
    session = _Session(_task(tmp_path, (0, 1, 2, 3)))

    policies = _run_client(
        _client_config(2), _hooks(_by_parity), session, monkeypatch, _NamedPolicy
    )

    assert [policy.embodiment for policy in policies] == [
        "franka_joint_absolute",
        "franka_ee_delta",
        "franka_joint_absolute",
        "franka_ee_delta",
    ]
    assert all(policy.embodiments is None for policy in policies)
    assert all(policy.closed for policy in policies)


def test_each_episode_runs_on_its_embodiments_connection_and_names_it(tmp_path, monkeypatch):
    session = _Session(_task(tmp_path, (0, 1, 2)))

    policies = _run_client(
        _client_config(1), _hooks(_by_parity), session, monkeypatch, _NamedPolicy
    )

    arm, ee = policies
    assert (arm.resets, arm.infers, ee.resets, ee.infers) == (2, 2, 1, 1)
    ((records, artifacts),) = session.completed
    assert [record.attributes for record in records] == [
        {"seed": "0", "embodiment": "franka_joint_absolute"},
        {"seed": "1", "embodiment": "franka_ee_delta"},
        {"seed": "2", "embodiment": "franka_joint_absolute"},
    ]
    started = read_replay_log(artifacts[1][0]).steps[0].events[0]
    assert isinstance(started, EpisodeStartedEvent)
    assert started.attributes == {"seed": "1", "embodiment": "franka_ee_delta"}


def test_the_hooks_cannot_set_an_episode_attribute_named_embodiment():
    with pytest.raises(ValueError, match="attributes holds the key 'embodiment'"):
        ResetResult(
            _observation(0),
            instruction=None,
            task_id="toy",
            attributes={"embodiment": "franka_ee_delta"},
            events=(),
            max_steps=None,
        )


def test_a_spec_of_one_robot_runs_each_episode_on_its_only_embodiment(tmp_path, monkeypatch):
    session = _Session(_task(tmp_path, (0,)))
    raw = _raw_config({"type": "single"})

    policies = _run_client(
        BenchmarkConfig.model_validate(raw), _hooks(lambda _: None), session, monkeypatch
    )

    assert len(policies) == 1
    ((records, _),) = session.completed
    assert records[0].attributes == {"seed": "0", "embodiment": "franka_joint_absolute"}


@pytest.mark.parametrize(
    ("embodiment", "message"),
    [
        (None, "named no embodiment for task 'toy/clean'"),
        ("widowx_ee_delta", "embodiment 'widowx_ee_delta' for task 'toy/clean', which the spec"),
    ],
)
def test_an_episode_without_a_listed_embodiment_fails(tmp_path, monkeypatch, embodiment, message):
    session = _Session(_task(tmp_path, (0,)))

    with pytest.raises(ValueError, match=message):
        _run_client(_client_config(1), _hooks(lambda _: embodiment), session, monkeypatch)

    assert session.completed == []


def test_a_refused_embodiment_fails_the_run_before_any_episode(tmp_path, monkeypatch):
    session = _Session(_task(tmp_path, (0,)))
    opened: list[_NamedPolicy] = []
    resets: list[int] = []
    hooks = _hooks(_by_parity)
    on_reset = hooks.on_reset

    def refusing(address, benchmark, image_format):
        if benchmark.embodiment.name == "franka_ee_delta":
            raise RuntimeError("policy rejected the pairing with franka_ee_delta (no READY)")
        opened.append(_NamedPolicy(address, benchmark, image_format))
        return opened[-1]

    def reset(config, env, task_config, episode_idx, logger):
        resets.append(episode_idx)
        return on_reset(config, env, task_config, episode_idx, logger)

    hooks.on_reset = reset
    with pytest.raises(RuntimeError, match="rejected the pairing with franka_ee_delta"):
        _run_client(_client_config(1), hooks, session, monkeypatch, refusing)

    assert [policy.closed for policy in opened] == [True]
    assert resets == []
    assert session.completed == []


def test_the_replay_of_each_episode_has_its_embodiments_finger_pads(tmp_path, monkeypatch):
    session = _Session(_task(tmp_path, (0, 1)))
    raw = _raw_config({"type": "single"})
    raw["replay"] = {"cameras": ["agentview"], "finger_pads": _PADS}
    config = _client_config(
        1,
        replay=raw["replay"],
        embodiments={"franka_ee_delta": {"replay": {"finger_pads": []}, "simulator": {}}},
    )

    _run_client(config, _hooks(_by_parity), session, monkeypatch, _NamedPolicy)

    ((_, artifacts),) = session.completed
    arm, ee = (read_replay_log(artifacts[index][0]) for index in (0, 1))
    assert [pad.body for pad in arm.finger_pads] == ["left_finger", "right_finger"]
    assert ee.finger_pads == ()


def test_the_live_view_gets_each_episodes_embodiment(tmp_path, monkeypatch):
    session = _Session(_task(tmp_path, (0, 1)))
    published: list[str] = []
    live_view = types.SimpleNamespace(
        publish=lambda observation, *, embodiment, **_: published.append(embodiment)
    )

    _run_client(_client_config(1), _hooks(_by_parity), session, monkeypatch, live_view=live_view)

    assert published == ["franka_joint_absolute"] * 2 + ["franka_ee_delta"] * 2


def test_the_hello_leaves_out_the_embodiments(monkeypatch):
    sent = []
    replies = [{"type": FrameType.READY, "payload": {}}]
    channel = types.SimpleNamespace(
        send=lambda *args: sent.append(args), recv=lambda: replies.pop(0)
    )
    monkeypatch.setattr(
        _client.socket,
        "create_connection",
        lambda *_args: types.SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(_client.FrameChannel, "from_socket", staticmethod(lambda _s: channel))
    spec = _client_config(1).spec

    _ClientPolicyConnection("policy:9000", spec.for_embodiment("franka_ee_delta"), "raw")

    ((_, payload),) = sent
    assert "embodiments" not in payload["benchmark"]
    assert payload["benchmark"]["embodiment"]["name"] == "franka_ee_delta"


def test_the_service_attaches_the_simulator_of_each_embodiment_with_its_own_values(
    tmp_path, monkeypatch
):
    attached: list[tuple[Any, list[int]]] = []
    monkeypatch.setattr(
        GenesisSimulator, "attach", lambda self, env, env_ids: attached.append((self, env_ids))
    )
    raw = _several_config(
        embodiments={
            "franka_ee_delta": {
                "replay": {"finger_pads": []},
                "simulator": {"robot": "agents.1.robot"},
            }
        }
    )
    service = make_service(BenchmarkConfig.model_validate(raw), _hooks(_by_parity))

    service.load(_task(tmp_path, (0,)))
    service.reset({0: 0}, {0: _LOGGER})

    arm = service.simulator_for("franka_joint_absolute")
    ee = service.simulator_for("franka_ee_delta")
    assert arm is service.simulator
    assert isinstance(ee, GenesisSimulator)
    assert ee is not arm
    assert arm is not None and arm.replay_finger_pads() == ("left_finger", "right_finger")
    assert ee.replay_finger_pads() == ()
    assert {(id(simulator), tuple(env_ids)) for simulator, env_ids in attached} == {
        (id(arm), (0,)),
        (id(ee), (0,)),
    }


# Each embodiment renders only the cameras that its pairing reads.


def _camera_config() -> BenchmarkConfig:
    """Two embodiments that each publish the agentview, the wrist and a right shoulder."""
    cameras = [
        {"name": "agentview", "shape": [4, 4, 3]},
        {"name": "wrist", "shape": [4, 4, 3]},
        {"name": "over_shoulder_right", "shape": [4, 4, 3]},
    ]
    raw = _raw_config({"type": "single"})
    raw["spec"] = _spec([_arm_entry() | {"sensors": cameras}, _ee_entry() | {"sensors": cameras}])
    return BenchmarkConfig.model_validate(raw)


def _rendered(
    config: BenchmarkConfig, reply: dict[str, frozenset[str]] | None, monkeypatch
) -> list[list[str]]:
    """The cameras that each embodiment renders after the policy sends `reply`."""
    monkeypatch.setattr("manifold.benchmark.__main__.request_policy_cameras", lambda address: reply)
    spec = _render_only_policy_cameras(config, "ws://policy:1").spec
    return [
        [str(sensor.name) for sensor in spec.for_embodiment(name).sensors]
        for name in spec.embodiment_names
    ]


_ALL = ["agentview", "wrist", "over_shoulder_right"]


def test_each_embodiment_renders_the_cameras_of_its_pairing_and_the_replay(monkeypatch):
    reply = {
        _key(FRANKA_JOINT_ABSOLUTE): frozenset({"agentview"}),
        _key(FRANKA_EE_DELTA): frozenset({"wrist"}),
    }

    assert _rendered(_camera_config(), reply, monkeypatch) == [
        ["agentview"],
        ["agentview", "wrist"],
    ]


def test_each_embodiment_keeps_the_cameras_of_its_own_replay(monkeypatch):
    cameras = [sensor.model_dump(mode="json") for sensor in _camera_config().spec.sensors]
    raw = _raw_config({"type": "single"})
    raw["spec"] = _spec([_arm_entry() | {"sensors": cameras}, _ee_entry() | {"sensors": cameras}])
    raw["embodiments"] = {
        "franka_ee_delta": {
            "replay": {"cameras": ["agentview", "over_shoulder_right"]},
            "simulator": {},
        }
    }
    config = BenchmarkConfig.model_validate(raw)
    reply = {
        _key(FRANKA_JOINT_ABSOLUTE): frozenset({"agentview"}),
        _key(FRANKA_EE_DELTA): frozenset({"wrist"}),
    }

    assert _rendered(config, reply, monkeypatch) == [["agentview"], _ALL]


def test_an_embodiment_that_no_signature_pairs_with_renders_every_camera(monkeypatch):
    reply = {_key(FRANKA_EE_DELTA): frozenset({"wrist"})}

    assert _rendered(_camera_config(), reply, monkeypatch) == [_ALL, ["agentview", "wrist"]]


def test_a_spec_of_one_robot_renders_the_cameras_of_its_pairing_or_else_every_camera(
    monkeypatch,
):
    raw = _raw_config({"type": "single"})
    raw["spec"] = _spec([_arm_entry() | {"sensors": _camera_config().spec.sensors}]) | {
        "embodiments": None
    }
    config = BenchmarkConfig.model_validate(raw)
    paired = {_key(FRANKA_JOINT_ABSOLUTE): frozenset({"over_shoulder_right"})}

    assert _rendered(config, paired, monkeypatch) == [["agentview", "over_shoulder_right"]]
    assert _rendered(config, {}, monkeypatch) == [_ALL]


def test_with_embodiment_sensors_keeps_the_top_level_equal_to_the_first_entry():
    spec = _camera_config().spec

    narrowed = spec.with_embodiment_sensors({"franka_joint_absolute": {CameraName.WRIST}})

    assert [str(sensor.name) for sensor in narrowed.sensors] == ["wrist"]
    assert narrowed.for_embodiment("franka_joint_absolute").sensors == narrowed.sensors
    assert narrowed.for_embodiment("franka_ee_delta").sensors == spec.sensors


def test_the_signature_reply_lists_the_cameras_of_every_signature_at_the_top_level():
    arm = PolicySignature(
        action_space=FRANKA_EE_DELTA.action, cameras=[agentview((8, 8, 3))], instruction=False
    )
    both = arm.model_copy(update={"cameras": [agentview((8, 8, 3)), wrist((8, 8, 3))]})
    endpoint = types.SimpleNamespace(signature=arm, session=None)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    listening = threading.Event()
    threading.Thread(
        target=serve,
        args=(endpoint,),
        kwargs={
            "port": port,
            "signatures": [(FRANKA_JOINT_ABSOLUTE, arm), (FRANKA_EE_DELTA, both)],
            "on_event": lambda event: event.startswith("listening on") and listening.set(),
        },
        daemon=True,
    ).start()
    assert listening.wait(timeout=5), "the server never bound its port"

    # A benchmark on an older SDK reads only `signature`.
    with socket.create_connection(("127.0.0.1", port)) as sock:
        channel = FrameChannel.from_socket(sock)
        channel.send(FrameType.GET_SIGNATURE, {})
        reply = channel.recv()

    assert reply is not None
    cameras = [camera["name"] for camera in reply["payload"]["signature"]["cameras"]]
    assert cameras == ["agentview", "wrist"]


# A policy server that pairs one model with each embodiment, each with its own signature.


def _signature(benchmark: Benchmark) -> PolicySignature:
    """A signature written out for `benchmark`'s embodiment, with the cameras it reads."""
    embodiment = benchmark.embodiment
    cameras = [agentview((4, 4, 3))]
    if embodiment.name == "franka_ee_delta":
        cameras.append(wrist((4, 4, 3)))
    return PolicySignature(
        action_space=embodiment.action,
        proprioception=embodiment.proprioception,
        cameras=cameras,
        instruction=True,
    )


def test_read_pairings_reads_a_modules_pairings_or_its_one_pairing():
    one = Pairing(cast("Any", "P"), cast("Any", "B"), Pipeline())
    listing = cast(ModuleType, types.SimpleNamespace(__name__="listing", PAIRINGS=[one, one]))
    single = cast(
        ModuleType,
        types.SimpleNamespace(__name__="single", PROFILE="P", BENCHMARK="B", PIPELINE="X"),
    )
    empty = cast(ModuleType, types.SimpleNamespace(__name__="empty", PAIRINGS=[]))

    assert read_pairings(listing) == [one, one]
    assert [pairing.pipeline for pairing in read_pairings(single)] == ["X"]
    with pytest.raises(ValueError, match=r"empty\.PAIRINGS must be a non-empty list"):
        read_pairings(empty)


def test_the_signature_reply_leaves_out_an_embodiment_paired_with_two_signatures():
    spec = _client_config(1).spec
    arm, ee = _pairings(spec, spec.embodiment_names)
    other = ee.benchmark.model_copy(update={"name": "other"})
    port = _launch(
        [
            Pairing(arm.profile, arm.benchmark, Pipeline()),
            ee,
            Pairing(ee.profile, other, Pipeline()),
        ]
    )

    # The pairing without its own signature checks the profile's.
    assert request_policy_cameras(f"127.0.0.1:{port}") == {
        _key(FRANKA_JOINT_ABSOLUTE): frozenset({"agentview"})
    }


class _SlicingSession:
    """A session whose model answers with zeros as wide as the action of the observation's robot.

    The joint-position robot reports `joint_pos` and takes 8 values. The end-effector
    robot reports only `ee_pose` and takes 7.
    """

    def reset(self) -> None:
        pass

    def infer(self, observation: Observation) -> Action:
        width = 8 if "joint_pos" in observation.state else 7
        return Action(values=np.zeros(width, dtype=np.float32))

    def close(self) -> None:
        pass


def _launch(pairings: list[Pairing]) -> int:
    """Serve `pairings` on a free port in a background thread, and return the port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    listening = threading.Event()
    threading.Thread(
        target=launch_server,
        args=(pairings,),
        kwargs={
            "host": "127.0.0.1",
            "port": port,
            "on_event": lambda event: event.startswith("listening on") and listening.set(),
        },
        daemon=True,
    ).start()
    assert listening.wait(timeout=5), "the server never bound its port"
    return port


def _pairings(spec: Benchmark, names: tuple[str, ...]) -> list[Pairing]:
    """A pairing for each of `names`, each with its own signature, over one loaded model."""
    endpoint = types.SimpleNamespace(signature=_signature(spec), session=_SlicingSession)
    profile = cast(
        "Any",
        types.SimpleNamespace(
            default_weights="weights",
            signature=_signature(spec),
            load=lambda weights, device: endpoint,
        ),
    )
    return [
        Pairing(
            profile,
            spec.for_embodiment(name),
            Pipeline(),
            signature=_signature(spec.for_embodiment(name)),
        )
        for name in names
    ]


def _end_to_end_hooks() -> types.SimpleNamespace:
    """Hooks whose even episodes use the joint-position robot and succeed at the second step."""

    def observation(embodiment: str) -> Observation:
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        if embodiment == "franka_joint_absolute":
            return Observation(
                sensors={"agentview": image},
                state={
                    "joint_pos": np.zeros(8, dtype=np.float32),
                    "ee_pose": np.zeros(6, dtype=np.float32),
                },
            )
        return Observation(
            sensors={"agentview": image, "wrist": image},
            state={"ee_pose": np.zeros(9, dtype=np.float32)},
        )

    def on_reset(config, env, task_config, episode_idx, logger):
        env.embodiment = _by_parity(episode_idx)
        env.steps = 0
        return ResetResult(
            observation(env.embodiment),
            instruction="lift the toy",
            task_id=task_config["task_id"],
            attributes={},
            events=(),
            max_steps=None,
            embodiment=env.embodiment,
        )

    def on_step(config, env, task_config, action, logger):
        env.steps += 1
        env.widths = [*getattr(env, "widths", []), len(action.values)]
        done = env.steps == 2
        return StepResult(observation(env.embodiment), success=done, done=done, events=())

    envs: list[types.SimpleNamespace] = []
    hooks = types.SimpleNamespace(
        on_load=lambda config, task_config, logger: (
            envs.append(types.SimpleNamespace()) or envs[-1]
        ),
        on_reset=on_reset,
        on_step=on_step,
        envs=envs,
    )
    _fill_optional_hooks(hooks)
    return hooks


def test_a_two_embodiment_benchmark_runs_against_a_two_pairing_server(tmp_path):
    config = _client_config(1)
    port = _launch(_pairings(config.spec, config.spec.embodiment_names))
    hooks = _end_to_end_hooks()
    session = _Session(_task(tmp_path, (0, 1)))
    service = make_service(config, hooks)

    cameras = request_policy_cameras(f"127.0.0.1:{port}")
    service.start()
    try:
        Client(config, service, cast("Any", session), f"ws://127.0.0.1:{port}", None).run()
    finally:
        service.stop()

    assert cameras == {
        _key(FRANKA_JOINT_ABSOLUTE): frozenset({"agentview"}),
        _key(FRANKA_EE_DELTA): frozenset({"agentview", "wrist"}),
    }
    ((records, _),) = session.completed
    assert [(record.success, record.attributes["embodiment"]) for record in records] == [
        (True, "franka_joint_absolute"),
        (True, "franka_ee_delta"),
    ]
    (env,) = hooks.envs
    assert env.widths == [8, 8, 7, 7]


def test_a_server_without_a_pairing_for_one_embodiment_fails_the_run_at_start_up(tmp_path):
    config = _client_config(1)
    port = _launch(_pairings(config.spec, ("franka_joint_absolute",)))
    hooks = _end_to_end_hooks()
    session = _Session(_task(tmp_path, (0, 1)))
    service = make_service(config, hooks)

    service.start()
    try:
        with pytest.raises(RuntimeError, match="rejected the pairing with franka_ee_delta"):
            Client(config, service, cast("Any", session), f"127.0.0.1:{port}", None).run()
    finally:
        service.stop()

    assert hooks.envs == []
    assert session.completed == []


# A benchmark on an older SDK reads only the `signature` of the reply.


class _TwoArmSession:
    """A session whose model answers with the 14 zeros of two arms."""

    def reset(self) -> None:
        pass

    def infer(self, observation: Observation) -> Action:
        return Action(values=np.zeros(14, dtype=np.float32))

    def close(self) -> None:
        pass


def test_a_benchmark_that_reads_only_the_signature_pairs_with_a_two_arm_pairing():
    arm = _client_config(1).spec.for_embodiment("franka_joint_absolute")
    cameras = [
        agentview((4, 4, 3)),
        wrist((4, 4, 3)),
        Camera(name=CameraName.RIGHT_WRIST, shape=(4, 4, 3), mount=Mount.WRIST),
    ]
    two_arms = Benchmark(name="ladder", embodiment=TWO_FRANKAS, sensors=cameras)
    endpoint = types.SimpleNamespace(signature=_signature(arm), session=_TwoArmSession)
    profile = cast(
        "Any",
        types.SimpleNamespace(
            default_weights="weights",
            signature=_signature(arm),
            load=lambda weights, device: endpoint,
        ),
    )
    two_arm_signature = PolicySignature(
        action_space=TWO_FRANKAS.action,
        proprioception=TWO_FRANKAS.proprioception,
        cameras=cameras,
        instruction=True,
    )
    port = _launch(
        [
            Pairing(profile, arm, Pipeline()),
            Pairing(profile, two_arms, Pipeline(), signature=two_arm_signature),
        ]
    )
    with socket.create_connection(("127.0.0.1", port)) as sock:
        channel = FrameChannel.from_socket(sock)
        channel.send(FrameType.GET_SIGNATURE, {})
        reply = channel.recv()
    assert reply is not None
    read = {camera["name"] for camera in reply["payload"]["signature"]["cameras"]}

    # The older benchmark renders only the cameras of `signature`, and the policy then
    # checks the pairing on its hello.
    narrowed = two_arms.with_sensors({CameraName(camera) for camera in read})
    connection = _ClientPolicyConnection(f"127.0.0.1:{port}", narrowed, "raw")
    connection.close()

    assert read == {"agentview", "wrist", "right_wrist"}


# Each gripper of a robot with two arms grasps with its own finger pads.


def _two_arm_config(pads: list[dict[str, Any]], simulator: dict[str, Any]) -> dict[str, Any]:
    """A raw config of two Pandas, with `pads` and the Genesis `simulator`."""
    raw = _raw_config({"type": "single"})
    raw["spec"] = raw["spec"] | {"embodiment": TWO_FRANKAS.model_dump(mode="json")}
    raw["simulator"] = simulator
    raw["replay"]["finger_pads"] = pads
    return raw


_SECOND_ROBOT = {
    "robot": "agents.1.robot",
    "arm_joints": ["joint1"],
    "gripper_joints": ["finger_joint1", "finger_joint2"],
    "touch_links": {"hand_1": "gripper"},
}
_SECOND_PADS = [
    {"body": "left_finger_1", "offset": [0.0, 0.0, 0.05]},
    {"body": "right_finger_1", "offset": [0.0, 0.0, 0.05]},
]


_SEVERAL_ROBOTS = _GENESIS | {"other_robots": [_SECOND_ROBOT]}
_TWO_PAIRS = [*_PADS, *_SECOND_PADS]


@pytest.mark.parametrize(
    ("scene", "pads", "refusal"),
    [
        (_GENESIS, [], None),
        (_GENESIS, _PADS, None),
        (_GENESIS, _TWO_PAIRS, None),
        (_GENESIS, [*_TWO_PAIRS, *_PADS], "lists 3 pairs for the 2 grippers"),
        (_SEVERAL_ROBOTS, [], "needs a pair for each gripper"),
        (_SEVERAL_ROBOTS, _PADS, "needs a pair for each gripper"),
        (_SEVERAL_ROBOTS, _TWO_PAIRS, None),
    ],
    ids=[
        "one robot, no pads",
        "one robot, one pair",
        "one robot, a pair for each gripper",
        "one robot, three pairs",
        "two robots, no pads",
        "two robots, one pair",
        "two robots, a pair for each gripper",
    ],
)
def test_the_config_takes_the_pairs_of_pads_that_suit_its_scene(scene, pads, refusal):
    raw = _two_arm_config(pads, scene)

    if refusal is None:
        assert len(BenchmarkConfig.model_validate(raw).replay.finger_pads) == len(pads)
    else:
        with pytest.raises(ValidationError, match=refusal):
            BenchmarkConfig.model_validate(raw)


def test_the_config_refuses_an_embodiments_pads_that_do_not_suit_its_scene():
    raw = _several_config()
    two_arms = _arm_entry() | {"embodiment": _two_arm_embodiment(), "action_range": None}
    raw["spec"] = _spec([_arm_entry(), two_arms])
    raw["embodiments"] = {
        TWO_FRANKAS.name: {
            "replay": {"finger_pads": _PADS},
            "simulator": {"other_robots": [_SECOND_ROBOT]},
        }
    }

    with pytest.raises(ValidationError, match="needs a pair for each gripper"):
        BenchmarkConfig.model_validate(raw)


def _two_arm_embodiment() -> dict[str, Any]:
    return TWO_FRANKAS.model_dump(mode="json")


def test_the_config_refuses_an_odd_number_of_finger_pads():
    raw = _raw_config({"type": "single"})
    raw["replay"]["finger_pads"] = _PADS[:1]

    with pytest.raises(ValidationError, match="two pads for each gripper, and lists 1"):
        BenchmarkConfig.model_validate(raw)


class _TwoArmPadSimulator(_PadSimulator):
    """A simulator whose two grippers each report their own pair of pads."""

    def replay_finger_pads(self):
        return ("left_pad", "right_pad", "left_pad_1", "right_pad_1")


class _ShutTwoArms(_Policy):
    """Tells both grippers to close at every step."""

    def infer(self, observation):
        return Action(values=np.full(14, -1.0, dtype=np.float32))


def test_each_gripper_grasps_only_what_both_of_its_own_pads_touch(tmp_path, monkeypatch):
    def on_reset(config, env, task_config, episode_idx, logger):
        return ResetResult(
            _observation(0),
            instruction="lift the toy",
            task_id=task_config["task_id"],
            attributes={},
            events=(),
            max_steps=None,
        )

    def on_step(config, env, task_config, action, logger):
        env.steps = getattr(env, "steps", 0) + 1
        touching = tuple(
            GripperTouchingEvent(gripper=gripper, object="toy", is_active=True)
            for gripper in ("0", "1")
        )
        done = env.steps == 3
        return StepResult(_observation(0), success=done, done=done, events=touching)

    hooks = types.SimpleNamespace(
        on_load=lambda config, task_config, logger: types.SimpleNamespace(),
        on_reset=on_reset,
        on_step=on_step,
    )
    raw = _raw_config({"type": "single"})
    raw["spec"] = raw["spec"] | {"embodiment": TWO_FRANKAS.model_dump(mode="json")}
    simulator = _TwoArmPadSimulator()
    # Only the second gripper's pads pinch the toy.
    simulator.pad_contacts = [frozenset({("left_pad_1", "toy"), ("right_pad_1", "toy")})] * 3
    session = _Session(_task(tmp_path, (0,)))

    _run_client(
        BenchmarkConfig.model_validate(raw),
        hooks,
        session,
        monkeypatch,
        _ShutTwoArms,
        simulator=simulator,
    )

    ((_, artifacts),) = session.completed
    grasps = [
        (event.gripper, event.is_active)
        for step in read_replay_log(artifacts[0][0]).steps
        for event in step.events
        if isinstance(event, GraspedEvent)
    ]
    assert grasps == [("1", True)]


def test_the_config_refuses_a_second_robots_hand_that_the_spec_does_not_declare():
    raw = _several_config()
    raw["simulator"] = {
        **_GENESIS,
        "other_robots": [
            {
                "robot": "agent.agents.1.robot",
                "arm_joints": ["joint1"],
                "gripper_joints": [],
                "touch_links": {"palm": {"hand": "1", "thumb": False}},
            }
        ],
    }

    with pytest.raises(ValidationError, match=r"names the hands \['1'\]"):
        BenchmarkConfig.model_validate(raw)
