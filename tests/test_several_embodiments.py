"""Tests for a benchmark version whose tasks use several embodiments."""

from __future__ import annotations

import types
from typing import Any

import pytest
from pydantic import ValidationError

from manifold.benchmark import BenchmarkConfig, ResetResult, StepResult, _client
from manifold.benchmark._client import _ClientPolicyConnection
from manifold.benchmark._service import make_service
from manifold.benchmark.simulators.genesis import GenesisSimulator
from manifold.core.benchmark import Benchmark
from manifold.replay import EpisodeStartedEvent, read_replay_log
from manifold.wire import FrameType
from tests._robots import FRANKA_EE_DELTA, FRANKA_JOINT_ABSOLUTE
from tests.test_benchmark_runtime import (
    _LOGGER,
    _observation,
    _Policy,
    _raw_config,
    _run_client,
    _Session,
    _task,
)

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
