from __future__ import annotations

import dataclasses
import json
import logging
import socket
import sys
import threading
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from pydantic import ValidationError

from manifold.benchmark import (
    BenchmarkConfig,
    HooksError,
    ResetResult,
    StepResult,
    WorkerTask,
    _client,
    load_config,
)
from manifold.benchmark.__main__ import _log_by_level, _render_only_policy_cameras, main
from manifold.benchmark._client import (
    Client,
    _ClientPolicyConnection,
    _upright_image_pipeline,
    request_policy_cameras,
    robot_key,
)
from manifold.benchmark._recorder import _boxed, _plot_name, _ReplayRecorder
from manifold.benchmark._service import _log_unsupported_versions, make_service
from manifold.benchmark.hooks import _check_hooks, _fill_optional_hooks
from manifold.benchmark.simulators import Simulator, make_simulator
from manifold.core.benchmark import Benchmark
from manifold.core.conventions import GripperFormat
from manifold.core.embodiment import (
    CompositeActionSpace,
    EndEffectorType,
    JointActionSpace,
    UnifiedActionSpace,
)
from manifold.core.sensor import Camera, CameraOrientation, ChannelOrder
from manifold.core.values import Action, Observation
from manifold.replay import (
    FailureEvent,
    FailureType,
    GraspedEvent,
    GripperCommandedEvent,
    GripperTouchingEvent,
    NavigatingEvent,
    NoteEvent,
    OnEvent,
    ReplayMesh,
    ReplayPose,
    ReplaySceneBody,
    ReplaySceneBodyRole,
    ReplayScenePart,
    RerunScalar,
    RerunTab,
    Severity,
    TouchingEvent,
    TurnedOnEvent,
    read_replay_log,
    replay_log_path,
)
from manifold.sensors import CameraName
from manifold.wire import FrameChannel, FrameType, bridge
from tests._robots import (
    DROID_JOINT_ABSOLUTE,
    FRANKA_EE_DELTA,
    FRANKA_JOINT_ABSOLUTE,
    PANDA_OMRON_WHOLE_BODY,
)


def _key(robot) -> str:
    """The key under which `request_policy_cameras` lists `robot`."""
    return robot_key(robot.model_dump(mode="json"))


if TYPE_CHECKING:
    from manifold.benchmark import WorkerSession
    from manifold.benchmark._live_view import LiveViewPublisher

# A logger to pass where a test calls the Service without the Client.
_LOGGER = logging.LoggerAdapter(logging.getLogger("test"))

_SPEC = {
    "name": "toy",
    "embodiment": FRANKA_JOINT_ABSOLUTE.model_dump(mode="json"),
    "sensors": [{"name": "agentview", "shape": [4, 4, 3]}],
    "instruction": True,
}


def _raw_config(service: dict[str, Any], num_envs: int = 1, max_steps: int | None = 5) -> dict:
    return {
        "benchmark": {"version": "0.0.1", "rubric": "rubric.json"},
        "upstream": {
            "repo": "https://example.com/toy",
            "commit": "abc",
            "patches": [],
            "path": "/opt/upstream",
            "data": "/data/toy",
        },
        "service": service,
        "extras": {},
        "env": {"num_envs": num_envs},
        "run": {"seed": 0, "max_steps": max_steps, "step_seconds": 0.05, "image_format": "jpeg"},
        "simulator": None,
        "replay": {"cameras": ["agentview"], "finger_pads": []},
        "spec": _SPEC,
    }


def _config(
    service: dict[str, Any], num_envs: int = 1, max_steps: int | None = 5
) -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(_raw_config(service, num_envs, max_steps))


def _observation(value: float) -> Observation:
    return Observation(
        sensors={"agentview": np.full((4, 4, 3), int(value) % 255, dtype=np.uint8)},
        state={"joint_pos": np.full(14, value, dtype=np.float32)},
    )


def _task(tmp_path: Path, indices: tuple[int, ...]) -> WorkerTask:
    return WorkerTask(
        item_id="item",
        attempt_id="attempt",
        task_id="toy/clean",
        task_config={"task_id": "toy/clean", "seed": 0, "num_envs": len(indices)},
        episode_indices=indices,
        output_dir=tmp_path,
    )


def _action(value: float) -> Action:
    return Action(values=np.full(14, value, dtype=np.float32))


# Checks of the config file and the hooks file.


def test_a_config_file_loads_into_a_benchmark_config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_raw_config({"type": "batched", "reset_together": True}, 2)))
    config = load_config(path)
    assert config.service.type == "batched"
    assert config.env.num_envs == 2


def test_a_config_changes_only_the_values_that_it_lists_in_the_config_that_it_extends(
    tmp_path,
):
    (tmp_path / "config-base.json").write_text(json.dumps(_raw_config({"type": "single"})))
    leaf = {
        "extends": "config-base.json",
        "run": {"max_steps": 9},
        "extras": {"suite": "kitchen"},
    }
    (tmp_path / "config-leaf.json").write_text(json.dumps(leaf))

    config = load_config(tmp_path / "config-leaf.json")

    assert config.run.max_steps == 9
    assert config.run.step_seconds == 0.05
    assert config.extras == {"suite": "kitchen"}
    assert config.spec.name == "toy"


def test_a_null_in_a_config_removes_the_key_from_the_config_that_it_extends(tmp_path):
    base = _raw_config({"type": "single"})
    base["extras"] = {"suite": "kitchen", "tasks": 2}
    (tmp_path / "config-base.json").write_text(json.dumps(base))
    leaf = {"extends": "config-base.json", "extras": {"tasks": None}}
    (tmp_path / "config-leaf.json").write_text(json.dumps(leaf))

    assert load_config(tmp_path / "config-leaf.json").extras == {"suite": "kitchen"}


def test_configs_that_extend_each_other_in_a_loop_are_refused(tmp_path):
    (tmp_path / "config-a.json").write_text(json.dumps({"extends": "config-b.json"}))
    (tmp_path / "config-b.json").write_text(json.dumps({"extends": "config-a.json"}))

    with pytest.raises(ValueError, match="in a loop"):
        load_config(tmp_path / "config-a.json")


def test_a_config_takes_no_key_that_it_does_not_list():
    raw = _raw_config({"type": "single"})
    raw["run"]["episodes"] = 3
    with pytest.raises(ValidationError, match="episodes"):
        BenchmarkConfig.model_validate(raw)


def test_reset_together_is_only_for_a_batched_service():
    with pytest.raises(ValidationError, match="reset_together"):
        _config({"type": "single", "reset_together": True})


def test_replay_cameras_must_be_sensors():
    raw = _raw_config({"type": "single"})
    raw["replay"]["cameras"] = ["wrist"]
    with pytest.raises(ValidationError, match="wrist"):
        BenchmarkConfig.model_validate(raw)


def test_the_spec_is_an_sdk_benchmark():
    benchmark = _config({"type": "single"}).spec
    assert benchmark.name == "toy"
    assert benchmark.embodiment.action.expected_length() == 8


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda spec: spec.pop("instruction"), "lacks \\['instruction'\\]"),
        (lambda spec: spec.pop("sensors"), "lacks \\['sensors'\\]"),
        (lambda spec: spec.update(cameras=[]), "unknown keys \\['cameras'\\]"),
    ],
)
def test_the_spec_must_have_each_key_of_a_benchmark_whose_default_states_a_value(change, message):
    raw = _raw_config({"type": "single"})
    raw["spec"] = dict(raw["spec"])
    change(raw["spec"])
    with pytest.raises(ValidationError, match=message):
        BenchmarkConfig.model_validate(raw)


def test_the_spec_must_not_state_a_value_of_run():
    raw = _raw_config({"type": "single"})
    raw["spec"] = {**raw["spec"], "step_seconds": 0.1}
    with pytest.raises(ValidationError, match="spec states \\['step_seconds'\\], which the config"):
        BenchmarkConfig.model_validate(raw)


def test_the_spec_carries_the_step_period_step_limit_and_image_format_from_run():
    spec = _config({"type": "single"}, max_steps=None).spec
    assert (spec.step_seconds, spec.max_steps, spec.image_format) == (0.05, None, "jpeg")
    assert _config({"type": "single"}, max_steps=5).spec.max_steps == 5


def test_the_spec_may_leave_out_the_action_range():
    assert "action_range" not in _SPEC
    assert _config({"type": "single"}).spec.action_range is None
    raw = _raw_config({"type": "single"})
    raw["spec"] = {**raw["spec"], "action_range": {"low": [-1.0] * 8, "high": [1.0] * 8}}
    spec = BenchmarkConfig.model_validate(raw).spec
    assert spec.action_range is not None
    assert spec.action_range.high == (1.0,) * 8


def test_the_spec_may_leave_out_the_gpu_architectures():
    assert "gpu_architectures" not in _SPEC
    assert _config({"type": "single"}).spec.gpu_architectures is None
    raw = _raw_config({"type": "single"})
    raw["spec"] = {**raw["spec"], "gpu_architectures": ["sm_86", "compute_86"]}
    spec = BenchmarkConfig.model_validate(raw).spec
    assert spec.gpu_architectures == ("sm_86", "compute_86")


def test_the_hello_leaves_out_the_gpu_architectures_and_end_effectors(monkeypatch):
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
    raw = _raw_config({"type": "single"})
    raw["spec"] = {
        **raw["spec"],
        "gpu_architectures": ["sm_86"],
        "embodiment": {
            **raw["spec"]["embodiment"],
            "end_effectors": [{"name": "0", "end_effector_type": "gripper"}],
        },
    }
    benchmark = BenchmarkConfig.model_validate(raw).spec

    _ClientPolicyConnection("policy:9000", benchmark, "raw")

    ((frame_type, payload),) = sent
    assert frame_type is FrameType.HELLO
    assert "gpu_architectures" not in payload["benchmark"]
    assert "end_effectors" not in payload["benchmark"]["embodiment"]
    assert payload["benchmark"]["embodiment"]["name"] == benchmark.embodiment.name


def test_a_hooks_file_must_define_its_services_hooks():
    with pytest.raises(HooksError, match="must define on_reset"):
        _check_hooks(
            types.SimpleNamespace(on_load=lambda config, task_config, logger: None), "single"
        )


def test_a_hook_must_take_its_arguments():
    hooks = types.SimpleNamespace(
        on_load=lambda config, logger: None,
        on_reset=lambda config, env, task_config, episode_idx, logger: None,
        on_step=lambda config, env, task_config, action, logger: None,
    )
    with pytest.raises(HooksError, match="on_load must take"):
        _check_hooks(hooks, "single")


# The two Service types.


def _single_hooks() -> types.SimpleNamespace:
    """An episode that succeeds once the action's first value reaches 3."""

    def on_reset(config, env, task_config, episode_idx, logger):
        env.value = float(episode_idx)
        return ResetResult(
            _observation(env.value),
            instruction="lift the toy",
            task_id=task_config["task_id"],
            attributes={},
            events=(),
            max_steps=None,
        )

    def on_step(config, env, task_config, action, logger):
        env.value += 1
        success = bool(action.values[0] >= 3)
        return StepResult(_observation(env.value), success=success, done=success, events=())

    return types.SimpleNamespace(
        env_key=lambda config, task_config, logger: None,
        on_load=lambda config, task_config, logger: types.SimpleNamespace(),
        on_reset=on_reset,
        on_step=on_step,
    )


def test_a_single_service_moves_an_env_with_its_hooks(tmp_path):
    service = make_service(_config({"type": "single"}), _single_hooks())
    service.load(_task(tmp_path, (0,)))
    reset = service.reset({0: 7}, {0: _LOGGER})
    assert float(reset[0].observation.state["joint_pos"][0]) == 7.0
    assert service.step({0: _action(1)}, {0: _LOGGER})[0].done is False
    ended = service.step({0: _action(3)}, {0: _LOGGER})[0]
    assert ended.success is True
    assert ended.done is True


def test_each_hook_gets_the_config_and_the_tasks_config(tmp_path):
    seen = []
    hooks = _single_hooks()
    on_step = hooks.on_step

    def step(config, env, task_config, action, logger):
        seen.append((config, task_config))
        return on_step(config, env, task_config, action, logger)

    hooks.on_step = step
    config = _config({"type": "single"})
    task = _task(tmp_path, (0,))
    service = make_service(config, hooks)
    service.load(task)
    service.reset({0: 0}, {0: _LOGGER})
    service.step({0: _action(0)}, {0: _LOGGER})
    assert seen == [(config, task.task_config)]


def test_a_batched_service_steps_all_envs_in_one_call(tmp_path):
    calls = []

    def on_step(config, env, task_config, env_ids, actions, loggers):
        calls.append(list(env_ids))
        return [StepResult(_observation(0), success=True, done=True, events=()) for _ in env_ids]

    hooks = types.SimpleNamespace(
        env_key=lambda config, task_config, logger: None,
        on_load=lambda config, task_config, logger: object(),
        on_reset=lambda config, env, env_id, task_config, episode_idx, logger: ResetResult(
            _observation(episode_idx),
            instruction="lift the toy",
            task_id="toy/clean",
            attributes={},
            events=(),
            max_steps=None,
        ),
        on_step=on_step,
    )
    service = make_service(_config({"type": "batched", "reset_together": False}, 2), hooks)
    service.load(_task(tmp_path, (0, 1)))
    service.reset({0: 0, 1: 1}, {0: _LOGGER, 1: _LOGGER})
    service.step({0: _action(0), 1: _action(0)}, {0: _LOGGER, 1: _LOGGER})
    assert calls == [[0, 1]]


# The Client, run against a fake task session and a fake policy.


class _Session:
    def __init__(self, task: WorkerTask) -> None:
        self._task: WorkerTask | None = task
        self.completed: list[tuple[list, dict]] = []

    def claim(self) -> WorkerTask | None:
        task, self._task = self._task, None
        return task

    def complete(self, task, records, artifacts) -> None:
        self.completed.append((list(records), dict(artifacts)))


class _Policy:
    """Stands in for the Client's policy connection: answers with the first value plus 1."""

    def __init__(self, address: str, benchmark: object, image_format: str) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def infer(self, observation: Observation) -> Action:
        return _action(float(observation.state["joint_pos"][0]) + 1)

    def close(self) -> None:
        pass


def _run_client(
    config, hooks, session, monkeypatch, policy=_Policy, simulator=None, live_view=None
) -> list:
    policies: list = []

    def connect(*args, **kwargs):
        policies.append(policy(*args, **kwargs))
        return policies[-1]

    monkeypatch.setattr("manifold.benchmark._client._ClientPolicyConnection", connect)
    # `load_hooks` fills in the optional hooks that a hooks file leaves out.
    _fill_optional_hooks(hooks)
    service = make_service(config, hooks)
    service.simulator = simulator
    # `main` starts the Service before the Client runs and stops it after.
    try:
        service.start()
        Client(
            config,
            service,
            cast("WorkerSession", session),
            "test:0",
            cast("LiveViewPublisher", live_view),
        ).run()
    finally:
        service.stop()
    return policies


def test_the_client_runs_a_tasks_episodes_and_reports_them(tmp_path, monkeypatch):
    config = _config({"type": "single"}, num_envs=2)
    session = _Session(_task(tmp_path, (0, 1, 2)))
    policies = _run_client(config, _single_hooks(), session, monkeypatch)

    ((records, artifacts),) = session.completed
    assert [record.episode_idx for record in records] == [0, 1, 2]
    assert all(record.success for record in records)
    assert sum(policy.resets for policy in policies) == 3
    log = read_replay_log(artifacts[0][0])
    assert len(log.steps) == records[0].steps + 1


def test_the_client_ends_an_episode_at_max_steps(tmp_path, monkeypatch):
    config = _config({"type": "single"}, max_steps=1)
    session = _Session(_task(tmp_path, (0,)))

    class _Stuck(_Policy):
        def infer(self, observation):
            return _action(0)

    _run_client(config, _single_hooks(), session, monkeypatch, policy=_Stuck)
    ((records, _),) = session.completed
    assert (records[0].success, records[0].steps) == (False, 1)


def test_a_tasks_own_step_limit_ends_its_episode(tmp_path, monkeypatch):
    config = _config({"type": "single"}, max_steps=None)
    session = _Session(_task(tmp_path, (0,)))
    hooks = _single_hooks()
    on_reset = hooks.on_reset

    def reset(config, env, task_config, episode_idx, logger):
        return dataclasses.replace(
            on_reset(config, env, task_config, episode_idx, logger), max_steps=2
        )

    hooks.on_reset = reset

    class _Stuck(_Policy):
        def infer(self, observation):
            return _action(0)

    _run_client(config, hooks, session, monkeypatch, policy=_Stuck)
    ((records, _),) = session.completed
    assert (records[0].success, records[0].steps) == (False, 2)


def test_a_void_episode_runs_again_from_a_new_reset_and_keeps_one_record(tmp_path, monkeypatch):
    config = _config({"type": "single"})
    session = _Session(_task(tmp_path, (0, 1)))
    hooks = _single_hooks()
    on_reset, on_step = hooks.on_reset, hooks.on_step
    resets: list[int] = []

    def reset(config, env, task_config, episode_idx, logger):
        resets.append(episode_idx)
        env.voided = getattr(env, "voided", False)
        return on_reset(config, env, task_config, episode_idx, logger)

    def step(config, env, task_config, action, logger):
        result = on_step(config, env, task_config, action, logger)
        if not env.voided and resets[-1] == 0:
            env.voided = True
            return dataclasses.replace(result, success=False, done=False, void=True)
        return result

    hooks.on_reset, hooks.on_step = reset, step

    policies = _run_client(config, hooks, session, monkeypatch)
    ((records, artifacts),) = session.completed
    assert resets == [0, 0, 1]
    assert [record.episode_idx for record in records] == [0, 1]
    assert all(record.success for record in records)
    assert sum(policy.resets for policy in policies) == 3
    log = read_replay_log(artifacts[0][0])
    assert len(log.steps) == records[0].steps + 1


def test_a_task_fails_when_its_voided_episodes_outnumber_its_episodes(tmp_path, monkeypatch):
    config = _config({"type": "single"})
    session = _Session(_task(tmp_path, (0, 1)))
    hooks = _single_hooks()
    on_step = hooks.on_step
    voids = 0

    def step(config, env, task_config, action, logger):
        nonlocal voids
        voids += 1
        result = on_step(config, env, task_config, action, logger)
        return dataclasses.replace(result, success=False, done=False, void=True)

    hooks.on_step = step

    with pytest.raises(RuntimeError, match="voided more episodes than the task has"):
        _run_client(config, hooks, session, monkeypatch)
    assert voids == 3
    assert session.completed == []


def test_a_tasks_own_step_limit_is_refused_while_the_config_sets_one(tmp_path, monkeypatch):
    config = _config({"type": "single"}, max_steps=5)
    hooks = _single_hooks()
    on_reset = hooks.on_reset

    def reset(config, env, task_config, episode_idx, logger):
        return dataclasses.replace(
            on_reset(config, env, task_config, episode_idx, logger), max_steps=2
        )

    hooks.on_reset = reset

    with pytest.raises(ValueError, match=r"set run\.max_steps to null"):
        _run_client(config, hooks, _Session(_task(tmp_path, (0,))), monkeypatch)


def test_the_service_starts_the_simulator_once_and_the_envs_for_each_task(tmp_path, monkeypatch):
    calls: list[str] = []
    hooks = _single_hooks()
    hooks.on_start = lambda config, logger: calls.append("start")
    on_load = hooks.on_load

    def load(config, task_config, logger):
        calls.append("load")
        return on_load(config, task_config, logger)

    hooks.on_load = load
    hooks.on_unload = lambda config, env, logger: calls.append("unload")
    hooks.on_stop = lambda config, logger: calls.append("stop")

    class _TwoTasks(_Session):
        def __init__(self) -> None:
            super().__init__(_task(tmp_path, (0,)))
            self._tasks = [_task(tmp_path, (0,)), _task(tmp_path, (1,))]

        def claim(self) -> WorkerTask | None:
            return self._tasks.pop(0) if self._tasks else None

    config = _config({"type": "single"})
    _run_client(config, hooks, _TwoTasks(), monkeypatch)
    assert calls == ["start", "load", "unload", "load", "unload", "stop"]


def test_the_service_stops_after_on_start_raises(tmp_path, monkeypatch):
    calls: list[str] = []
    hooks = _single_hooks()

    def start(config, logger):
        raise RuntimeError("on_start failed")

    hooks.on_start = start
    hooks.on_stop = lambda config, logger: calls.append("stop")

    with pytest.raises(RuntimeError, match="on_start failed"):
        _run_client(
            _config({"type": "single"}), hooks, _Session(_task(tmp_path, (0,))), monkeypatch
        )
    assert calls == ["stop"]


def test_the_simulator_stops_after_on_stop_raises(tmp_path, monkeypatch):
    class _StopCounter(_Simulator):
        def __init__(self) -> None:
            super().__init__()
            self.stops = 0

        def stop(self) -> None:
            self.stops += 1

    simulator = _StopCounter()
    hooks = _single_hooks()

    def stop(config, logger):
        raise RuntimeError("on_stop failed")

    hooks.on_stop = stop

    with pytest.raises(RuntimeError, match="on_stop failed"):
        _run_client(
            _config({"type": "single"}),
            hooks,
            _Session(_task(tmp_path, (0,))),
            monkeypatch,
            simulator=simulator,
        )
    assert simulator.stops == 1


def test_the_service_keeps_the_env_while_env_key_is_the_same(tmp_path, monkeypatch):
    calls: list[str] = []
    hooks = _single_hooks()
    on_load = hooks.on_load

    def load(config, task_config, logger):
        calls.append(f"load {task_config['task_id']}")
        return on_load(config, task_config, logger)

    hooks.env_key = lambda config, task_config, logger: task_config["task_id"]
    hooks.on_load = load
    hooks.on_unload = lambda config, env, logger: calls.append("unload")
    hooks.on_stop = lambda config, logger: calls.append("stop")

    class _ThreeTasks(_Session):
        def __init__(self) -> None:
            super().__init__(_task(tmp_path, (0,)))
            self._tasks = [
                dataclasses.replace(
                    _task(tmp_path, (index,)),
                    task_config={"task_id": task_id, "seed": 0, "num_envs": 1},
                )
                for index, task_id in enumerate(("toy/clean", "toy/clean", "toy/stack"))
            ]

        def claim(self) -> WorkerTask | None:
            return self._tasks.pop(0) if self._tasks else None

    _run_client(_config({"type": "single"}), hooks, _ThreeTasks(), monkeypatch)
    assert calls == ["load toy/clean", "unload", "load toy/stack", "unload", "stop"]


def test_the_client_puts_the_reset_instruction_on_each_observation(tmp_path, monkeypatch):
    sent: list[str | None] = []

    class _InstructionPolicy(_Policy):
        def infer(self, observation: Observation) -> Action:
            sent.append(observation.instruction)
            return super().infer(observation)

    session = _Session(_task(tmp_path, (0,)))
    _run_client(
        _config({"type": "single"}), _single_hooks(), session, monkeypatch, _InstructionPolicy
    )
    # The hooks' observations carry no instruction, and the episode takes 3 steps.
    assert sent == ["lift the toy"] * 3


def test_a_step_that_returns_an_instruction_changes_it_for_the_later_observations(
    tmp_path, monkeypatch
):
    sent: list[str | None] = []
    hooks = _single_hooks()
    on_step = hooks.on_step

    def step(config, env, task_config, action, logger):
        result = on_step(config, env, task_config, action, logger)
        if action.values[0] == 1:
            return dataclasses.replace(result, instruction="find the cup")
        return result

    hooks.on_step = step

    class _InstructionPolicy(_Policy):
        def infer(self, observation: Observation) -> Action:
            sent.append(observation.instruction)
            return super().infer(observation)

    session = _Session(_task(tmp_path, (0,)))
    _run_client(_config({"type": "single"}), hooks, session, monkeypatch, _InstructionPolicy)
    # The second step returns the new instruction, and the episode takes 3 steps.
    assert sent == ["lift the toy", "find the cup", "find the cup"]


def test_a_message_that_the_hooks_log_is_written_once_in_an_episode(tmp_path, monkeypatch, caplog):
    hooks = _single_hooks()
    on_step = hooks.on_step

    def step(config, env, task_config, action, logger):
        logger.warning("goal predicates unreadable")
        return on_step(config, env, task_config, action, logger)

    hooks.on_step = step
    session = _Session(_task(tmp_path, (0, 1)))
    with caplog.at_level(logging.WARNING, logger="manifold.benchmark.hooks"):
        _run_client(_config({"type": "single"}), hooks, session, monkeypatch)

    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "manifold.benchmark.hooks"
    ] == [
        "env 0 episode 0: goal predicates unreadable",
        "env 0 episode 1: goal predicates unreadable",
    ]
    ((_, artifacts),) = session.completed
    notes = [
        (index, event)
        for index, step in enumerate(read_replay_log(artifacts[0][0]).steps)
        for event in step.events
        if isinstance(event, NoteEvent)
    ]
    assert notes == [(1, NoteEvent(text="goal predicates unreadable", severity=Severity.WARN))]


def test_the_hooks_outside_an_episode_log_with_the_container_or_the_task_in_front(
    tmp_path, monkeypatch, caplog
):
    hooks = _single_hooks()
    on_load = hooks.on_load

    def load(config, task_config, logger):
        logger.info("built the env")
        return on_load(config, task_config, logger)

    hooks.on_start = lambda config, logger: logger.info("started")
    hooks.on_load = load
    with caplog.at_level(logging.INFO, logger="manifold.benchmark.hooks"):
        _run_client(
            _config({"type": "single"}), hooks, _Session(_task(tmp_path, (0,))), monkeypatch
        )

    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "manifold.benchmark.hooks"
    ] == ["started", "task toy/clean: built the env"]


def test_the_client_records_each_fact_when_it_changes(tmp_path, monkeypatch):
    def facts(value):
        return (
            TurnedOnEvent(object="stove", is_active=True),
            OnEvent(object="bowl", reference="plate", is_active=value >= 2),
        )

    def on_reset(config, env, task_config, episode_idx, logger):
        env.value = float(episode_idx)
        return ResetResult(
            _observation(env.value),
            instruction="lift the toy",
            task_id=task_config["task_id"],
            attributes={},
            events=facts(env.value),
            max_steps=None,
        )

    def on_step(config, env, task_config, action, logger):
        env.value += 1
        success = bool(action.values[0] >= 3)
        return StepResult(
            _observation(env.value),
            success=success,
            done=success,
            events=facts(env.value),
        )

    hooks = types.SimpleNamespace(
        on_load=lambda config, task_config, logger: types.SimpleNamespace(),
        on_reset=on_reset,
        on_step=on_step,
    )
    session = _Session(_task(tmp_path, (0,)))
    _run_client(_config({"type": "single"}), hooks, session, monkeypatch)

    ((_, artifacts),) = session.completed
    log = read_replay_log(artifacts[0][0])
    recorded = [
        (index, type(event).__name__, event.is_active)
        for index, step in enumerate(log.steps)
        for event in step.events
        if isinstance(event, (TurnedOnEvent, OnEvent))
    ]
    assert recorded == [(0, "TurnedOnEvent", True), (2, "OnEvent", True)]


class _Gripper(_Policy):
    """Answers with the gripper open, then shut, then open: 1, 0, 1 in a binary gripper."""

    def __init__(self, address: str, benchmark: object, image_format: str) -> None:
        super().__init__(address, benchmark, image_format)
        self._commands = iter([1.0, 0.0, 1.0])

    def infer(self, observation: Observation) -> Action:
        values = np.zeros(8, dtype=np.float32)
        values[:7] = 0.5
        values[7] = next(self._commands)
        return Action(values=values)


def _touching_hooks() -> types.SimpleNamespace:
    """An episode of three steps in which the gripper touches the toy from step 1."""

    def on_reset(config, env, task_config, episode_idx, logger):
        env.value = 0.0
        return ResetResult(
            _observation(env.value),
            instruction="lift the toy",
            task_id=task_config["task_id"],
            attributes={"category": "camera"},
            events=(GripperTouchingEvent(gripper="0", object="toy", is_active=False),),
            max_steps=None,
        )

    def on_step(config, env, task_config, action, logger):
        env.value += 1
        done = env.value >= 3
        notes = (NoteEvent(text="sub-task passed"),) if env.value == 2 else ()
        return StepResult(
            _observation(env.value),
            success=done,
            done=done,
            events=(GripperTouchingEvent(gripper="0", object="toy", is_active=True), *notes),
        )

    return types.SimpleNamespace(
        on_load=lambda config, task_config, logger: types.SimpleNamespace(),
        on_reset=on_reset,
        on_step=on_step,
    )


def test_the_replay_records_the_gripper_commands_and_derives_each_grasp(tmp_path, monkeypatch):
    session = _Session(_task(tmp_path, (0,)))
    _run_client(_config({"type": "single"}), _touching_hooks(), session, monkeypatch, _Gripper)

    ((records, artifacts),) = session.completed
    log = read_replay_log(artifacts[0][0])
    assert records[0].attributes == {"category": "camera", "embodiment": "franka_joint_absolute"}
    assert [[type(event).__name__ for event in step.events] for step in log.steps] == [
        ["EpisodeStartedEvent"],
        ["GripperTouchingEvent"],
        ["GripperCommandedEvent", "NoteEvent", "GraspedEvent"],
        ["GripperCommandedEvent", "GraspedEvent", "EpisodeEndedEvent"],
    ]
    assert [step.text.get("events") for step in log.steps] == [
        "episode started [category: camera, embodiment: franka_joint_absolute]: lift the toy",
        None,
        "gripper 0 close at step 2 / [INFO] sub-task passed / grasp: toy by gripper 0 at step 2",
        "gripper 0 open at step 3 / release: toy by gripper 0 at step 3"
        " / episode ended at step 3: SUCCESS",
    ]
    assert [step.scalars["grasp"] for step in log.steps] == [0.0, 0.0, 1.0, 0.0]


class _WholeBodyGripper(_Policy):
    """Answers a PandaOmron whole-body action whose arm opens, shuts, then opens its gripper.

    The arm's 7 values come first, then the base's 3, the torso's 1 and the mode slot.
    """

    def __init__(self, address: str, benchmark: object, image_format: str) -> None:
        super().__init__(address, benchmark, image_format)
        self._commands = iter([-1.0, 1.0, -1.0])

    def infer(self, observation: Observation) -> Action:
        values = np.zeros(12, dtype=np.float32)
        values[:3] = 0.25
        values[6] = next(self._commands)
        values[7:10] = 0.75
        return Action(values=values)


def test_the_replay_reads_the_gripper_from_a_whole_body_actions_arm(tmp_path, monkeypatch):
    raw = _raw_config({"type": "single"})
    raw["spec"] = {**_SPEC, "embodiment": PANDA_OMRON_WHOLE_BODY.model_dump(mode="json")}
    session = _Session(_task(tmp_path, (0,)))
    _run_client(
        BenchmarkConfig.model_validate(raw),
        _touching_hooks(),
        session,
        monkeypatch,
        _WholeBodyGripper,
    )

    ((_, artifacts),) = session.completed
    log = read_replay_log(artifacts[0][0])
    assert [[type(event).__name__ for event in step.events] for step in log.steps] == [
        ["EpisodeStartedEvent"],
        ["GripperTouchingEvent"],
        ["GripperCommandedEvent", "NoteEvent", "GraspedEvent"],
        ["GripperCommandedEvent", "GraspedEvent", "EpisodeEndedEvent"],
    ]
    # The arm's own values, not the base's, are its command.
    assert [step.scalars["gripper/0"] for step in log.steps] == [0.0, -1.0, 1.0, -1.0]
    assert [step.scalars["ee_pos_x"] for step in log.steps] == [0.0, 0.25, 0.25, 0.25]


def test_the_replay_plots_the_action_the_robot_and_the_task(tmp_path, monkeypatch):
    session = _Session(_task(tmp_path, (0,)))
    _run_client(_config({"type": "single"}), _touching_hooks(), session, monkeypatch, _Gripper)

    ((_, artifacts),) = session.completed
    log = read_replay_log(artifacts[0][0])
    groups = {channel.name: (channel.group, channel.row) for channel in log.channels}
    assert log.overview_group == "Action"
    assert groups["gripper/0"] == ("Action", 0)
    assert groups["joint_cmd/6"] == ("Action", 1)
    assert groups["track_j0/commanded"] == ("Robot", None)
    assert groups["facts/toy_gripper_touching_0"] == ("Task", None)
    assert [step.scalars["joint_cmd/0"] for step in log.steps] == [0.0, 0.5, 0.5, 0.5]
    assert [step.scalars["track_j0/observed"] for step in log.steps] == [0.0, 1.0, 2.0, 3.0]
    assert [step.scalars["facts/toy_gripper_touching_0"] for step in log.steps] == [
        0.0,
        1.0,
        1.0,
        1.0,
    ]
    assert [step.scalars["episode_success"] for step in log.steps] == [0.0, 0.0, 0.0, 1.0]


class _Simulator(Simulator):
    """Stands in for a simulator with one cube that moves along x, one step at a time."""

    def __init__(self) -> None:
        self.attached: list[list[int]] = []
        self._x = 0.0
        # The supported versions that a test sets.
        self.supported: dict[str, str] = {}
        # The contacts that each step reports, one set per step, then none.
        self.contacts: list[frozenset[tuple[str, str]]] = []

    @property
    def supported_versions(self) -> dict[str, str]:
        return self.supported

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def attach(self, env, env_ids) -> None:
        self.attached.append(list(env_ids))

    def post_step(self) -> None:
        pass

    def replay_bodies(self, env_id):
        parts = (ReplayScenePart(mesh=ReplayMesh.box([0.1, 0.1, 0.1])),)
        return (ReplaySceneBody(name="cube", parts=parts),)

    def replay_poses(self, env_id):
        self._x += 1.0
        return {
            "cube": ReplayPose(
                position=np.array([self._x, 0.0, 0.0]), orientation=np.array([0.0, 0.0, 0.0, 1.0])
            )
        }

    def replay_extrinsics(self, env_id):
        return {}

    def replay_images(self, env_id):
        return {"egocentric": np.zeros((2, 2, 3), dtype=np.uint8)}

    def replay_contacts(self, env_id):
        return self.contacts.pop(0) if self.contacts else frozenset()

    def replay_scalars(self, env_id, ee_position):
        return [RerunScalar("joint_torques/0", RerunTab.PHYSICS, self._x, None)]


class _PadSimulator(_Simulator):
    """A simulator that reports its finger pads' contacts, one set from `pad_contacts` per step."""

    def __init__(self) -> None:
        super().__init__()
        self.pad_contacts: list[frozenset[tuple[str, str]]] = []

    def replay_finger_pads(self):
        return ("left_pad", "right_pad")

    def replay_contacts(self, env_id):
        return self.pad_contacts.pop(0) if self.pad_contacts else frozenset()


class _ShutGripper(_Gripper):
    """Tells the gripper to open, then to close for the rest of the episode."""

    def __init__(self, address: str, benchmark: object, image_format: str) -> None:
        super().__init__(address, benchmark, image_format)
        self._commands = iter([1.0, 0.0, 0.0])


def _pad_grasps(tmp_path, monkeypatch, pad_contacts, policy=_Gripper) -> list[list[str]]:
    """The event names of each frame of `_touching_hooks`, with pad contacts as listed."""
    simulator = _PadSimulator()
    simulator.pad_contacts = list(pad_contacts)
    session = _Session(_task(tmp_path, (0,)))
    _run_client(
        _config({"type": "single"}),
        _touching_hooks(),
        session,
        monkeypatch,
        policy,
        simulator=simulator,
    )
    ((_, artifacts),) = session.completed
    log = read_replay_log(artifacts[0][0])
    return [[type(event).__name__ for event in step.events] for step in log.steps]


_BOTH_PADS = frozenset({("left_pad", "toy"), ("right_pad", "toy")})


def test_a_gripper_with_pads_grasps_what_both_pads_touch_while_shut(tmp_path, monkeypatch):
    # The gripper is told to close at step 2 and to open at step 3.
    events = _pad_grasps(tmp_path, monkeypatch, [_BOTH_PADS] * 3)

    assert events == [
        ["EpisodeStartedEvent"],
        ["GripperTouchingEvent"],
        ["GripperCommandedEvent", "NoteEvent", "GraspedEvent"],
        ["GripperCommandedEvent", "GraspedEvent", "EpisodeEndedEvent"],
    ]


def test_one_pad_on_an_object_is_no_grasp(tmp_path, monkeypatch):
    # The hooks still say the gripper touches the toy, but only one pad does.
    events = _pad_grasps(tmp_path, monkeypatch, [frozenset({("left_pad", "toy")})] * 3)

    assert "GraspedEvent" not in {name for step in events for name in step}


def test_a_grasp_ends_when_a_pad_lets_go_while_the_gripper_is_still_shut(tmp_path, monkeypatch):
    events = _pad_grasps(
        tmp_path,
        monkeypatch,
        [_BOTH_PADS, _BOTH_PADS, frozenset({("right_pad", "toy")})],
        _ShutGripper,
    )

    # The gripper is still told to close at step 3, so the grasp ends only because the left
    # pad lets go.
    assert [step.count("GraspedEvent") for step in events] == [0, 0, 1, 1]
    assert "GripperCommandedEvent" not in events[3]
    grasps = [
        event.is_active
        for step in read_replay_log(replay_log_path(tmp_path, 0)).steps
        for event in step.events
        if isinstance(event, GraspedEvent)
    ]
    assert grasps == [True, False]


def test_make_simulator_gives_a_mujoco_simulator_the_configs_finger_pads():
    raw = _raw_config({"type": "single"})
    raw["replay"]["finger_pads"] = [
        {"body": "left_finger", "offset": [0.0, 0.0, 0.04]},
        {"body": "right_finger", "offset": [0.0, 0.0, 0.04]},
    ]
    raw["simulator"] = {
        "name": "mujoco",
        "path": "sim",
        "cameras": {},
        "geom_groups": [1],
        "arm_prefix": "robot0_",
        "gripper_prefix": "gripper0_",
        "robot_prefixes": ["robot0_", "gripper0_"],
        "contact_prefixes": ["gripper0_"],
        "object_body_suffix": "_main",
    }

    simulator = make_simulator(BenchmarkConfig.model_validate(raw))

    assert simulator is not None
    assert simulator.replay_finger_pads() == ("left_finger", "right_finger")


def test_a_pads_touches_write_no_touch_lines(tmp_path, monkeypatch):
    events = _pad_grasps(
        tmp_path, monkeypatch, [frozenset({("left_pad", "table"), ("right_pad", "toy")})] * 3
    )

    assert "TouchingEvent" not in {name for step in events for name in step}


def test_the_replay_holds_the_simulators_scene_images_and_scalars(tmp_path, monkeypatch):
    simulator = _Simulator()
    session = _Session(_task(tmp_path, (0,)))
    _run_client(
        _config({"type": "single"}), _single_hooks(), session, monkeypatch, simulator=simulator
    )

    ((_, artifacts),) = session.completed
    log = read_replay_log(artifacts[0][0])
    assert simulator.attached == [[0]]
    assert [body.name for body in log.bodies] == ["cube"]
    # The log holds each body as the box that bounds its meshes, and the body keeps its
    # moving pose.
    (part,) = log.bodies[0].parts
    vertices = np.asarray(part.mesh.vertices)
    # The tolerance allows for the float16 vertices that the log stores.
    assert np.allclose(vertices.max(axis=0) - vertices.min(axis=0), [0.2, 0.2, 0.2], atol=1e-3)
    assert "egocentric" in {channel.name for channel in log.channels}
    assert ("joint_torques/0", "Physics") in {
        (channel.name, channel.group) for channel in log.channels
    }
    assert [step.poses["cube"].position[0] for step in log.steps] == [
        float(index + 1) for index in range(len(log.steps))
    ]


@pytest.mark.parametrize(
    "service",
    [{"type": "single"}, {"type": "batched", "reset_together": False}],
    ids=["single", "batched"],
)
def test_the_service_runs_the_simulators_post_step_after_the_hooks_reset_and_step(
    tmp_path, service
):
    calls: list[str] = []

    class _Recorder(_Simulator):
        def post_step(self) -> None:
            calls.append("post_step")

    def on_reset(*args):
        calls.append("on_reset")
        return ResetResult(
            _observation(0.0),
            instruction="lift the toy",
            task_id="toy/clean",
            attributes={},
            events=(),
            max_steps=None,
        )

    def on_step(*args):
        calls.append("on_step")
        result = StepResult(_observation(0.0), success=False, done=False, events=())
        return [result, result] if service["type"] == "batched" else result

    hooks = types.SimpleNamespace(
        env_key=lambda config, task_config, logger: None,
        on_load=lambda config, task_config, logger: types.SimpleNamespace(),
        on_reset=on_reset,
        on_step=on_step,
    )
    runner = make_service(_config(service, 2), hooks)
    runner.simulator = _Recorder()
    runner.load(_task(tmp_path, (0, 1)))
    runner.reset({0: 0, 1: 1}, {0: _LOGGER, 1: _LOGGER})
    runner.step({0: _action(0), 1: _action(0)}, {0: _LOGGER, 1: _LOGGER})
    steps = ["on_step"] if service["type"] == "batched" else ["on_step", "on_step"]
    assert calls == ["on_reset", "on_reset", "post_step", *steps, "post_step"]


def test_the_client_sends_env_0_to_the_live_view(tmp_path, monkeypatch):
    published: list[tuple[int, int]] = []
    live_view = types.SimpleNamespace(
        publish=lambda observation, *, embodiment, episode_idx, step, task, task_id: (
            published.append((episode_idx, step))
        )
    )
    session = _Session(_task(tmp_path, (0, 1)))
    _run_client(
        _config({"type": "single"}, num_envs=2),
        _single_hooks(),
        session,
        monkeypatch,
        live_view=live_view,
    )

    assert {episode for episode, _ in published} == {0}
    assert [step for _, step in published] == list(range(len(published)))


def test_an_optional_hook_that_a_hooks_file_leaves_out_does_nothing():
    hooks = types.SimpleNamespace(on_stop=lambda config, logger: "stopped")
    _fill_optional_hooks(hooks)
    assert hooks.on_start(None, None) is None
    assert hooks.env_key(None, None, None) is None
    assert hooks.on_unload(None, None, None) is None
    assert hooks.on_stop(None, None) == "stopped"


def test_check_reads_the_config_and_the_hooks_and_writes_the_spec(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(_raw_config({"type": "single"})))
    (tmp_path / "hooks.py").write_text(
        "def on_load(config, task_config, logger): ...\n"
        "def on_reset(config, env, task_config, episode_idx, logger): ...\n"
        "def on_step(config, env, task_config, action, logger): ...\n"
    )
    monkeypatch.setattr(
        sys, "argv", ["manifold.benchmark", "--check", str(tmp_path / "config.json")]
    )

    main()

    spec = Benchmark.model_validate_json((tmp_path / "spec.json").read_text())
    assert spec.name == "toy"
    assert (spec.step_seconds, spec.max_steps, spec.image_format) == (0.05, 5, "jpeg")


def _raw_two_camera_config() -> dict:
    raw = _raw_config({"type": "single"})
    raw["spec"] = {
        **_SPEC,
        "sensors": [
            {"name": "agentview", "shape": [4, 4, 3]},
            {"name": "over_shoulder_right", "shape": [4, 4, 3]},
            {"name": "wrist", "shape": [4, 4, 3]},
        ],
    }
    return raw


def _two_camera_config() -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(_raw_two_camera_config())


def _sensor_names(config: BenchmarkConfig) -> list[str]:
    return [str(sensor.name) for sensor in config.spec.sensors]


def test_the_spec_keeps_the_cameras_that_the_policy_and_the_replay_read(monkeypatch, caplog):
    monkeypatch.setattr(
        "manifold.benchmark.__main__.request_policy_cameras",
        lambda address: {_key(FRANKA_JOINT_ABSOLUTE): frozenset({"wrist"})},
    )

    with caplog.at_level(logging.INFO, logger="manifold"):
        config = _render_only_policy_cameras(_two_camera_config(), "ws://policy:1")

    assert _sensor_names(config) == ["agentview", "wrist"]
    # The runner's log shows INFO only from the `manifold` loggers.
    assert {record.name for record in caplog.records} == {"manifold.benchmark"}
    assert [record.getMessage() for record in caplog.records] == [
        "the spec publishes the cameras agentview, over_shoulder_right, wrist",
        "the policy reads the cameras wrist",
        "rendering agentview, wrist, and dropping over_shoulder_right",
    ]


@pytest.mark.parametrize(
    "cameras",
    [
        None,
        {},
        {_key(FRANKA_JOINT_ABSOLUTE): frozenset({"wrist", "head"})},
        {_key(FRANKA_JOINT_ABSOLUTE): frozenset({"wrist", "thermal"})},
    ],
    ids=[
        "a policy that sends no signatures",
        "no signature for the embodiment",
        "a listed camera that the spec does not publish",
        "a camera that this SDK does not list",
    ],
)
def test_the_spec_stays_whole(monkeypatch, caplog, cameras):
    monkeypatch.setattr(
        "manifold.benchmark.__main__.request_policy_cameras", lambda address: cameras
    )

    with caplog.at_level(logging.INFO, logger="manifold"):
        config = _render_only_policy_cameras(_two_camera_config(), "ws://policy:1")

    assert _sensor_names(config) == ["agentview", "over_shoulder_right", "wrist"]
    assert caplog.records[-1].getMessage().endswith("so every camera is rendered")


def test_the_hooks_start_with_the_cameras_that_the_policy_reads(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(_raw_two_camera_config()))
    (tmp_path / "hooks.py").write_text(
        "def on_start(config, logger):\n"
        "    raise SystemExit([str(sensor.name) for sensor in config.spec.sensors])\n"
        "def on_load(config, task_config, logger): ...\n"
        "def on_reset(config, env, task_config, episode_idx, logger): ...\n"
        "def on_step(config, env, task_config, action, logger): ...\n"
    )
    monkeypatch.setattr(sys, "argv", ["manifold.benchmark", str(tmp_path / "config.json")])
    monkeypatch.setenv("MANIFOLD_SERVER_URL", "ws://policy:1")
    monkeypatch.setattr(
        "manifold.benchmark.__main__.request_policy_cameras",
        lambda address: {_key(FRANKA_JOINT_ABSOLUTE): frozenset({"over_shoulder_right"})},
    )

    with pytest.raises(SystemExit) as stopped:
        main()

    assert stopped.value.code == ["agentview", "over_shoulder_right"]


@pytest.mark.parametrize("paired", [True, False], ids=["with signatures", "without signatures"])
def test_policy_cameras_returns_the_cameras_of_each_signature_in_the_reply(paired):
    from manifold.core import PolicySignature
    from manifold.recipes import serve
    from manifold.sensors import wrist

    signature = PolicySignature(
        action_space=FRANKA_EE_DELTA.action, cameras=[wrist((8, 8, 3))], instruction=False
    )
    endpoint = types.SimpleNamespace(signature=signature, session=None)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    listening = threading.Event()
    threading.Thread(
        target=serve,
        args=(endpoint,),
        kwargs={
            "port": port,
            "signatures": [(FRANKA_EE_DELTA, signature)] if paired else None,
            "on_event": lambda event: event.startswith("listening on") and listening.set(),
        },
        daemon=True,
    ).start()
    assert listening.wait(timeout=5), "the server never bound its port"

    assert request_policy_cameras(f"ws://127.0.0.1:{port}") == (
        {_key(FRANKA_EE_DELTA): frozenset({"wrist"})} if paired else None
    )


def test_policy_cameras_returns_none_when_the_policy_closes_the_connection():
    # A policy on an SDK older than GET_SIGNATURE expects HELLO, and closes the
    # connection on any other frame.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)

        def close_on_the_first_frame() -> None:
            conn, _ = listener.accept()
            with conn:
                FrameChannel.from_socket(conn).recv()

        threading.Thread(target=close_on_the_first_frame, daemon=True).start()
        assert request_policy_cameras(f"127.0.0.1:{listener.getsockname()[1]}") is None


def test_request_policy_cameras_refuses_a_reply_other_than_a_signature():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)

        def reply_with_bye() -> None:
            conn, _ = listener.accept()
            with conn:
                channel = FrameChannel.from_socket(conn)
                channel.recv()
                channel.send(FrameType.BYE, {})

        threading.Thread(target=reply_with_bye, daemon=True).start()
        with pytest.raises(RuntimeError, match="replied to GET_SIGNATURE with 'bye'"):
            request_policy_cameras(f"127.0.0.1:{listener.getsockname()[1]}")


def test_records_below_error_go_to_stdout_and_the_rest_to_stderr(monkeypatch, capsys):
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    _log_by_level()
    # A simulator can set every root handler to one level, as Isaac Lab's AppLauncher does.
    for handler in logging.getLogger().handlers:
        handler.setLevel(logging.INFO)
    logger = logging.getLogger("manifold.test_log_by_level")
    logger.setLevel(logging.INFO)

    logger.info("started")
    logger.warning("slow")
    logger.error("failed")

    captured = capsys.readouterr()
    assert captured.out == (
        "INFO manifold.test_log_by_level: started\nWARNING manifold.test_log_by_level: slow\n"
    )
    assert captured.err == "ERROR manifold.test_log_by_level: failed\n"


def test_the_client_refuses_an_action_that_the_benchmark_cannot_take(monkeypatch):
    # A policy on an older SDK can misread the benchmark's action width and answer in
    # the width that it expects. The Client checks each action against the
    # benchmark's spec, so the env never steps with an action that it cannot take.
    replies = [
        {"type": FrameType.READY, "payload": {}},
        {"type": FrameType.ACTION, "payload": bridge.encode_action(Action.from_array([0.0]))},
    ]
    channel = types.SimpleNamespace(send=lambda *_args: None, recv=lambda: replies.pop(0))
    monkeypatch.setattr(
        _client.socket,
        "create_connection",
        lambda *_args: types.SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(_client.FrameChannel, "from_socket", staticmethod(lambda _s: channel))
    benchmark = _config({"type": "single"}).spec
    connection = _ClientPolicyConnection("policy:9000", benchmark, "raw")

    with pytest.raises(RuntimeError, match="cannot take"):
        connection.infer(_observation(0.0))


@pytest.mark.parametrize(
    ("orientation", "channel_order"),
    [
        (CameraOrientation.UPRIGHT, ChannelOrder.RGB),
        (CameraOrientation.FLIPPED_VERTICAL, ChannelOrder.RGB),
        (CameraOrientation.FLIPPED_HORIZONTAL, ChannelOrder.RGB),
        (CameraOrientation.ROTATED_180, ChannelOrder.RGB),
        (CameraOrientation.UPRIGHT, ChannelOrder.BGR),
        (CameraOrientation.ROTATED_180, ChannelOrder.BGR),
    ],
)
def test_the_upright_image_pipeline_turns_a_camera_upright_and_into_rgb(orientation, channel_order):
    upright = np.zeros((4, 6, 3), dtype=np.uint8)
    upright[:2, :3, 0] = 255
    upright[:2, 3:, 1] = 255
    upright[2:, :3, 2] = 255
    stored = upright
    if orientation in (CameraOrientation.FLIPPED_VERTICAL, CameraOrientation.ROTATED_180):
        stored = stored[::-1, :, :]
    if orientation in (CameraOrientation.FLIPPED_HORIZONTAL, CameraOrientation.ROTATED_180):
        stored = stored[:, ::-1, :]
    if channel_order is ChannelOrder.BGR:
        stored = stored[:, :, ::-1]
    camera = Camera(
        name=CameraName.AGENTVIEW,
        shape=stored.shape,
        orientation=orientation,
        channel_order=channel_order,
    )
    benchmark = Benchmark(name="bench", embodiment=FRANKA_JOINT_ABSOLUTE, sensors=[camera])
    observation = Observation(sensors={CameraName.AGENTVIEW: np.ascontiguousarray(stored)})

    result = _upright_image_pipeline(benchmark).apply_observation(
        observation, source=benchmark.observation_space
    )

    np.testing.assert_array_equal(result.sensors[CameraName.AGENTVIEW], upright)
    np.testing.assert_array_equal(observation.sensors[CameraName.AGENTVIEW], stored)


def test_the_replay_reads_the_arm_from_its_place_in_a_whole_body_action() -> None:
    whole_body = PANDA_OMRON_WHOLE_BODY.action
    assert isinstance(whole_body, CompositeActionSpace)
    arm, base, torso = whole_body.groups
    recorder = _recorder_for(whole_body.model_copy(update={"groups": (base, arm, torso)}))
    # The base's 3 values come first, then the arm's 7, the torso's 1 and the mode slot.
    values = np.array([9, 9, 9, 0.1, 0.2, 0.3, 0, 0, 0, 1.0, 9, 0], dtype=np.float32)

    scalars = {
        scalar.name: scalar.value for scalar in recorder._action_scalars(Action(values=values))
    }

    assert (scalars["gripper/0"], scalars["ee_pos_x"]) == (1.0, np.float32(0.1))


# Two arms of 6 joints, each followed by its gripper, as on RoboTwin's ALOHA AgileX.
_TWO_ARMS = JointActionSpace(dof=12, gripper=GripperFormat.UNSIGNED, arm_count=2)


def _two_arm_action(left: float, right: float) -> Action:
    values = np.zeros(14, dtype=np.float32)
    values[6], values[13] = left, right
    return Action(values=values)


def test_the_replay_records_each_arms_gripper_and_its_own_grasps(tmp_path):
    recorder = _recorder_for(_TWO_ARMS)
    # The right gripper touches the can throughout. The left gripper shuts first, then the
    # right one, then both open.
    touch = (
        GripperTouchingEvent(gripper="0", object="can", is_active=False),
        GripperTouchingEvent(gripper="1", object="can", is_active=True),
    )
    recorder.begin(tmp_path, 0, _observation(0), {}, touch)
    commands = [(1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 1.0)]
    for step, (left, right) in enumerate(commands, start=1):
        recorder.record(
            _two_arm_action(left, right),
            _observation(step),
            touch,
            success=False,
            done=step == len(commands),
        )
    recorder.end()
    log = read_replay_log(replay_log_path(tmp_path, 0))

    gripper_events = [
        [
            (type(event).__name__, event.gripper)
            for event in step.events
            if isinstance(event, (GripperCommandedEvent, GraspedEvent))
        ]
        for step in log.steps
    ]
    # The left gripper's close grasps nothing, because only the right gripper touches the can.
    assert gripper_events == [
        [],
        [],
        [("GripperCommandedEvent", "0")],
        [("GripperCommandedEvent", "1"), ("GraspedEvent", "1")],
        [("GripperCommandedEvent", "0"), ("GripperCommandedEvent", "1"), ("GraspedEvent", "1")],
    ]
    assert [step.scalars["gripper/1"] for step in log.steps] == [0.0, 1.0, 1.0, 0.0, 1.0]


def test_a_touch_by_a_gripper_the_action_lacks_is_refused(tmp_path):
    recorder = _recorder_for(_TWO_ARMS)
    touch = (GripperTouchingEvent(gripper="2", object="can", is_active=True),)

    with pytest.raises(ValueError, match="gripper '2'"):
        recorder.begin(tmp_path, 0, _observation(0), {}, touch)


def _recorder_for(action_space) -> _ReplayRecorder:
    embodiment = FRANKA_JOINT_ABSOLUTE.model_copy(update={"action": action_space})
    raw = _raw_config({"type": "single"})
    raw["spec"] = {**raw["spec"], "embodiment": embodiment.model_dump(mode="json")}
    return _ReplayRecorder(BenchmarkConfig.model_validate(raw), None, 0)


def _base(x: float, yaw: float = 0.0) -> Observation:
    """A PandaOmron observation whose base sits at `x` metres, turned `yaw` radians."""
    quaternion = [0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)]
    return Observation(
        sensors={"agentview": np.zeros((4, 4, 3), dtype=np.uint8)},
        state={"base_pose": np.array([x, 0.0, 0.0, *quaternion])},
    )


def _navigating(tmp_path, embodiment, observations) -> list[list[bool]]:
    raw = _raw_config({"type": "single"})
    raw["spec"] = {**raw["spec"], "embodiment": embodiment.model_dump(mode="json")}
    recorder = _ReplayRecorder(BenchmarkConfig.model_validate(raw), None, 0)
    recorder.begin(tmp_path, 0, observations[0], {}, ())
    for index, observation in enumerate(observations[1:], start=1):
        recorder.record(None, observation, (), success=False, done=index == len(observations) - 1)
    recorder.end()
    log = read_replay_log(replay_log_path(tmp_path, 0))
    return [
        [event.is_active for event in step.events if isinstance(event, NavigatingEvent)]
        for step in log.steps
    ]


def test_the_replay_marks_when_the_base_starts_and_stops_navigating(tmp_path):
    # At 0.05 s a step, 2 cm a step is 0.4 m/s, and 0.1 radians a step is 115 degrees/s.
    observations = [_base(0), _base(0), _base(0.02), _base(0.04), _base(0.04), _base(0.04, 0.1)]

    assert _navigating(tmp_path, PANDA_OMRON_WHOLE_BODY, observations) == [
        [],
        [],
        [True],
        [],
        [False],
        [True],
    ]


def test_a_base_that_creeps_slower_than_a_drive_is_not_navigating(tmp_path):
    # 0.1 mm a step is 2 mm/s, the speed a parked RoboCasa365 base reaches when its arm
    # pushes on something.
    observations = [_base(0.0001 * step) for step in range(5)]

    assert _navigating(tmp_path, PANDA_OMRON_WHOLE_BODY, observations) == [[]] * 5


def test_a_robot_that_reports_no_base_pose_never_navigates(tmp_path):
    observations = [_base(0.1 * step) for step in range(3)]

    assert _navigating(tmp_path, FRANKA_JOINT_ABSOLUTE, observations) == [[]] * 3


def _two_mobile_frankas():
    from manifold.core import Robot, compose
    from manifold.embodiments.parts import GENESIS_FRANKA_ARM, GENESIS_FRANKA_GRIPPER, MOBILE_BASE

    robot = Robot(arm=GENESIS_FRANKA_ARM, end_effector=GENESIS_FRANKA_GRIPPER, base=MOBILE_BASE)
    return compose(robot, robot)


def _two_bases(first_x: float, second_x: float) -> Observation:
    """An observation of two mobile bases, at `first_x` and `second_x` metres."""
    still = [0.0, 0.0, 0.0, 1.0]
    return Observation(
        sensors={"agentview": np.zeros((4, 4, 3), dtype=np.uint8)},
        state={"base_pose": np.array([first_x, 0.0, 0.0, *still, second_x, 0.0, 0.0, *still])},
    )


def test_each_base_of_two_navigates_on_its_own(tmp_path):
    raw = _raw_config({"type": "single"})
    raw["spec"] = {**raw["spec"], "embodiment": _two_mobile_frankas().model_dump(mode="json")}
    recorder = _ReplayRecorder(BenchmarkConfig.model_validate(raw), None, 0)
    observations = [_two_bases(0, 0), _two_bases(0, 0.02), _two_bases(0.02, 0.02)]
    recorder.begin(tmp_path, 0, observations[0], {}, ())
    for index, observation in enumerate(observations[1:], start=1):
        recorder.record(None, observation, (), success=False, done=index == 2)
    recorder.end()
    log = read_replay_log(replay_log_path(tmp_path, 0))

    assert [
        [
            (event.base, event.is_active)
            for event in step.events
            if isinstance(event, NavigatingEvent)
        ]
        for step in log.steps
    ] == [[], [("1", True)], [("0", True), ("1", False)]]


def test_the_replay_charts_the_command_of_each_base_and_arm(tmp_path):
    embodiment = _two_mobile_frankas()
    raw = _raw_config({"type": "single"})
    raw["spec"] = {**raw["spec"], "embodiment": embodiment.model_dump(mode="json")}
    recorder = _ReplayRecorder(BenchmarkConfig.model_validate(raw), None, 0)
    values = np.arange(embodiment.action.expected_length(), dtype=np.float32)
    recorder.begin(tmp_path, 0, _two_bases(0, 0), {}, ())
    recorder.record(Action(values=values), _two_bases(0, 0), (), success=False, done=True)
    recorder.end()
    scalars = read_replay_log(replay_log_path(tmp_path, 0)).steps[-1].scalars

    # Each robot reads its base's three values, then its arm's seven.
    assert [scalars[f"base_{axis}"] for axis in ("x", "y", "yaw")] == [0.0, 1.0, 2.0]
    assert [scalars[f"ee_pos_{axis}"] for axis in "xyz"] == [3.0, 4.0, 5.0]
    assert [scalars[f"base_{axis}_1"] for axis in ("x", "y", "yaw")] == [10.0, 11.0, 12.0]
    assert [scalars[f"ee_pos_{axis}_1"] for axis in "xyz"] == [13.0, 14.0, 15.0]
    assert (scalars["gripper/0"], scalars["gripper/1"]) == (9.0, 19.0)


def test_a_listed_failure_type_is_recorded_and_named_in_the_header(tmp_path) -> None:
    raw = _raw_config({"type": "single"})
    raw["replay"] = {**raw["replay"], "failure_types": ["slip_drop"]}
    recorder = _ReplayRecorder(BenchmarkConfig.model_validate(raw), None, 0)
    drop = FailureEvent(failure_type=FailureType.SLIP_DROP, object="cube")

    recorder.begin(tmp_path, 0, _observation(0), {}, ())
    recorder.record(None, _observation(1), (drop,), success=False, done=True)
    recorder.end()
    log = read_replay_log(replay_log_path(tmp_path, 0))

    assert log.failure_types == (FailureType.SLIP_DROP,)
    assert drop in log.steps[1].events


def test_a_rotation_of_zeros_is_charted_as_a_quaternion_of_zeros():
    raw = _raw_config({"type": "single"})
    raw["spec"] = {**raw["spec"], "embodiment": DROID_JOINT_ABSOLUTE.model_dump(mode="json")}
    recorder = _ReplayRecorder(BenchmarkConfig.model_validate(raw), None, 0)
    observation = Observation(
        sensors={}, state={"ee_pose": np.array([0.1, 0.2, 0.3, 0, 0, 0, 0])}, instruction=""
    )

    ee = recorder._ee_pose(observation)

    assert ee is not None
    position, quaternion = ee
    np.testing.assert_array_equal(position, [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(quaternion, np.zeros(4))


def test_the_replay_plots_no_command_for_a_unified_action():
    payload = FRANKA_JOINT_ABSOLUTE.action
    assert isinstance(payload, JointActionSpace)
    recorder = _recorder_for(UnifiedActionSpace(width=32, payload=payload))
    values = np.zeros(32, dtype=np.float32)

    assert recorder._action_scalars(Action(values=values)) == []


def test_the_replay_records_when_a_robot_part_starts_and_stops_touching_a_body(tmp_path):
    simulator = _Simulator()
    simulator.contacts = [frozenset({("arm", "table")}), frozenset({("arm", "table")})]
    recorder = _ReplayRecorder(
        BenchmarkConfig.model_validate(_raw_config({"type": "single"})), simulator, 0
    )

    recorder.begin(tmp_path, 0, _observation(0), {}, ())
    for step in range(1, 4):
        recorder.record(None, _observation(step), (), success=False, done=step == 3)
    recorder.end()

    touches = [
        [event for event in step.events if isinstance(event, TouchingEvent)]
        for step in read_replay_log(replay_log_path(tmp_path, 0)).steps
    ]
    assert touches == [
        [],
        [TouchingEvent(object="arm", reference="table", is_active=True)],
        [],
        [TouchingEvent(object="arm", reference="table", is_active=False)],
    ]


class _HandSimulator(_Simulator):
    """A scene with one object, a cube, and one fixture, a table.

    `heights` gives the cube's height for each pose read. `hand_contacts` gives the hand
    links' touches for each step, in the form that `replay_contacts` returns, and no
    touches after the list ends. `soft_objects` names the scene's soft objects.
    """

    def __init__(self) -> None:
        super().__init__()
        self.heights: list[float] = []
        self.hand_contacts: list[frozenset[tuple[str, str]]] = []
        self.soft_objects: tuple[str, ...] = ()

    def replay_soft_objects(self, env_id):
        return self.soft_objects

    def replay_poses(self, env_id):
        height = self.heights.pop(0) if self.heights else 0.0
        return {
            "cube": ReplayPose(
                position=np.array([0.0, 0.0, height]), orientation=np.array([0.0, 0.0, 0.0, 1.0])
            )
        }

    def replay_contacts(self, env_id):
        hands = self.hand_contacts.pop(0) if self.hand_contacts else frozenset()
        return super().replay_contacts(env_id) | hands

    def replay_bodies(self, env_id):
        box = (ReplayScenePart(mesh=ReplayMesh.box([0.1, 0.1, 0.1])),)
        return (
            ReplaySceneBody(name="cube", parts=box, role=ReplaySceneBodyRole.OBJECT, object="cube"),
            ReplaySceneBody(
                name="table", parts=box, role=ReplaySceneBodyRole.FIXTURE, object="table"
            ),
        )


# The thumb and index finger links of each hand of a two-handed robot.
_HAND_LINKS = {
    "left_thumb": {"hand": "left", "thumb": True},
    "left_index": {"hand": "left", "thumb": False},
    "right_thumb": {"hand": "right", "thumb": True},
    "right_index": {"hand": "right", "thumb": False},
}


_HANDS = [
    {"name": "left", "end_effector_type": "hand"},
    {"name": "right", "end_effector_type": "hand"},
]


def _hand_config(end_effectors: list[dict[str, str]] | None = _HANDS) -> dict[str, Any]:
    """A raw config with the hand links, which declares `end_effectors`."""
    raw = _raw_config({"type": "single"})
    raw["spec"] = {
        **raw["spec"],
        "embodiment": {**raw["spec"]["embodiment"], "end_effectors": end_effectors},
    }
    raw["simulator"] = {
        "name": "isaacsim",
        "path": "env.unwrapped",
        "app": {},
        "robot": "robot",
        "max_position_iterations": None,
        "env_spacing": None,
        "camera_far_clip": None,
        "touch_links": _HAND_LINKS,
    }
    return raw


def _hand_steps(tmp_path, simulator: _HandSimulator, steps: int) -> list[list[Any]]:
    """Record `steps` steps with the hand links, and return each frame's events."""
    recorder = _ReplayRecorder(BenchmarkConfig.model_validate(_hand_config()), simulator, 0)
    recorder.begin(tmp_path, 0, _observation(0), {}, ())
    for step in range(1, steps + 1):
        recorder.record(None, _observation(step), (), success=False, done=step == steps)
    recorder.end()
    return [list(step.events) for step in read_replay_log(replay_log_path(tmp_path, 0)).steps]


def _grasps(frames: list[list[Any]]) -> list[tuple[int, str, bool]]:
    return [
        (index, event.gripper, event.is_active)
        for index, events in enumerate(frames)
        for event in events
        if isinstance(event, GraspedEvent)
    ]


def test_a_hands_touches_are_named_by_the_hand(tmp_path):
    simulator = _HandSimulator()
    simulator.hand_contacts = [
        frozenset({("left_index", "cube"), ("left_index", "table"), ("right_thumb", "table")})
    ]

    frames = _hand_steps(tmp_path, simulator, 2)

    touches = [
        [event for event in events if isinstance(event, (GripperTouchingEvent, TouchingEvent))]
        for events in frames
    ]
    assert touches == [
        [],
        [
            GripperTouchingEvent(gripper="left", object="cube", is_active=True),
            TouchingEvent(object="hand", reference="table", end_effector="left", is_active=True),
            TouchingEvent(object="hand", reference="table", end_effector="right", is_active=True),
        ],
        [
            GripperTouchingEvent(gripper="left", object="cube", is_active=False),
            TouchingEvent(object="hand", reference="table", end_effector="left", is_active=False),
            TouchingEvent(object="hand", reference="table", end_effector="right", is_active=False),
        ],
    ]


def test_a_hands_touch_of_a_soft_object_is_that_hand_touching_it(tmp_path):
    simulator = _HandSimulator()
    simulator.soft_objects = ("bag",)
    simulator.hand_contacts = [frozenset({("left_index", "bag")})]

    frames = _hand_steps(tmp_path, simulator, 2)

    touches = [
        [event for event in events if isinstance(event, (GripperTouchingEvent, TouchingEvent))]
        for events in frames
    ]
    assert touches == [
        [],
        [GripperTouchingEvent(gripper="left", object="bag", is_active=True)],
        [GripperTouchingEvent(gripper="left", object="bag", is_active=False)],
    ]


def test_a_declared_hands_chart_reads_hand():
    event = GripperTouchingEvent(gripper="left", object="cube", is_active=True)

    assert _plot_name(event, {"left": EndEffectorType.HAND}) == "cube_hand_touching_left"
    assert _plot_name(event, {}) == "cube_gripper_touching_left"


def test_a_config_refuses_a_touch_link_hand_that_it_does_not_declare():
    with pytest.raises(ValidationError, match=r"names the hands \['right'\]"):
        BenchmarkConfig.model_validate(_hand_config(_HANDS[:1]))


def test_a_config_that_declares_no_end_effectors_may_have_hand_links():
    BenchmarkConfig.model_validate(_hand_config(None))


def test_the_replay_header_lists_the_configs_fingertip_pads_and_step_length(tmp_path):
    raw = _raw_config({"type": "single"})
    raw["replay"]["finger_pads"] = [
        {"body": "left_finger", "offset": [0.0, 0.0, 0.04]},
        {"body": "right_finger", "offset": [0.0, 0.0, 0.04]},
    ]
    recorder = _ReplayRecorder(BenchmarkConfig.model_validate(raw), None, 0)

    recorder.begin(tmp_path, 0, _observation(0), {}, ())
    recorder.end()

    log = read_replay_log(replay_log_path(tmp_path, 0))
    assert [pad.body for pad in log.finger_pads] == ["left_finger", "right_finger"]
    assert log.step_seconds == raw["run"]["step_seconds"]


def test_a_replay_without_action_plots_names_no_overview_group(tmp_path):
    recorder = _recorder_for(UnifiedActionSpace(width=32, payload=None))

    recorder.begin(tmp_path, 0, _observation(0), {}, ())
    recorder.end()

    assert read_replay_log(replay_log_path(tmp_path, 0)).overview_group is None


def test_a_fact_that_first_appears_after_the_reset_is_recorded_without_a_chart(
    tmp_path, monkeypatch, caplog
):
    hooks = _single_hooks()
    on_step = hooks.on_step

    def step(config, env, task_config, action, logger):
        result = on_step(config, env, task_config, action, logger)
        late = OnEvent(object="toy", reference="tray", is_active=True)
        return dataclasses.replace(result, events=(late,))

    hooks.on_step = step
    session = _Session(_task(tmp_path, (0,)))

    _run_client(_config({"type": "single"}), hooks, session, monkeypatch)

    ((_, artifacts),) = session.completed
    log = read_replay_log(artifacts[0][0])
    assert not any(channel.name.startswith("facts/") for channel in log.channels)
    assert any(isinstance(event, OnEvent) for step in log.steps for event in step.events)
    assert "after the reset" in caplog.text


def test_an_installed_version_outside_the_range_is_logged(caplog):
    simulator = _Simulator()
    simulator.supported = {"numpy": "<1.0", "pydantic": ">=2", "no-such-package": ">=1"}

    with caplog.at_level(logging.WARNING):
        _log_unsupported_versions(simulator)

    assert [record.getMessage().split(" ")[0] for record in caplog.records] == ["numpy"]


def test_a_body_is_written_as_the_box_that_bounds_its_posed_parts():
    # A 0.2 x 0.4 x 0.6 part, turned 90 degrees about z and moved 1 m along x.
    part = ReplayScenePart(
        mesh=ReplayMesh.box([0.1, 0.2, 0.3]),
        position=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        orientation=np.array([0.0, 0.0, 0.7071068, 0.7071068], dtype=np.float32),
    )
    (box,) = _boxed(ReplaySceneBody(name="body", parts=(part,))).parts
    vertices = np.asarray(box.mesh.vertices) + np.asarray(box.position)
    assert np.allclose(vertices.min(axis=0), [0.8, -0.1, -0.3], atol=1e-5)
    assert np.allclose(vertices.max(axis=0), [1.2, 0.1, 0.3], atol=1e-5)


def test_a_hand_grasps_a_lifted_object_that_its_thumb_and_a_finger_touch(tmp_path):
    simulator = _HandSimulator()
    # The first height is for the episode's first frame.
    simulator.heights = [0.0, 0.0, 0.01, 0.03, 0.05, 0.05, 0.05, 0.05]
    held = frozenset({("left_thumb", "cube"), ("left_index", "cube")})
    simulator.hand_contacts = [held, held, held, held]

    frames = _hand_steps(tmp_path, simulator, 7)

    # The grasp starts once the cube is 2 cm above its rest height, and ends when the hand
    # lets go.
    assert _grasps(frames) == [(3, "left", True), (5, "left", False)]


def test_one_finger_alone_never_grasps(tmp_path):
    simulator = _HandSimulator()
    simulator.heights = [0.0, 0.0, 0.03, 0.05]
    simulator.hand_contacts = [frozenset({("left_index", "cube")})] * 3

    assert _grasps(_hand_steps(tmp_path, simulator, 3)) == []


def test_both_hands_grasp_a_lifted_object_without_a_thumb(tmp_path):
    simulator = _HandSimulator()
    simulator.heights = [0.0, 0.0, 0.03]
    both = frozenset({("left_index", "cube"), ("right_index", "cube")})
    simulator.hand_contacts = [both, both]

    assert _grasps(_hand_steps(tmp_path, simulator, 2)) == [(2, "left", True), (2, "right", True)]


def test_a_hand_grasps_again_after_a_short_gap_with_no_new_lift(tmp_path):
    simulator = _HandSimulator()
    simulator.heights = [0.0, 0.0, 0.05] + [0.05] * 6
    held = frozenset({("left_thumb", "cube"), ("left_index", "cube")})
    none = frozenset()
    # The hand grasps the cube at step 2, lets go for two steps, holds it again without a
    # new lift, and then lets go.
    simulator.hand_contacts = [held, held, none, none, held, none, none, none]

    assert _grasps(_hand_steps(tmp_path, simulator, 8)) == [
        (2, "left", True),
        (3, "left", False),
        (5, "left", True),
        (6, "left", False),
    ]

    # One finger that touches the object within the gap does not hold it.
    simulator = _HandSimulator()
    simulator.heights = [0.0, 0.0, 0.05, 0.05, 0.04, 0.02, 0.0, 0.0]
    brush = frozenset({("left_index", "cube")})
    simulator.hand_contacts = [held, held, held, none, brush, none, none, none]

    assert _grasps(_hand_steps(tmp_path / "brush", simulator, 8)) == [
        (2, "left", True),
        (4, "left", False),
    ]
