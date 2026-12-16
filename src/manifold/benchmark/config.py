"""The config file of a benchmark, and the functions to read and check it.

A benchmark version consists of a JSON config file and a hooks file, `hooks.py`, in
the same directory. The config states where upstream comes from, which Service runs
it, how many envs run at once, the run seed and the step limit, the values that only
the hooks read, and the spec. The spec has the same JSON as the `spec.json` that
registration reads, and `--check` writes it. The spec carries the step period, the
step limit and the image format from `run`. The hooks file contains the upstream
calls.

A benchmark with several images, such as an image for each suite, can put the shared
values in a base config. The config of each image lists the base config in `extends`
and lists only the values that it changes:

    {"extends": "config-base.json", "run": {"max_steps": 520}}

`load_config` applies those values to the base with JSON Merge Patch (RFC 7386): a
nested key replaces only that key, a list replaces the whole list, and `null`
removes the key.

`BenchmarkConfig` checks a config. `BenchmarkConfig.model_json_schema()` returns the
same rules as a JSON Schema. An editor can use the schema to check a config while a
developer writes it.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from manifold.benchmark._recorder import _grippers
from manifold.benchmark.simulators.genesis import BenchmarkGenesisSimulatorConfig
from manifold.benchmark.simulators.isaacsim import BenchmarkIsaacSimSimulatorConfig
from manifold.benchmark.simulators.mujoco import BenchmarkMujocoSimulatorConfig
from manifold.benchmark.simulators.sapien import BenchmarkSapienSimulatorConfig
from manifold.core.benchmark import Benchmark
from manifold.core.embodiment import EndEffectorType
from manifold.core.sensor import Modality
from manifold.replay.events import FailureType
from manifold.wire import ImageFormat

if TYPE_CHECKING:
    from pathlib import Path


class _BenchmarkConfigBase(BaseModel):
    """A section of the config file, such as `upstream` or `run`.

    A section rejects keys that it does not declare, because the config states every
    value. A section cannot change after `load_config` reads it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


class BenchmarkVersionConfig(_BenchmarkConfigBase):
    """The benchmark version that the config describes, and its rubric file."""

    version: str
    rubric: str


class BenchmarkUpstreamConfig(_BenchmarkConfigBase):
    """Where upstream's code comes from, and where it is in the image."""

    repo: str
    commit: str
    patches: tuple[str, ...]
    path: str
    data: str


class BenchmarkSingleServiceConfig(_BenchmarkConfigBase):
    """A Service with a simulator for each env."""

    type: Literal["single"]


class BenchmarkBatchedServiceConfig(_BenchmarkConfigBase):
    """A Service with a simulator that contains all envs.

    `reset_together` is true for a simulator that can reset its envs only all at once.
    """

    type: Literal["batched"]
    reset_together: bool


class BenchmarkEnvConfig(_BenchmarkConfigBase):
    """How many envs a container runs at once."""

    num_envs: int = Field(ge=1)


class BenchmarkRunConfig(_BenchmarkConfigBase):
    """The run seed, the step limit, the step period, and how images reach the policy.

    `max_steps` is None when upstream ends episodes itself, or when the hooks return the
    limit of each task in `ResetResult.max_steps`. `step_seconds` is the simulated time
    between two steps, such as 0.05 for a 20 Hz controller. The replay recorder divides
    a change between two steps by `step_seconds` to compute a velocity. `image_format`
    is the encoding of each camera image on its way to the policy: `raw`, `jpeg` or
    `png`.
    """

    seed: int
    max_steps: int | None = Field(ge=1)
    step_seconds: float = Field(gt=0)
    image_format: ImageFormat


# The values of `run` that the spec also carries, so that registration advertises them.
_RUN_KEYS_IN_SPEC = ("step_seconds", "max_steps", "image_format")


class BenchmarkFingerPadConfig(_BenchmarkConfigBase):
    """A fingertip pad of the gripper: the scene body it moves with and where it sits.

    `body` is the pad's finger, by its name in the replay scene. `offset` is the pad's
    centre in that body's frame, in metres.
    """

    body: str
    offset: tuple[float, float, float]


def _check_pad_pairs(
    pads: tuple[BenchmarkFingerPadConfig, ...],
) -> tuple[BenchmarkFingerPadConfig, ...]:
    """Require two pads for each gripper."""
    if len(pads) % 2:
        raise ValueError(f"finger_pads must list two pads for each gripper, and lists {len(pads)}")
    return pads


# The fingertip pads of the robot's grippers: two for each gripper, in the grippers' order.
_FingerPads = Annotated[tuple[BenchmarkFingerPadConfig, ...], AfterValidator(_check_pad_pairs)]


class BenchmarkReplayConfig(_BenchmarkConfigBase):
    """The cameras that each replay frame contains, and the grippers' fingertip pads.

    `cameras` lists camera names from the spec, and the live view streams `cameras[0]`.
    In a spec of several embodiments, that camera must be an RGB camera of every
    embodiment, including one whose entry in `embodiments` gives its own replay cameras.
    `finger_pads` lists two fingertip pads for each gripper, in the order of the grippers
    in the action, for each replay's header. In a scene of one robot, one pair can serve
    every gripper. The list is empty when the grippers have no pads or the replay has no
    scene. A MuJoCo or Genesis
    simulator also reports each pad's contacts. The replay then counts a grasp only when
    both pads of the gripper touch the object, and the episode stops if the model has no
    body with a pad's name.
    `failure_types` lists
    the failure types that the hooks can record as `FailureEvent`s. Each replay's header
    holds a copy of the list, and the replay log rejects a `FailureEvent` of any other type.
    """

    cameras: tuple[str, ...] = Field(min_length=1)
    finger_pads: _FingerPads
    failure_types: tuple[FailureType, ...] = ()


class BenchmarkEmbodimentConfig(_BenchmarkConfigBase):
    """The values of one embodiment of `spec.embodiments` that differ from the config's.

    `replay` is a JSON Merge Patch on `replay`, such as the embodiment's replay cameras
    and finger pads, and `simulator` one on `simulator`, such as the path to the
    embodiment's robot and its joints. Each is `{}` when the config's values hold.
    """

    replay: dict[str, Any]
    simulator: dict[str, Any]


class BenchmarkConfig(_BenchmarkConfigBase):
    """A benchmark's config file: its values, its Service, and its spec.

    `simulator` configures the simulator that the replay reads the scene and physics
    from. It is None for a benchmark whose replay contains no scene. `spec` is the
    SDK's `Benchmark`: its name, embodiment, sensors and instruction. Pairing checks a
    policy's signature against `spec`.

    `extras` contains the values that only the hooks read, under upstream's names. An
    example is a count of warm-up steps from upstream's eval script. A value that
    several benchmarks use gets its own key in the config.

    `embodiments` maps an embodiment name of `spec.embodiments` to the values that it does
    not share with the config, such as its finger pads and its robot's joints. An
    embodiment that the map leaves out uses the config's values. It is None for a config
    whose values hold for every embodiment. `for_embodiment` returns the config of one
    embodiment.
    """

    benchmark: BenchmarkVersionConfig
    upstream: BenchmarkUpstreamConfig
    service: Annotated[
        BenchmarkSingleServiceConfig | BenchmarkBatchedServiceConfig,
        Field(discriminator="type"),
    ]
    extras: dict[str, Any]
    env: BenchmarkEnvConfig
    run: BenchmarkRunConfig
    simulator: (
        Annotated[
            BenchmarkMujocoSimulatorConfig
            | BenchmarkIsaacSimSimulatorConfig
            | BenchmarkSapienSimulatorConfig
            | BenchmarkGenesisSimulatorConfig,
            Field(discriminator="name"),
        ]
        | None
    )
    replay: BenchmarkReplayConfig
    spec: Benchmark
    embodiments: dict[str, BenchmarkEmbodimentConfig] | None = None

    @model_validator(mode="before")
    @classmethod
    def _check_spec_keys(cls, data: Any) -> Any:
        """Require each key of the spec whose default states a value, and copy in `run`.

        A default such as `instruction=True` states a fact about the benchmark, so the
        config lists the key. A key whose default is None, such as `action_range`,
        declares nothing when the config leaves it out. The config states the step
        period, the step limit and the image format once, under `run`, and this copies
        them into the spec.
        """
        spec = data.get("spec") if isinstance(data, dict) else None
        if isinstance(spec, dict):
            stated = sorted(key for key in _RUN_KEYS_IN_SPEC if key in spec)
            if stated:
                raise ValueError(f"spec states {stated}, which the config states under run")
            keys = set(Benchmark.model_fields)
            required = {
                name for name, field in Benchmark.model_fields.items() if field.default is not None
            }
            missing, unknown = required - set(spec), set(spec) - keys
            if missing or unknown:
                raise ValueError(
                    f"spec must have the keys {sorted(required)} and may have only the keys "
                    f"{sorted(keys)}; it lacks {sorted(missing)} and has the unknown keys "
                    f"{sorted(unknown)}"
                )
            run = data.get("run")
            if isinstance(run, dict):
                data = {
                    **data,
                    "spec": {**spec, **{key: run[key] for key in _RUN_KEYS_IN_SPEC if key in run}},
                }
        return data

    @model_validator(mode="after")
    def _check_hands_are_declared(self) -> BenchmarkConfig:
        """Require each hand of the simulator's touch links to be a declared hand.

        A config that declares no end effectors is not checked.
        """
        declared = self.spec.embodiment.end_effectors
        touch_links = getattr(self.simulator, "scene_touch_links", None) or {}
        if declared is None:
            return self
        hands = {e.name for e in declared if e.end_effector_type is EndEffectorType.HAND}
        undeclared = sorted(
            {part.hand for part in touch_links.values() if not isinstance(part, str)} - hands
        )
        if undeclared:
            raise ValueError(
                f"simulator.touch_links names the hands {undeclared}, which "
                "spec.embodiment.end_effectors does not declare as hands; it declares the "
                f"hands {sorted(hands)}"
            )
        return self

    @model_validator(mode="after")
    def _check_embodiments(self) -> BenchmarkConfig:
        """Require `embodiments` to list only embodiments of the spec, and each config to hold.

        An Isaac Sim simulator reads one robot for the whole container, so its spec lists
        one embodiment and its config gives no values for each embodiment.
        """
        listed = set(self.embodiments or {})
        unknown = sorted(listed - set(self.spec.embodiment_names))
        if unknown:
            raise ValueError(
                f"embodiments lists {unknown}, which spec.embodiments does not list; it lists "
                f"{list(self.spec.embodiment_names)}"
            )
        if isinstance(self.simulator, BenchmarkIsaacSimSimulatorConfig) and (
            listed or len(self.spec.embodiment_names) > 1
        ):
            raise ValueError(
                "an isaacsim simulator reads one robot, so spec.embodiments must list at most "
                "one embodiment and embodiments must be null"
            )
        if self.spec.embodiments is not None:
            live = self.replay.cameras[0]
            for name in self.spec.embodiment_names:
                self.for_embodiment(name)
                camera = self.spec.for_embodiment(name).observation_space.camera(live)
                if camera is None or camera.modality is not Modality.RGB:
                    raise ValueError(
                        f"the live view streams replay.cameras[0], {live!r}, which must be an "
                        f"RGB camera of every embodiment, and {name} does not publish it as one"
                    )
        return self

    @model_validator(mode="after")
    def _check_finger_pad_pairs(self) -> BenchmarkConfig:
        """Require a pair of finger pads for each gripper of the action, or one pair, or none.

        A Genesis scene of several robots gives each robot's links their own names, so one
        pair names the pads of only the first robot. Such a scene needs a pair for each
        gripper, or no pads for an action without grippers.
        """
        pairs = len(self.replay.finger_pads) // 2
        grippers = len(_grippers(self.spec.embodiment.action))
        several_robots = (
            isinstance(self.simulator, BenchmarkGenesisSimulatorConfig)
            and len(self.simulator.robots) > 1
        )
        allowed = {grippers} if several_robots else {0, 1, grippers}
        if pairs not in allowed:
            needs = (
                "a Genesis scene of several robots needs a pair for each gripper"
                if several_robots
                else "list no pairs, one pair or a pair for each gripper"
            )
            raise ValueError(
                f"replay.finger_pads lists {pairs} pairs for the {grippers} grippers of the "
                f"action; {needs}"
            )
        return self

    @model_validator(mode="after")
    def _check_replay_cameras(self) -> BenchmarkConfig:
        names = {sensor.name for sensor in self.spec.sensors}
        unknown = [camera for camera in self.replay.cameras if camera not in names]
        if unknown:
            raise ValueError(
                f"replay.cameras lists cameras that are not in spec.sensors: {unknown}"
            )
        return self

    def for_embodiment(self, name: str) -> BenchmarkConfig:
        """The config of the embodiment `name` alone, with the values that `embodiments` gives it.

        Its spec is `spec.for_embodiment(name)`, and its `embodiments` is None.

        Raises:
            pydantic.ValidationError: If the embodiment's values break a rule of the config.
            ValueError: If the spec does not list `name`.
        """
        values = (self.embodiments or {}).get(name)
        replay, simulator = self.replay, self.simulator
        if values is not None:
            replay = _merge_patch(replay.model_dump(mode="json"), values.replay)
            dumped = simulator.model_dump(mode="json") if simulator is not None else None
            simulator = _merge_patch(dumped, values.simulator) if values.simulator else simulator
        return BenchmarkConfig.model_validate(
            {
                **dict(self),
                "spec": self.spec.for_embodiment(name),
                "replay": replay,
                "simulator": simulator,
                "embodiments": None,
            }
        )


def _merge_patch(target: Any, patch: Any) -> Any:
    """`target` with `patch` applied by JSON Merge Patch (RFC 7386)."""
    if not isinstance(patch, dict):
        return patch
    merged = dict(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = _merge_patch(merged.get(key), value)
    return merged


def _read_config(path: Path, extended_by: tuple[Path, ...]) -> dict[str, Any]:
    """The JSON of the config at `path`, merged onto each base config that it extends.

    `extended_by` lists the configs that extend this config. The function uses the list
    to detect a loop.
    """
    resolved = path.resolve()
    if resolved in extended_by:
        loop = " -> ".join(str(config) for config in (*extended_by, resolved))
        raise ValueError(f"the configs extend each other in a loop: {loop}")
    config = json.loads(resolved.read_text())
    base = config.pop("extends", None)
    if base is None:
        return config
    return _merge_patch(_read_config(resolved.parent / base, (*extended_by, resolved)), config)


def load_config(path: Path) -> BenchmarkConfig:
    """Read a config file, apply it to the base config that it extends, and check it.

    `extends` is a path relative to the config's directory.

    Raises:
        pydantic.ValidationError: If the config breaks a rule of `BenchmarkConfig`.
        ValueError: If the configs extend each other in a loop.
    """
    return BenchmarkConfig.model_validate(_read_config(path, ()))


__all__ = [
    "BenchmarkBatchedServiceConfig",
    "BenchmarkConfig",
    "BenchmarkEmbodimentConfig",
    "BenchmarkEnvConfig",
    "BenchmarkFingerPadConfig",
    "BenchmarkReplayConfig",
    "BenchmarkRunConfig",
    "BenchmarkSingleServiceConfig",
    "BenchmarkUpstreamConfig",
    "BenchmarkVersionConfig",
    "load_config",
]
