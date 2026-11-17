"""Tests for `Benchmark.gripper_format`, `Benchmark.action_range` and `Benchmark.with_sensors`.

The action space is a union (EE / joint / unified / composite); `gripper_format` must read
the gripper convention out of whichever variant is in play, and raise when the
variant has no gripper at all. `action_range` is optional, has one entry for each value
of the action, and does not take part in pairing.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from manifold.core import (
    ActionRange,
    ActionSpace,
    Benchmark,
    Compatibility,
    EEActionSpace,
    Embodiment,
    EndEffector,
    EndEffectorType,
    GpuArchitecture,
    GripperFormat,
    JointActionSpace,
    PolicySignature,
    Proprioception,
    RotationFormat,
    UnifiedActionSpace,
    check_compatibility,
)
from manifold.core.names import CameraName, EmbodimentName
from manifold.embodiments import FRANKA_EE_DELTA
from tests._benchmarks import TABLETOP

# The range of robosuite's OSC controller for an axis-angle action with a gripper.
_OSC_RANGE = {
    "low": [-1.0] * 7,
    "high": [1.0] * 7,
    "scale": [0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 1.0],
}


def _benchmark(action: ActionSpace) -> Benchmark:
    """A minimal benchmark wrapping the given action space."""
    embodiment = Embodiment(
        name=EmbodimentName.FRANKA_EE_DELTA, action=action, proprioception=Proprioception()
    )
    return Benchmark(name="suite", embodiment=embodiment, instruction=False)


def test_ee_action_with_a_gripper_reports_its_format():
    action = EEActionSpace(rotation=RotationFormat.AXIS_ANGLE, gripper=GripperFormat.SIGNED)
    assert _benchmark(action).gripper_format is GripperFormat.SIGNED


def test_ee_action_without_a_gripper_raises():
    action = EEActionSpace(rotation=RotationFormat.AXIS_ANGLE)
    with pytest.raises(TypeError):
        _ = _benchmark(action).gripper_format


def test_joint_action_with_a_gripper_reports_its_format():
    action = JointActionSpace(dof=7, gripper=GripperFormat.UNSIGNED)
    assert _benchmark(action).gripper_format is GripperFormat.UNSIGNED


def test_unified_action_reports_its_ee_payloads_gripper():
    payload = EEActionSpace(rotation=RotationFormat.AXIS_ANGLE, gripper=GripperFormat.BINARY)
    action = UnifiedActionSpace(width=12, payload=payload)
    assert _benchmark(action).gripper_format is GripperFormat.BINARY


def test_unified_action_with_no_payload_raises():
    action = UnifiedActionSpace(width=12)
    with pytest.raises(TypeError):
        _ = _benchmark(action).gripper_format


def _tabletop_with_range(action_range: object) -> Benchmark:
    return Benchmark.model_validate(
        {**TABLETOP.model_dump(mode="json"), "action_range": action_range}
    )


def test_a_benchmark_declares_no_action_range_by_default():
    assert TABLETOP.action_range is None
    assert TABLETOP.model_dump(mode="json")["action_range"] is None


def test_an_action_range_round_trips_through_json():
    benchmark = _tabletop_with_range(_OSC_RANGE)
    assert benchmark.action_range == ActionRange(
        low=(-1.0,) * 7, high=(1.0,) * 7, scale=(0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 1.0)
    )
    assert Benchmark.model_validate_json(benchmark.model_dump_json()) == benchmark


def test_an_action_range_without_a_scale_is_in_metres_and_radians():
    benchmark = _tabletop_with_range({"low": [-1.0] * 7, "high": [1.0] * 7})
    assert benchmark.action_range is not None
    assert benchmark.action_range.scale is None


@pytest.mark.parametrize(
    ("action_range", "message"),
    [
        ({"low": [-1.0] * 6, "high": [1.0] * 6}, "action_range has 6 values and the action has 7"),
        ({"low": [-1.0] * 7, "high": [1.0] * 6}, "low has 7 values and high has 6"),
        ({**_OSC_RANGE, "scale": [1.0]}, "scale has 1 values and low has 7"),
        ({"low": [1.0] * 7, "high": [-1.0] * 7}, "low is above high"),
    ],
)
def test_an_action_range_must_fit_the_action(action_range, message):
    with pytest.raises(ValidationError, match=message):
        _tabletop_with_range(action_range)


def test_pairing_does_not_compare_the_action_range():
    benchmark = _tabletop_with_range(_OSC_RANGE)
    policy = PolicySignature(
        action_space=benchmark.action_space,
        proprioception=benchmark.observation_space.proprioception,
        cameras=list(benchmark.observation_space.cameras),
        instruction=benchmark.observation_space.instruction,
    )
    assert check_compatibility(policy, benchmark).status is Compatibility.COMPATIBLE


# The architectures of PyTorch 2.7 built for CUDA 12.8.
_TORCH_ARCHITECTURES = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"]


def _tabletop_with_gpu_architectures(gpu_architectures: object) -> Benchmark:
    return Benchmark.model_validate(
        {**TABLETOP.model_dump(mode="json"), "gpu_architectures": gpu_architectures}
    )


def test_a_benchmark_declares_no_gpu_architectures_by_default():
    assert TABLETOP.gpu_architectures is None
    assert TABLETOP.model_dump(mode="json")["gpu_architectures"] is None


def test_gpu_architectures_round_trip_through_json():
    benchmark = _tabletop_with_gpu_architectures(_TORCH_ARCHITECTURES)
    assert benchmark.gpu_architectures == tuple(
        GpuArchitecture(name) for name in _TORCH_ARCHITECTURES
    )
    assert Benchmark.model_validate_json(benchmark.model_dump_json()) == benchmark


@pytest.mark.parametrize("gpu_architectures", [[], ["8.6"], ["sm86"], ["sm_130"]])
def test_gpu_architectures_must_be_a_nonempty_list_of_listed_architectures(
    gpu_architectures,
):
    with pytest.raises(ValidationError):
        _tabletop_with_gpu_architectures(gpu_architectures)


def test_a_repeated_gpu_architecture_is_kept_once():
    benchmark = _tabletop_with_gpu_architectures(["sm_86", "compute_86", "sm_86"])
    assert benchmark.gpu_architectures == (GpuArchitecture.SM_86, GpuArchitecture.COMPUTE_86)


def _franka_with_end_effectors(end_effectors: object) -> Embodiment:
    return Embodiment.model_validate(
        {**FRANKA_EE_DELTA.model_dump(mode="json"), "end_effectors": end_effectors}
    )


def test_an_embodiment_declares_no_end_effectors_by_default():
    embodiment = Embodiment(
        name=FRANKA_EE_DELTA.name,
        action=FRANKA_EE_DELTA.action,
        proprioception=FRANKA_EE_DELTA.proprioception,
    )

    assert embodiment.end_effectors is None
    assert embodiment.model_dump(mode="json")["end_effectors"] is None


def test_end_effectors_round_trip_through_json():
    embodiment = _franka_with_end_effectors(
        [
            {"name": "left", "end_effector_type": "hand"},
            {"name": "right", "end_effector_type": "hand"},
        ]
    )
    assert embodiment.end_effectors == (
        EndEffector(name="left", end_effector_type=EndEffectorType.HAND),
        EndEffector(name="right", end_effector_type=EndEffectorType.HAND),
    )
    assert Embodiment.model_validate_json(embodiment.model_dump_json()) == embodiment


def test_an_empty_list_declares_a_robot_without_end_effectors():
    assert _franka_with_end_effectors([]).end_effectors == ()


@pytest.mark.parametrize(
    "end_effectors",
    [
        [{"name": "left", "end_effector_type": "suction"}],
        [{"name": "", "end_effector_type": "gripper"}],
        [
            {"name": "arm", "end_effector_type": "gripper"},
            {"name": "arm", "end_effector_type": "hand"},
        ],
    ],
)
def test_end_effectors_need_a_listed_type_and_distinct_names(end_effectors):
    with pytest.raises(ValidationError):
        _franka_with_end_effectors(end_effectors)


def test_pairing_does_not_compare_the_gpu_architectures():
    benchmark = _tabletop_with_gpu_architectures(["sm_90"])
    policy = PolicySignature(
        action_space=benchmark.action_space,
        proprioception=benchmark.observation_space.proprioception,
        cameras=list(benchmark.observation_space.cameras),
        instruction=benchmark.observation_space.instruction,
    )
    assert check_compatibility(policy, benchmark).status is Compatibility.COMPATIBLE


def test_with_sensors_keeps_the_named_sensors_in_the_benchmark_order():
    from manifold.sensors.cameras import agentview, agentview_depth, wrist

    benchmark = _benchmark(EEActionSpace(rotation=RotationFormat.AXIS_ANGLE)).model_copy(
        update={"sensors": [agentview((8, 8, 3)), agentview_depth((8, 8, 1)), wrist((8, 8, 3))]}
    )

    selected = benchmark.with_sensors({CameraName.WRIST, CameraName.AGENTVIEW})

    assert [sensor.name for sensor in selected.sensors] == [CameraName.AGENTVIEW, CameraName.WRIST]


def test_with_sensors_refuses_a_sensor_the_benchmark_does_not_publish():
    from manifold.sensors.cameras import wrist

    benchmark = _benchmark(EEActionSpace(rotation=RotationFormat.AXIS_ANGLE)).model_copy(
        update={"sensors": [wrist((8, 8, 3))]}
    )

    with pytest.raises(ValueError, match=CameraName.HEAD):
        benchmark.with_sensors({CameraName.WRIST, CameraName.HEAD})
