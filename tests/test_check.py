import json

import numpy as np
import pytest

from manifold.adapters.action import BasePinWiden, GripperPolarityAdapter
from manifold.adapters.observation import Rotate180Cameras
from manifold.core import (
    ActionRange,
    Benchmark,
    Camera,
    CameraAxes,
    CameraCalibration,
    CameraIntrinsics,
    CameraOrientation,
    Compatibility,
    CompositeActionSpace,
    EEActionSpace,
    EEObservationSpec,
    Embodiment,
    Frame,
    GripperFormat,
    GripperObservationSpec,
    JointActionSpace,
    Modality,
    Mount,
    ObservationSpace,
    Pipeline,
    PolicySignature,
    Proprioception,
    RotationFormat,
    UnifiedActionSpace,
    check_compatibility,
)
from manifold.core.names import EmbodimentName
from manifold.embodiments.panda_omron_whole_body import PANDA_OMRON_WHOLE_BODY
from manifold.sensors import CameraName
from tests._benchmarks import TABLETOP


def _ee(gripper: GripperFormat = GripperFormat.SIGNED) -> EEActionSpace:
    return EEActionSpace(rotation=RotationFormat.AXIS_ANGLE, gripper=gripper, delta=True)


def _benchmark(*, instruction: bool = True) -> Benchmark:
    embodiment = Embodiment(
        name=EmbodimentName.FRANKA_EE_DELTA,
        action=_ee(),
        proprioception=Proprioception(
            ee_pose=EEObservationSpec(rotation=RotationFormat.AXIS_ANGLE)
        ),
    )
    return Benchmark(
        name="suite",
        embodiment=embodiment,
        sensors=[Camera(name=CameraName.AGENTVIEW, shape=(224, 224, 3))],
        instruction=instruction,
    )


def _agentview(
    *,
    orientation: CameraOrientation = CameraOrientation.UPRIGHT,
    mount: Mount = Mount.SCENE,
) -> Camera:
    """The benchmark's agentview camera, optionally with overridden conventions."""
    return Camera(
        name=CameraName.AGENTVIEW, shape=(224, 224, 3), orientation=orientation, mount=mount
    )


def test_native_pairing_is_compatible() -> None:
    benchmark = _benchmark()
    policy = PolicySignature(
        action_space=_ee(),
        proprioception=benchmark.observation_space.proprioception,
        cameras=list(benchmark.observation_space.cameras),
        instruction=benchmark.observation_space.instruction,
    )
    assert check_compatibility(policy, benchmark).status is Compatibility.COMPATIBLE


def test_action_mismatch_without_a_pipeline_is_incompatible() -> None:
    policy = PolicySignature(
        action_space=JointActionSpace(dof=7), cameras=[_agentview()], instruction=False
    )
    report = check_compatibility(policy, _benchmark())
    assert report.status is Compatibility.INCOMPATIBLE
    assert not report.ok
    assert report.reasons


def test_action_bridged_by_a_pipeline_is_compatible_via_pipeline() -> None:
    policy = PolicySignature(
        action_space=_ee(gripper=GripperFormat.SIGNED_OPEN_LOW),
        cameras=[_agentview()],
        instruction=False,
    )
    pipeline = Pipeline(action=[GripperPolarityAdapter(target=GripperFormat.SIGNED)])
    report = check_compatibility(policy, _benchmark(), pipeline)
    assert report.status is Compatibility.COMPATIBLE_VIA_PIPELINE
    assert report.lossless is True


def test_a_required_camera_the_benchmark_lacks_is_incompatible() -> None:
    policy = PolicySignature(
        action_space=_ee(),
        cameras=[Camera(name=CameraName.WRIST, shape=(224, 224, 3))],
        instruction=False,
    )
    report = check_compatibility(policy, _benchmark())
    assert not report.ok
    assert any(
        CameraName.WRIST in reason and "not published" in reason for reason in report.reasons
    )


def test_wanting_an_absent_instruction_is_incompatible() -> None:
    policy = PolicySignature(action_space=_ee(), cameras=[_agentview()], instruction=True)
    report = check_compatibility(policy, _benchmark(instruction=False))
    assert not report.ok
    assert any("instruction" in reason for reason in report.reasons)


def test_consuming_no_cameras_or_proprioception_is_compatible() -> None:
    # A policy consuming neither cameras nor proprioception matches any benchmark
    # that publishes some — `first_unmet` iterates only what the policy declares.
    policy = PolicySignature(action_space=_ee(), instruction=False)
    assert check_compatibility(policy, _benchmark()).status is Compatibility.COMPATIBLE


def test_consuming_ee_gripper_a_benchmark_lacks_is_incompatible() -> None:
    # The plain `_benchmark` publishes a gripper-less ee_pose; a policy whose
    # ee_pose nests a gripper must be flagged unmet (it would otherwise be
    # zero-padded and the policy could not sense its grasp). The nested gripper
    # changes the ee_pose's expected length, so it is the ee_pose that mismatches.
    policy = PolicySignature(
        action_space=_ee(),
        proprioception=Proprioception(
            ee_pose=EEObservationSpec(
                rotation=RotationFormat.AXIS_ANGLE,
                gripper=GripperObservationSpec(dim=2),
            )
        ),
        cameras=[_agentview()],
        instruction=False,
    )
    report = check_compatibility(policy, _benchmark())
    assert report.status is Compatibility.INCOMPATIBLE
    assert any("ee_pose" in reason for reason in report.reasons)


def test_camera_orientation_mismatch_without_a_flip_is_incompatible() -> None:
    # The benchmark publishes UPRIGHT frames; the policy was trained on flipped
    # ones. With no flip adapter the orientation convention does not match, and the
    # camera is a real spec axis now, so the pairing is INCOMPATIBLE.
    policy = PolicySignature(
        action_space=_ee(),
        cameras=[_agentview(orientation=CameraOrientation.ROTATED_180)],
        instruction=False,
    )
    report = check_compatibility(policy, _benchmark())
    assert report.status is Compatibility.INCOMPATIBLE
    assert any(
        CameraName.AGENTVIEW in reason and "conventions" in reason for reason in report.reasons
    )


def test_camera_orientation_bridged_by_rotate180_is_compatible_via_pipeline() -> None:
    # The same orientation gap, but a Rotate180Cameras in the pipeline flips the
    # declared orientation UPRIGHT -> ROTATED_180, so the chain type-checks and the
    # pairing is COMPATIBLE_VIA_PIPELINE (losslessly).
    policy = PolicySignature(
        action_space=_ee(),
        cameras=[_agentview(orientation=CameraOrientation.ROTATED_180)],
        instruction=False,
    )
    pipeline = Pipeline(observation=[Rotate180Cameras(cameras=(CameraName.AGENTVIEW,))])
    report = check_compatibility(policy, _benchmark(), pipeline)
    assert report.status is Compatibility.COMPATIBLE_VIA_PIPELINE
    assert report.lossless is True


def test_camera_shape_mismatch_surfaces_via_first_unmet() -> None:
    # A shape mismatch on a consumed camera surfaces as a conventions difference
    # with a clear, camera-named reason.
    policy = PolicySignature(
        action_space=_ee(),
        cameras=[Camera(name=CameraName.AGENTVIEW, shape=(256, 256, 3))],
        instruction=False,
    )
    report = check_compatibility(policy, _benchmark())
    assert report.status is Compatibility.INCOMPATIBLE
    assert any(
        CameraName.AGENTVIEW in reason and "conventions" in reason for reason in report.reasons
    )


def test_first_unmet_ignores_mount_provenance() -> None:
    # `mount` is provenance, not a consumed axis: a policy whose agentview is
    # declared WRIST-mounted still matches an otherwise-identical SCENE camera.
    available = _benchmark().observation_space
    wanting = ObservationSpace(cameras=(_agentview(mount=Mount.WRIST),))
    assert wanting.first_unmet(available) is None


def test_franka_ee_nests_gripper_in_ee_pose_and_a_gripper_policy_pairs_with_the_tabletop() -> None:
    # FRANKA_EE_DELTA publishes the parallel-jaw gripper qpos nested in its
    # ee_pose, so its EE value is 9-D — the native rotation is the (x, y, z, w)
    # QUATERNION robosuite emits (ADR-0001, decision 7: the embodiment records the env's TRUE
    # native form; the pairing pipeline bridges it to whatever the policy consumes).
    # A policy that consumes that same native quaternion with the same nested gripper
    # pairs without padding or a proprio rotation adapter.
    ee_pose = TABLETOP.embodiment.proprioception.ee_pose
    assert ee_pose is not None
    assert ee_pose.rotation == RotationFormat.QUATERNION
    assert ee_pose.gripper == GripperObservationSpec(dim=2)
    assert ee_pose.expected_length() == 9  # pos(3) + quat_xyzw(4) + gripper_qpos(2)
    policy = PolicySignature(
        # The tabletop's action gripper is SIGNED_OPEN_LOW (the lerobot env opens at -1),
        # so a clean match declares the same — this test is about the nested gripper
        # qpos in proprioception, not an action-side polarity conversion.
        action_space=_ee(gripper=GripperFormat.SIGNED_OPEN_LOW),
        proprioception=Proprioception(
            ee_pose=EEObservationSpec(
                rotation=RotationFormat.QUATERNION,
                gripper=GripperObservationSpec(dim=2),
            ),
        ),
        cameras=list(TABLETOP.observation_space.cameras),
        instruction=True,
    )
    assert check_compatibility(policy, TABLETOP).status is Compatibility.COMPATIBLE


def test_frame_history_is_the_spec_edge_for_a_clip_consuming_policy() -> None:
    from manifold.adapters.observation import StackFrameHistory

    # The benchmark publishes a single (256, 256, 3) frame; the policy consumes a
    # (4, 256, 256, 3) clip. The shapes differ, so without a pipeline the pairing
    # is INCOMPATIBLE — only a StackFrameHistory lengthens the camera to the clip.
    benchmark = Benchmark(
        name="suite",
        embodiment=Embodiment(
            name=EmbodimentName.FRANKA_EE_DELTA,
            action=_ee(),
            proprioception=Proprioception(
                ee_pose=EEObservationSpec(rotation=RotationFormat.AXIS_ANGLE)
            ),
        ),
        sensors=[Camera(name=CameraName.AGENTVIEW, shape=(256, 256, 3))],
        instruction=True,
    )
    policy = PolicySignature(
        action_space=_ee(),
        proprioception=benchmark.embodiment.proprioception,
        cameras=[Camera(name=CameraName.AGENTVIEW, shape=(4, 256, 256, 3))],
        instruction=True,
    )

    without = check_compatibility(policy, benchmark)
    assert without.status is Compatibility.INCOMPATIBLE

    pipeline = Pipeline(observation=[StackFrameHistory(cameras=(CameraName.AGENTVIEW,))])
    via = check_compatibility(policy, benchmark, pipeline)
    assert via.status is Compatibility.COMPATIBLE_VIA_PIPELINE


def _panda_omron_arm() -> EEActionSpace:
    # PANDA_OMRON_WHOLE_BODY's arm group, declared standalone: the action a 7-D
    # arm-only policy (Cosmos RoboCasa) emits.
    action = PANDA_OMRON_WHOLE_BODY.action
    assert isinstance(action, CompositeActionSpace)
    arm = action.groups[0]
    assert isinstance(arm, EEActionSpace)
    return arm


def _unified_whole_body() -> UnifiedActionSpace:
    # The 12-D padded buffer that BasePinWiden widens an arm action to.
    return UnifiedActionSpace(width=12, payload=_panda_omron_arm())


def _robocasa_benchmark() -> Benchmark:
    # A RoboCasa benchmark whose action is the 12-D whole-body UnifiedActionSpace.
    return Benchmark(
        name="robocasa",
        embodiment=PANDA_OMRON_WHOLE_BODY.model_copy(update={"action": _unified_whole_body()}),
        sensors=[Camera(name=CameraName.AGENTVIEW_LEFT, shape=(224, 224, 3))],
        instruction=True,
    )


def test_base_pin_widen_bridges_a_7d_arm_action_to_the_12d_whole_body_space() -> None:
    # A 7-D arm-only policy (the Cosmos RoboCasa case) emits the PANDA_OMRON_WHOLE_BODY arm
    # group; BasePinWiden widens it to the benchmark's 12-D UnifiedActionSpace by
    # appending the base-pin tail, so the action chain reaches the benchmark's space.
    policy = PolicySignature(
        action_space=_panda_omron_arm(),
        proprioception=PANDA_OMRON_WHOLE_BODY.proprioception,
        cameras=[Camera(name=CameraName.AGENTVIEW_LEFT, shape=(224, 224, 3))],
        instruction=True,
    )
    pipeline = Pipeline(action=[BasePinWiden(width=12)])
    report = check_compatibility(policy, _robocasa_benchmark(), pipeline)
    assert report.status is Compatibility.COMPATIBLE_VIA_PIPELINE
    # The widening invents the base tail, so it is lossy (a caller opts in).
    assert report.lossless is False


def test_base_pin_widen_produces_the_exact_benchmark_action_space() -> None:
    # produce() must equal the benchmark's declared 12-D action so the chain gates.
    adapter = BasePinWiden(width=12)
    arm = _panda_omron_arm()
    assert adapter.applies(arm)
    assert adapter.produce(arm) == _unified_whole_body()


def test_base_pin_widen_appends_the_pin_tail() -> None:
    # The 7-D arm action widens to 12, followed by the [0, 0, 0, 0, -1] base pin.
    arm = _panda_omron_arm()
    adapter = BasePinWiden(width=12)
    action = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    out = adapter.adapt(action, source=arm)
    assert out == [*action, 0.0, 0.0, 0.0, 0.0, -1.0]


def test_base_pin_widen_does_not_apply_to_a_full_width_action() -> None:
    # An arm action already as wide as the target has no room for the pin tail,
    # so the adapter does not fire (the termination invariant).
    wide_arm = EEActionSpace(
        rotation=RotationFormat.ROTATION_6D,  # pos3 + rot6 + gripper1 = 10
        gripper=GripperFormat.SIGNED,
        delta=True,
    )
    assert not BasePinWiden(width=7).applies(wide_arm)


# The orientation every robosuite benchmark publishes: it hands back MuJoCo's bottom-up
# buffer. The pairings below each vary one camera axis — modality, calibration — so their
# cameras carry this on the orientation axis and only the axis under test can decide the
# result.
_ROBOSUITE_ORIENTATION = CameraOrientation.FLIPPED_VERTICAL


def _tabletop_policy(*, cameras: list[Camera]) -> PolicySignature:
    """A signature that pairs with the tabletop on everything except the cameras given."""
    return PolicySignature(
        action_space=_ee(gripper=GripperFormat.SIGNED_OPEN_LOW),
        proprioception=Proprioception(
            ee_pose=EEObservationSpec(
                rotation=RotationFormat.QUATERNION,
                gripper=GripperObservationSpec(dim=2),
            ),
        ),
        cameras=cameras,
        instruction=True,
    )


def test_a_colour_only_policy_pairs_with_a_benchmark_publishing_depth() -> None:
    # The tabletop publishes metric depth beside each colour view. `first_unmet` iterates the
    # cameras the POLICY consumes, so channels it declares none of cannot affect it —
    # which is what makes publishing depth additive rather than a new benchmark
    # identity (ADR 0007).
    policy = _tabletop_policy(
        cameras=[
            Camera(
                name=CameraName.AGENTVIEW, shape=(256, 256, 3), orientation=_ROBOSUITE_ORIENTATION
            )
        ]
    )
    assert check_compatibility(policy, TABLETOP).status is Compatibility.COMPATIBLE


def test_an_rgbd_policy_pairs_with_the_tabletop() -> None:
    policy = _tabletop_policy(
        cameras=[
            Camera(
                name=CameraName.AGENTVIEW, shape=(256, 256, 3), orientation=_ROBOSUITE_ORIENTATION
            ),
            Camera(
                name=CameraName.AGENTVIEW_DEPTH,
                shape=(256, 256, 1),
                dtype="float32",
                modality=Modality.DEPTH,
                orientation=_ROBOSUITE_ORIENTATION,
            ),
        ]
    )
    assert check_compatibility(policy, TABLETOP).status is Compatibility.COMPATIBLE


def test_consuming_a_depth_camera_as_colour_is_incompatible() -> None:
    # Modality is a compared convention, so a policy asking for `agentview_depth` as a
    # uint8 colour frame does not silently pair with the float32 metres published under
    # that name. Without that comparison this is the first failure class: a plausible
    # array a name check cannot reject.
    policy = _tabletop_policy(
        cameras=[
            Camera(
                name=CameraName.AGENTVIEW_DEPTH,
                shape=(256, 256, 3),
                orientation=_ROBOSUITE_ORIENTATION,
            )
        ]
    )
    report = check_compatibility(policy, TABLETOP)
    assert report.status is Compatibility.INCOMPATIBLE
    assert any(
        CameraName.AGENTVIEW_DEPTH in reason and "conventions" in reason
        for reason in report.reasons
    )


def _calibration(
    *, fovy: float = 45.0, axes: CameraAxes = CameraAxes.OPENCV, frame: Frame = Frame.WORLD
) -> CameraCalibration:
    return CameraCalibration(
        intrinsics=CameraIntrinsics.from_fov(fovy_degrees=fovy, height=256, width=256),
        axes=axes,
        frame=frame,
    )


def test_a_policy_wanting_no_calibration_pairs_with_a_benchmark_publishing_it() -> None:
    # Asymmetric, like every other channel comparison: the tabletop declares calibration on
    # all four cameras and a policy that declares none is unaffected (ADR 0008).
    policy = _tabletop_policy(
        cameras=[
            Camera(
                name=CameraName.AGENTVIEW, shape=(256, 256, 3), orientation=_ROBOSUITE_ORIENTATION
            )
        ]
    )
    assert check_compatibility(policy, TABLETOP).status is Compatibility.COMPATIBLE


def test_a_policy_consuming_the_tabletops_calibration_pairs() -> None:
    policy = _tabletop_policy(
        cameras=[
            Camera(
                name=CameraName.AGENTVIEW,
                shape=(256, 256, 3),
                calibration=_calibration(),
                orientation=_ROBOSUITE_ORIENTATION,
            )
        ]
    )
    assert check_compatibility(policy, TABLETOP).status is Compatibility.COMPATIBLE


def test_a_field_of_view_mismatch_is_incompatible() -> None:
    # The gap a resize cannot close: same pixels, different projection. Without this
    # comparison the policy is fed a differently-projected world with nothing to say so.
    policy = _tabletop_policy(
        cameras=[
            Camera(
                name=CameraName.AGENTVIEW, shape=(256, 256, 3), calibration=_calibration(fovy=60.0)
            )
        ]
    )
    report = check_compatibility(policy, TABLETOP)
    assert report.status is Compatibility.INCOMPATIBLE
    assert any(
        CameraName.AGENTVIEW in reason and "conventions" in reason for reason in report.reasons
    )


def _camera_space(calibration: CameraCalibration) -> ObservationSpace:
    """One calibrated agentview, for comparing two descriptions of the same camera."""
    return ObservationSpace(
        cameras=(Camera(name=CameraName.AGENTVIEW, shape=(256, 256, 3), calibration=calibration),)
    )


def test_the_same_camera_stated_at_single_precision_pairs() -> None:
    # The false negative an exact comparison produces: two descriptions of one camera
    # differing in the eighth digit, because one of them was stored at float32. A
    # resize cannot bridge a field of view, but this is not one — it is the arithmetic
    # that wrote the number down. Compared at the spec, so it pins the comparison
    # rather than what the catalogue happens to declare.
    exact = _calibration()
    rounded = CameraCalibration(
        intrinsics=CameraIntrinsics(
            fx=float(np.float32(exact.intrinsics.fx)),
            fy=float(np.float32(exact.intrinsics.fy)),
            cx=float(np.float32(exact.intrinsics.cx)),
            cy=float(np.float32(exact.intrinsics.cy)),
        )
    )
    assert rounded != exact
    assert _camera_space(rounded).first_unmet(_camera_space(exact)) is None


def test_a_hundredth_of_a_degree_of_field_of_view_is_still_incompatible() -> None:
    # The tolerance absorbs how a number was written down, not what it says. A field
    # of view out by a hundredth of a degree moves the focal length by 2.5e-4 of
    # itself — 250 times the tolerance — so the comparison that matters is untouched.
    wanted = _camera_space(_calibration(fovy=45.01))
    assert wanted.first_unmet(_camera_space(_calibration())) == (
        "camera 'agentview': conventions differ"
    )


def test_a_policy_wanting_calibration_is_unmet_by_a_benchmark_without_it() -> None:
    # The other direction of the asymmetry: a policy requiring the camera's pose and
    # projection is not served by a benchmark that declares neither.
    wanted = ObservationSpace(
        cameras=(
            Camera(name=CameraName.AGENTVIEW, shape=(256, 256, 3), calibration=_calibration()),
        )
    )
    offered = ObservationSpace(cameras=(Camera(name=CameraName.AGENTVIEW, shape=(256, 256, 3)),))
    assert wanted.first_unmet(offered) == "camera 'agentview': conventions differ"


def test_an_axis_convention_mismatch_is_incompatible() -> None:
    # The silent one: a plausible 4x4 under either convention, pointing the camera
    # backwards under the wrong one.
    policy = _tabletop_policy(
        cameras=[
            Camera(
                name=CameraName.AGENTVIEW,
                shape=(256, 256, 3),
                calibration=_calibration(axes=CameraAxes.OPENGL),
            )
        ]
    )
    assert check_compatibility(policy, TABLETOP).status is Compatibility.INCOMPATIBLE


def test_an_extrinsic_frame_mismatch_is_incompatible() -> None:
    # The tabletop publishes camera-to-world; a policy requiring base-frame poses needs a
    # transform nothing in the catalogue supplies yet, so the pairing must not claim to work.
    policy = _tabletop_policy(
        cameras=[
            Camera(
                name=CameraName.AGENTVIEW,
                shape=(256, 256, 3),
                calibration=_calibration(frame=Frame.BASE),
            )
        ]
    )
    assert check_compatibility(policy, TABLETOP).status is Compatibility.INCOMPATIBLE


def test_a_signature_executing_more_moves_than_it_predicts_is_rejected() -> None:
    with pytest.raises(ValueError, match="execution_steps=11, chunk_size=10"):
        PolicySignature(action_space=_ee(), chunk_size=10, execution_steps=11)


def test_a_signature_executing_zero_moves_is_rejected() -> None:
    with pytest.raises(ValueError, match="execution_steps=0"):
        PolicySignature(action_space=_ee(), chunk_size=10, execution_steps=0)


def test_a_signature_declares_its_chunk() -> None:
    signature = PolicySignature(action_space=_ee(), chunk_size=10, execution_steps=5)
    assert (signature.chunk_size, signature.execution_steps) == (10, 5)
    default = PolicySignature(action_space=_ee())
    assert (default.chunk_size, default.execution_steps) == (1, 1)


@pytest.mark.parametrize(
    ("space", "fields"),
    [
        (EEActionSpace, {"rotation": "axis_angle", "chunk_size": 10}),
        (JointActionSpace, {"dof": 7, "chunk_size": 2}),
    ],
)
def test_a_chunked_action_space_points_at_the_signature(
    space: type[EEActionSpace | JointActionSpace], fields: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="`chunk_size` moved to `PolicySignature`"):
        space.model_validate(fields)


def test_a_benchmark_sending_the_legacy_chunk_size_of_one_still_parses() -> None:
    # Older benchmark images send `chunk_size: 1` on the action space in HELLO.
    payload = json.loads(TABLETOP.model_dump_json())
    payload["embodiment"]["action"]["chunk_size"] = 1
    parsed = Benchmark.model_validate_json(json.dumps(payload))
    assert parsed.embodiment.action == TABLETOP.embodiment.action
    assert "chunk_size" not in parsed.embodiment.action.model_dump()


# The robosuite OSC scale of a seven-value end-effector action: 0.05 m and 0.5 rad a unit.
_OSC_RANGE = ActionRange(
    low=(-1.0,) * 7, high=(1.0,) * 7, scale=(0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 1.0)
)


def test_a_policy_with_a_different_action_scale_is_refused() -> None:
    benchmark = _benchmark().model_copy(update={"action_range": _OSC_RANGE})
    metres = ActionRange(low=(-1.0,) * 7, high=(1.0,) * 7, scale=None)
    policy = PolicySignature(action_space=_ee(), instruction=False, action_range=metres)
    report = check_compatibility(policy, benchmark)
    assert report.status is Compatibility.INCOMPATIBLE
    assert report.reasons == [
        "action scale mismatch: the policy sends values at scale (1.0, 1.0, 1.0, 1.0, "
        "1.0, 1.0, 1.0), benchmark suite reads them at scale (0.05, 0.05, 0.05, 0.5, 0.5, "
        "0.5, 1.0); scale the policy's output to the benchmark's units, or state the "
        "benchmark's scale in PolicySignature.action_range if the policy already sends them"
    ]


@pytest.mark.parametrize(
    ("policy_scale", "benchmark_scale"),
    [
        (_OSC_RANGE.scale, _OSC_RANGE.scale),
        ((1.0,) * 7, None),
        ((1 / 20,) * 3 + (0.1 * 5,) * 3 + (1.0,), _OSC_RANGE.scale),
    ],
    ids=["the same scale", "a scale of one against none", "a computed scale"],
)
def test_a_policy_whose_scale_matches_the_benchmarks_pairs_without_a_warning(
    policy_scale: tuple[float, ...] | None, benchmark_scale: tuple[float, ...] | None
) -> None:
    benchmark_range = ActionRange(low=(-1.0,) * 7, high=(1.0,) * 7, scale=benchmark_scale)
    benchmark = _benchmark().model_copy(update={"action_range": benchmark_range})
    clipped = ActionRange(low=(-0.5,) * 7, high=(0.5,) * 7, scale=policy_scale)
    policy = PolicySignature(action_space=_ee(), instruction=False, action_range=clipped)
    report = check_compatibility(policy, benchmark)
    assert report.status is Compatibility.COMPATIBLE
    assert report.warnings == []


def test_a_benchmark_that_states_no_range_is_not_compared() -> None:
    metres = ActionRange(low=(-1.0,) * 7, high=(1.0,) * 7, scale=None)
    policy = PolicySignature(action_space=_ee(), instruction=False, action_range=metres)
    report = check_compatibility(policy, _benchmark())
    assert report.status is Compatibility.COMPATIBLE
    assert report.warnings == []


def test_an_unstated_policy_range_does_not_warn_for_a_benchmark_in_metres() -> None:
    metres = ActionRange(low=(-1.0,) * 7, high=(1.0,) * 7, scale=None)
    benchmark = _benchmark().model_copy(update={"action_range": metres})
    policy = PolicySignature(action_space=_ee(), instruction=False)
    report = check_compatibility(policy, benchmark)
    assert report.status is Compatibility.COMPATIBLE
    assert report.warnings == []


def test_a_pipeline_that_changes_the_number_of_values_warns_rather_than_refuses() -> None:
    benchmark = _robocasa_benchmark().model_copy(
        update={"action_range": ActionRange(low=(-1.0,) * 12, high=(1.0,) * 12)}
    )
    policy = PolicySignature(
        action_space=_panda_omron_arm(),
        cameras=[Camera(name=CameraName.AGENTVIEW_LEFT, shape=(224, 224, 3))],
        action_range=_OSC_RANGE,
    )
    report = check_compatibility(policy, benchmark, Pipeline(action=[BasePinWiden()]))
    assert report.status is Compatibility.COMPATIBLE_VIA_PIPELINE
    assert report.warnings == [
        "the pipeline turns the policy's 7 action values into the benchmark's 12, "
        "so pairing does not compare their scales"
    ]


def test_a_policy_action_range_has_one_entry_for_each_action_value() -> None:
    with pytest.raises(ValueError, match="action_range has 2 values and the action space has 7"):
        PolicySignature(action_space=_ee(), action_range=ActionRange(low=(0, 0), high=(1, 1)))


def test_a_single_embodiment_signature_serialises_with_only_a_null_action_range_added() -> None:
    camera = Camera(name=CameraName.AGENTVIEW, shape=(224, 224, 3))
    policy = PolicySignature(action_space=_ee(), cameras=[camera])
    action = {
        "kind": "ee",
        "rotation": "axis_angle",
        "gripper": "signed",
        "arm_count": 1,
        "frame": "world",
        "delta": True,
    }
    agentview = {
        "name": "agentview",
        "shape": [224, 224, 3],
        "dtype": "uint8",
        "mount": "scene",
        "modality": "rgb",
        "orientation": "upright",
        "channel_order": "rgb",
        "calibration": None,
    }
    assert policy.model_dump(mode="json") == {
        "action_space": action,
        "proprioception": {
            "ee_pose": None,
            "joint_pos": None,
            "base_pose": None,
            "torso_pos": None,
        },
        "cameras": [agentview],
        "instruction": True,
        "chunk_size": 1,
        "execution_steps": 1,
        "action_range": None,
    }
