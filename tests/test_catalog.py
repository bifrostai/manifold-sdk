import importlib
import pkgutil

import pytest

import manifold.embodiments
from manifold.core.conventions import Frame, GripperFormat
from manifold.core.embodiment import (
    BodyActionSpace,
    CompositeActionSpace,
    EEActionSpace,
    Embodiment,
    EndEffectorType,
    JointActionSpace,
)
from manifold.core.names import ControlMode, EmbodimentName
from manifold.embodiments import ALL as EMBODIMENTS
from manifold.embodiments import FRANKA_EE_DELTA, FRANKA_MOBILE_WHOLE_BODY, PANDA_OMRON_WHOLE_BODY

# Read off the package directory, not off `ALL`, so a newly added file is checked
# whether or not the catalog has been told about it.
MODULES = sorted(
    module.name
    for module in pkgutil.iter_modules(manifold.embodiments.__path__)
    if not module.ispkg
)


@pytest.mark.parametrize("embodiment", EMBODIMENTS, ids=lambda embodiment: embodiment.name)
def test_an_embodiments_module_constant_and_name_agree(embodiment: Embodiment) -> None:
    # The catalog's naming convention, asserted mechanically: `Embodiment.name` is the
    # module it lives in and the upper-case constant that module exports, so a reader
    # who has one of the three can find the other two. What the name MEANS — the robot
    # or assembly, then its canonical control mode — a reader still has to check.
    module = importlib.import_module(f"manifold.embodiments.{embodiment.name}")
    assert getattr(module, embodiment.name.upper()) is embodiment
    assert getattr(manifold.embodiments, embodiment.name.upper()) is embodiment


def _arms_with_grippers(embodiment: Embodiment) -> int:
    """The arms of the embodiment's action that end in a gripper command."""
    action = embodiment.action
    groups = action.groups if isinstance(action, CompositeActionSpace) else (action,)
    return sum(
        group.arm_count
        for group in groups
        if isinstance(group, (EEActionSpace, JointActionSpace)) and group.gripper is not None
    )


@pytest.mark.parametrize("embodiment", EMBODIMENTS, ids=lambda embodiment: embodiment.name)
def test_each_embodiment_declares_a_gripper_for_each_arm_with_a_gripper_command(
    embodiment: Embodiment,
) -> None:
    assert embodiment.end_effectors is not None
    grippers = [
        end_effector.name
        for end_effector in embodiment.end_effectors
        if end_effector.end_effector_type is EndEffectorType.GRIPPER
    ]
    # A gripper is named by its arm's position among the arms, as the replay names it.
    assert grippers == [str(position) for position in range(_arms_with_grippers(embodiment))]


def test_every_embodiment_in_the_catalog_has_a_distinct_name() -> None:
    # A repeated name is a silent pairing bug rather than an import error: a policy
    # server keys its pipelines on (benchmark name, embodiment name), so two entries
    # sharing a name make one of them unreachable.
    names = [embodiment.name for embodiment in EMBODIMENTS]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("module_name", MODULES)
def test_an_embodiments_name_ends_in_a_canonical_control_mode(module_name: str) -> None:
    # The half of the convention the per-entry check cannot see: a name that agrees with
    # itself can still invent a control mode. The suffix has to be one the SDK defines,
    # and the name has to start with a robot or an assembly.
    mode = next((mode for mode in ControlMode if module_name.endswith(f"_{mode}")), None)
    assert mode is not None, f"{module_name}: must end in one of {[m.value for m in ControlMode]}"
    assert module_name[: -len(mode) - 1], f"{module_name}: must start with a robot or an assembly"


def test_every_embodiments_module_is_listed_in_the_catalog() -> None:
    # `ALL` is both what a consumer enumerates and what the per-entry checks iterate, so a
    # module missing from it is invisible to a user and to every other test in this file.
    assert sorted(embodiment.name for embodiment in EMBODIMENTS) == MODULES


def test_embodiment_names_keep_the_strings_that_registered_versions_pair_on():
    # `EmbodimentName` lists exactly the shipped embodiments, under the strings a hello
    # and a registered version already carry.
    assert {name.value for name in EmbodimentName} == {
        "aloha_agilex_joint_absolute",
        "droid_joint_absolute",
        "franka_ee_delta",
        "franka_joint_absolute",
        "franka_mobile_whole_body",
        "panda_omron_whole_body",
        "rby1_wuji2_joint_absolute",
        "widowx_ee_delta",
    }
    assert {name.value for name in EmbodimentName} == set(MODULES)


def test_camera_names_keep_the_strings_that_registered_versions_pair_on():
    from manifold.sensors import CameraName

    assert {name.value for name in CameraName} == {
        "agentview",
        "agentview_depth",
        "agentview_left",
        "agentview_left_depth",
        "agentview_right",
        "agentview_right_depth",
        "head",
        "head_left",
        "head_right",
        "left_wrist",
        "over_shoulder_left",
        "over_shoulder_right",
        "right_wrist",
        "wrist",
        "wrist_depth",
    }


def test_the_robosuite_panda_grippers_close_at_plus_one():
    # PandaOmron and the LIBERO Franka both drive robosuite's PandaGripper, whose
    # `format_action` closes at +1 and opens at -1.
    omron = PANDA_OMRON_WHOLE_BODY.action
    franka = FRANKA_EE_DELTA.action
    assert isinstance(omron, CompositeActionSpace) and isinstance(omron.groups[0], EEActionSpace)
    assert isinstance(franka, EEActionSpace)

    assert omron.groups[0].gripper is GripperFormat.SIGNED_OPEN_LOW
    assert franka.gripper is GripperFormat.SIGNED_OPEN_LOW


def test_panda_omron_declares_its_whole_body():
    action = PANDA_OMRON_WHOLE_BODY.action
    proprio = PANDA_OMRON_WHOLE_BODY.proprioception

    assert isinstance(action, CompositeActionSpace)
    assert action.slices() == [
        ("ee", 0, 7),
        ("mobile_base", 7, 10),
        ("torso", 10, 11),
        ("mode_slot", 11, 12),
    ]
    widths = [getattr(proprio, field) for field in proprio.spec_fields()]
    assert sum(spec.expected_length() for spec in widths if spec is not None) == 24


def test_the_mobile_franka_moves_its_base_from_the_mount_point_then_its_arm():
    action = FRANKA_MOBILE_WHOLE_BODY.action

    assert isinstance(action, CompositeActionSpace)
    assert action.slices() == [("mobile_base", 0, 3), ("ee", 3, 10)]
    base = action.groups[0]
    assert isinstance(base, BodyActionSpace)
    assert base.frame is Frame.MOUNT
