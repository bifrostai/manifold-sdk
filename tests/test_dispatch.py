import pytest

from manifold.core.benchmark import Benchmark
from manifold.core.pipeline import Pipeline
from manifold.recipes import multi_pairing_pipeline
from tests._robots import FRANKA_EE_DELTA, FRANKA_JOINT_ABSOLUTE


def _benchmark(embodiment_name: str, robot=FRANKA_EE_DELTA) -> Benchmark:
    embodiment = robot.model_copy(update={"name": embodiment_name})
    return Benchmark(name="libero_10", embodiment=embodiment, sensors=[])


def test_the_dispatch_takes_the_pairing_with_the_advertised_embodiments_name():
    ee, joint = Pipeline(), Pipeline()
    dispatch = multi_pairing_pipeline(
        [
            (_benchmark("franka_ee_delta"), ee),
            (_benchmark("franka_joint_absolute", FRANKA_JOINT_ABSOLUTE), joint),
        ]
    )

    assert dispatch(_benchmark("franka_joint_absolute", FRANKA_JOINT_ABSOLUTE)) is joint


def test_the_dispatch_takes_the_pairing_of_the_same_robot_under_another_name():
    ee, joint = Pipeline(), Pipeline()
    dispatch = multi_pairing_pipeline(
        [
            (_benchmark("franka_ee_delta"), ee),
            (_benchmark("franka_joint_absolute", FRANKA_JOINT_ABSOLUTE), joint),
        ]
    )

    assert dispatch(_benchmark("franka")) is ee


def test_the_dispatch_refuses_a_robot_that_two_pairings_drive_under_other_names():
    dispatch = multi_pairing_pipeline(
        [(_benchmark("left_first"), Pipeline()), (_benchmark("right_first"), Pipeline())]
    )

    with pytest.raises(ValueError, match="2 pairings drive its robot, and 0 of them"):
        dispatch(_benchmark("franka"))


def test_the_dispatch_refuses_a_robot_that_no_pairing_drives():
    dispatch = multi_pairing_pipeline([(_benchmark("franka_ee_delta"), Pipeline())])

    with pytest.raises(ValueError, match="0 pairings drive its robot"):
        dispatch(_benchmark("franka", FRANKA_JOINT_ABSOLUTE))


def test_the_dispatch_takes_the_robot_rather_than_a_pairing_that_only_shares_its_name():
    ee, joint = Pipeline(), Pipeline()
    dispatch = multi_pairing_pipeline(
        [
            (_benchmark("franka"), ee),
            (_benchmark("franka_joint", FRANKA_JOINT_ABSOLUTE), joint),
        ]
    )

    assert dispatch(_benchmark("franka_joint")) is ee
