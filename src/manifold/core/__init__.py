"""The kinds a policy and a benchmark are described in, and the check between them.

This is the mechanism layer: the primitives (embodiment, sensor, benchmark,
policy signature), the per-step values (observation, action), the wire codec, the
typed adapters and the pipeline, and `check_compatibility`. It does not decide
pairing strategy (which adapter to use, how to chain, how to default); that lives in
`recipes/`.
"""

from __future__ import annotations

from manifold.core.adapter import (
    ActionAdapter,
    ObservationAdapter,
)
from manifold.core.benchmark import (
    ActionRange,
    Benchmark,
    BenchmarkEmbodiment,
    GpuArchitecture,
)
from manifold.core.check import Compatibility, Report, check_compatibility
from manifold.core.conventions import CameraAxes, Frame, GripperFormat, RotationFormat
from manifold.core.embodiment import (
    ActionGroup,
    ActionSpace,
    BodyActionSpace,
    BodyPart,
    Command,
    CompositeActionSpace,
    EEActionSpace,
    EEObservationSpec,
    Embodiment,
    EndEffector,
    EndEffectorType,
    GripperObservationSpec,
    JointActionSpace,
    JointObservationSpec,
    ModeCut,
    Proprioception,
    SignalActionSpace,
    TaskSignal,
    UnifiedActionSpace,
)
from manifold.core.embodiment.robot import Arm, Base, Gripper, Hand, Robot, compose
from manifold.core.names import (
    CameraName,
    ControlMode,
    EmbodimentName,
)
from manifold.core.native_layout import (
    Assemble,
    BatchAxis,
    ChannelKind,
    Component,
    DtypeCast,
    LayoutEntry,
    LayoutOp,
    NativeLayout,
    Slice,
    SourceKind,
    Split,
)
from manifold.core.observation_space import ObservationSpace
from manifold.core.pipeline import Pack, Pipeline, Unpack
from manifold.core.policy import PolicySignature
from manifold.core.sensor import (
    Camera,
    CameraCalibration,
    CameraIntrinsics,
    CameraOrientation,
    ChannelOrder,
    Modality,
    Mount,
    Sensor,
)
from manifold.core.state import DEFAULT_LANE, LaneKey, PipelineState
from manifold.core.values import Action, Observation
from manifold.core.verify import VerifyCheck, VerifyReport, probe_observation, verify

__all__ = [
    "DEFAULT_LANE",
    "Action",
    "ActionAdapter",
    "ActionGroup",
    "ActionRange",
    "ActionSpace",
    "Arm",
    "Assemble",
    "Base",
    "BatchAxis",
    "Benchmark",
    "BenchmarkEmbodiment",
    "BodyActionSpace",
    "BodyPart",
    "Camera",
    "CameraAxes",
    "CameraCalibration",
    "CameraIntrinsics",
    "CameraName",
    "CameraOrientation",
    "ChannelKind",
    "ChannelOrder",
    "Command",
    "Compatibility",
    "Component",
    "CompositeActionSpace",
    "ControlMode",
    "DtypeCast",
    "EEActionSpace",
    "EEObservationSpec",
    "Embodiment",
    "EmbodimentName",
    "EndEffector",
    "EndEffectorType",
    "Frame",
    "GpuArchitecture",
    "Gripper",
    "GripperFormat",
    "GripperObservationSpec",
    "Hand",
    "JointActionSpace",
    "JointObservationSpec",
    "LaneKey",
    "LayoutEntry",
    "LayoutOp",
    "Modality",
    "ModeCut",
    "Mount",
    "NativeLayout",
    "Observation",
    "ObservationAdapter",
    "ObservationSpace",
    "Pack",
    "Pipeline",
    "PipelineState",
    "PolicySignature",
    "Proprioception",
    "Report",
    "Robot",
    "RotationFormat",
    "Sensor",
    "SignalActionSpace",
    "Slice",
    "SourceKind",
    "Split",
    "TaskSignal",
    "UnifiedActionSpace",
    "Unpack",
    "VerifyCheck",
    "VerifyReport",
    "check_compatibility",
    "compose",
    "probe_observation",
    "verify",
]
