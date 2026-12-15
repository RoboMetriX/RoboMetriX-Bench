"""One loading boundary for preview, collection, evaluation, and replay."""

from pathlib import Path

from robometricx.config.loader import load_config

from .common.articulated_object import ArticulatedObjects, ArticulatedObjectSetConfig
from .common.rigid_object import ObjectSetConfig, RigidObjects
from .common.task import EvaluationMode, Task
from .surface_gap_placement.task import SurfaceGapPlacementTask, SurfaceGapPlacementTaskConfig
from .arc_slide_block.task import ArcSlideBlockTask, ArcSlideBlockTaskConfig
from .volume_select.task import VolumeSelectTask, VolumeSelectTaskConfig
from .area_select.task import AreaSelectTask, AreaSelectTaskConfig
from .circular_placement.task import CircularPlacementTask, CircularPlacementTaskConfig
from .equal_spacing.task import EqualSpacingTask, EqualSpacingTaskConfig
from .length_select.task import LengthSelectTask, LengthSelectTaskConfig
from .metric_gap_placement.task import MetricGapPlacementTask, MetricGapPlacementTaskConfig
from .metric_select.task import MetricSelectTask, MetricSelectTaskConfig
from .metric_overhang_push.task import MetricOverhangPushTask, MetricOverhangPushTaskConfig
from .position_placement.task import PositionPlacementTask, PositionPlacementTaskConfig
from .open_laptop.task import OpenLaptopTask, OpenLaptopTaskConfig
from .pull_drawer.task import PullDrawerTask, PullDrawerTaskConfig
from .push_object.task import PushObjectTask, PushObjectTaskConfig
from .rectangle_formation.task import RectangleFormationTask, RectangleFormationTaskConfig
from .rod_angle.task import RodAngleTask, RodAngleTaskConfig
from .rotate_pointer.task import RotatePointerTask, RotatePointerTaskConfig
from .slide_block.task import SlideBlockTask, SlideBlockTaskConfig
from .stack_to_height.task import StackToHeightTask, StackToHeightTaskConfig
from .two_anchor_placement.task import (
    TwoAnchorPlacementTask,
    TwoAnchorPlacementTaskConfig,
)

TASKS = {
    "open_laptop": (OpenLaptopTaskConfig, OpenLaptopTask, ArticulatedObjectSetConfig, ArticulatedObjects),
    "surface_gap_placement": (SurfaceGapPlacementTaskConfig, SurfaceGapPlacementTask, ObjectSetConfig, RigidObjects),
    "arc_slide_block": (ArcSlideBlockTaskConfig, ArcSlideBlockTask, ArticulatedObjectSetConfig, ArticulatedObjects),
    "volume_select": (VolumeSelectTaskConfig, VolumeSelectTask, ObjectSetConfig, RigidObjects),
    "area_select": (AreaSelectTaskConfig, AreaSelectTask, ObjectSetConfig, RigidObjects),
    "metric_overhang_push": (MetricOverhangPushTaskConfig, MetricOverhangPushTask, ObjectSetConfig, RigidObjects),
    "push_object": (PushObjectTaskConfig, PushObjectTask, ObjectSetConfig, RigidObjects),
    "rectangle_formation": (RectangleFormationTaskConfig, RectangleFormationTask, ObjectSetConfig, RigidObjects),
    "rod_angle": (RodAngleTaskConfig, RodAngleTask, ObjectSetConfig, RigidObjects),
    "circular_placement": (
        CircularPlacementTaskConfig, CircularPlacementTask,
        ObjectSetConfig, RigidObjects,
    ),
    "position_placement": (
        PositionPlacementTaskConfig, PositionPlacementTask,
        ObjectSetConfig, RigidObjects,
    ),
    "metric_select": (
        MetricSelectTaskConfig, MetricSelectTask,
        ObjectSetConfig, RigidObjects,
    ),
    "metric_gap_placement": (
        MetricGapPlacementTaskConfig, MetricGapPlacementTask,
        ObjectSetConfig, RigidObjects,
    ),
    "stack_to_height": (
        StackToHeightTaskConfig, StackToHeightTask,
        ObjectSetConfig, RigidObjects,
    ),
    'rotate_pointer': (
        RotatePointerTaskConfig, RotatePointerTask,
        ArticulatedObjectSetConfig, ArticulatedObjects,
    ),
    "equal_spacing": (
        EqualSpacingTaskConfig, EqualSpacingTask,
        ObjectSetConfig, RigidObjects,
    ),
    "two_anchor_placement": (
        TwoAnchorPlacementTaskConfig, TwoAnchorPlacementTask,
        ObjectSetConfig, RigidObjects,
    ),
    'slide_block': (
        SlideBlockTaskConfig, SlideBlockTask,
        ArticulatedObjectSetConfig, ArticulatedObjects,
    ),
    "length_select": (
        LengthSelectTaskConfig, LengthSelectTask,
        ObjectSetConfig, RigidObjects,
    ),
    'pull_drawer': (
        PullDrawerTaskConfig, PullDrawerTask,
        ArticulatedObjectSetConfig, ArticulatedObjects,
    ),
}


def load_task(
    task_id: str,
    *,
    project_root: Path,
    asset_root: Path,
    config_path: Path | None = None,
    object_set_path: Path | None = None,
    evaluation_mode: EvaluationMode | None = None,
) -> Task:
    """Load one task variant and validate its object collection.

    Omit config_path to use configs/tasks/<task_id>/default.yml. Omit
    object_set_path to use the variant's collection; supply it to swap objects.
    """
    try:
        config_type, task_type, object_set_type, objects_type = TASKS[task_id]
    except KeyError as error:
        raise ValueError(f"unknown task: {task_id!r}") from error
    config = load_config(
        config_path if config_path is not None
        else project_root / "configs/tasks" / task_id / "default.yml",
        config_type,
    )
    if config.task != task_id:
        raise ValueError(f"config task {config.task!r} does not match {task_id!r}")
    if evaluation_mode is not None:
        document = config.model_dump()
        document["evaluation"]["mode"] = evaluation_mode
        config = config_type.model_validate(document)
    if object_set_path is not None:
        config = config.model_copy(update={"object_set": str(object_set_path.resolve())})
    objects = objects_type(load_config(config.object_set, object_set_type, asset_root=asset_root))
    return task_type(config, objects)
