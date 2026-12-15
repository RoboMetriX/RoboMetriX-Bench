"""Episode trajectory recording configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal
from pydantic import Field, PositiveInt, StrictBool, model_validator

from robometricx.config.base import FrozenModel


DatasetName = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]


class RecordingConfig(FrozenModel):
    """Opt-in settings for native Isaac Lab episode recording."""

    output_dir: Path
    dataset_name: DatasetName
    export_mode: Literal[
        "all",
        "succeeded_only",
        "succeeded_failed_separate",
    ] = "succeeded_only"
    compression: StrictBool = True
    overwrite_existing: StrictBool = False
    record_initial_state: StrictBool = True
    record_actions: StrictBool = True
    record_processed_actions: StrictBool = True
    record_joint_observations: StrictBool = True
    record_camera_observations: StrictBool = False
    camera_buffer_mib: PositiveInt = Field(
        default=2048, description="Total pinned CPU image-buffer budget per worker, in MiB."
    )
    record_scene_state: StrictBool = False

    @model_validator(mode="after")
    def validate_dataset_name(self) -> "RecordingConfig":
        if self.dataset_name.endswith(".hdf5"):
            raise ValueError("dataset_name must not include the .hdf5 extension")
        return self


__all__ = ["RecordingConfig"]
