"""Resolve articulation assets and their link-frame collision geometry."""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Self

from pydantic import Field, model_validator

from robometricx.skills.context import PlanningMesh
from robometricx.skills.models import Pose
from .collision_mesh import load_link_collision_mesh

from robometricx.config.base import (
    AssetReference, FrozenModel, Name, NonNegativeFloat, Position3, PositiveFloat, require_unique,
)


class JointFrictionConfig(FrozenModel):
    """Joint resistance in N and N s/m, or Nm and Nm s/rad for rotary joints."""

    static_friction: NonNegativeFloat
    dynamic_friction: NonNegativeFloat
    viscous_friction: NonNegativeFloat


class ArticulatedObjectAssetConfig(FrozenModel):
    name: Name
    usd_path: AssetReference
    metadata_path: AssetReference
    joint_friction: dict[Name, JointFrictionConfig] = Field(min_length=1)


class ArticulatedObjectSetConfig(FrozenModel):
    name: Name
    objects: tuple[ArticulatedObjectAssetConfig, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_names(self) -> Self:
        require_unique(tuple(asset.name for asset in self.objects), "object names")
        return self


class ArticulatedJointMetadata(FrozenModel):
    """Authored scalar joint frames; limits are in metres or radians by joint type."""

    joint_type: Literal['prismatic', 'revolute']
    joint_limits: tuple[float, float]
    axis_joint: Position3
    joint_pose_base: Pose
    body_pose_joint: Pose
    body_name: Name
    driven: bool


class ArticulatedObjectMetadata(FrozenModel):
    size: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    moving_body_name: Name
    joints: dict[Name, ArticulatedJointMetadata]


class ArticulatedObjects:
    """Shared geometry and grasp bindings for authored articulation links."""

    def __init__(self, config: ArticulatedObjectSetConfig) -> None:
        self.config = config
        self._assets = {asset.name: asset for asset in config.objects}
        self._metadata = {}
        for name, asset in self._assets.items():
            document = json.loads(Path(asset.metadata_path).read_text())
            if document['meters_per_unit'] != 1 or document['up_axis'] != 'Z':
                raise ValueError('Articulation assets must use metres and Z-up')
            if document['grasp_frame'] not in document['links'].values():
                raise ValueError('Grasp frame must identify an articulation link')
            usd_path = Path(asset.usd_path).resolve()
            vertices_object_m = load_link_collision_mesh(
                usd_path, document['root_prim'], usd_path.stat().st_mtime_ns,
            ).vertices_m
            self._metadata[name] = ArticulatedObjectMetadata(
                size=tuple(
                    float(value) for value in vertices_object_m.max(axis=0) - vertices_object_m.min(axis=0)
                ),
                moving_body_name=Path(document['grasp_frame']).name,
                joints=_load_joint_metadata(usd_path, document['root_prim']),
            )

    @property
    def assets(self) -> Mapping[str, ArticulatedObjectAssetConfig]:
        return MappingProxyType(self._assets)

    @property
    def metadata(self) -> Mapping[str, ArticulatedObjectMetadata]:
        return MappingProxyType(self._metadata)

    @property
    def sizes_m(self) -> dict[str, tuple[float, float, float]]:
        return {name: metadata.size for name, metadata in self._metadata.items()}

    def link_planning_meshes(self, name: str) -> dict[str, PlanningMesh]:
        asset = self._assets[name]
        document = json.loads(Path(asset.metadata_path).read_text())
        usd_path = Path(asset.usd_path).resolve()
        return {
            Path(body_path).name: load_link_collision_mesh(
                usd_path, body_path, usd_path.stat().st_mtime_ns,
            )
            for body_path in document['links'].values()
        }


def _load_joint_metadata(usd_path: Path, root_path: str) -> dict[str, ArticulatedJointMetadata]:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    def pose_from_transform(transform: Gf.Matrix4d) -> Pose:
        orientation = transform.ExtractRotationQuat()
        return Pose(
            tuple(transform.ExtractTranslation()),
            (*orientation.GetImaginary(), orientation.GetReal()),
        )

    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetPrimAtPath(root_path)
    transforms = UsdGeom.XformCache(0.0)
    base_transform_world_inverse = transforms.GetLocalToWorldTransform(root).GetInverse()
    joints: dict[str, ArticulatedJointMetadata] = {}
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.PrismaticJoint):
            joint = UsdPhysics.PrismaticJoint(prim)
            joint_type, limit_scale = 'prismatic', 1.0
        elif prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            joint_type, limit_scale = 'revolute', math.pi / 180.0
        else:
            continue
        parent_path, = joint.GetBody0Rel().GetTargets()
        body_path, = joint.GetBody1Rel().GetTargets()
        parent_transform_base = (
            transforms.GetLocalToWorldTransform(stage.GetPrimAtPath(parent_path))
            * base_transform_world_inverse
        )
        joint_transforms = tuple(
            Gf.Matrix4d().SetRotate(Gf.Quatd(prim.GetAttribute(f'physics:localRot{index}').Get()))
            .SetTranslateOnly(Gf.Vec3d(prim.GetAttribute(f'physics:localPos{index}').Get()))
            for index in (0, 1)
        )
        joints[prim.GetName()] = ArticulatedJointMetadata(
            joint_type=joint_type,
            joint_limits=(joint.GetLowerLimitAttr().Get() * limit_scale, joint.GetUpperLimitAttr().Get() * limit_scale),
            axis_joint=tuple(float(axis == joint.GetAxisAttr().Get()) for axis in ('X', 'Y', 'Z')),
            joint_pose_base=pose_from_transform(joint_transforms[0] * parent_transform_base),
            body_pose_joint=pose_from_transform(joint_transforms[1].GetInverse()),
            body_name=body_path.name,
            driven=bool(UsdPhysics.DriveAPI.GetAll(prim)),
        )
    return joints
