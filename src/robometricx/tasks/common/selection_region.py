"""Target matching and projected collision geometry for selection tasks."""

from dataclasses import dataclass

import torch
from torch import Tensor

from robometricx.skills.context import PlanningMesh

from .evaluation import BatchedEvaluatorObservation, EvaluatorObservation


def match_target(target: Tensor, candidate_values: tuple[float, ...]) -> tuple[Tensor, Tensor]:
    """Return the mask of the candidate equal to the layout target and every candidate's error."""
    errors = (target - target.new_tensor(candidate_values)).abs()
    nearest = errors.argmin(dim=-1, keepdim=True)
    indices = torch.arange(len(candidate_values), device=target.device)
    return (indices == nearest) & (errors <= 1e-9), errors


@dataclass(frozen=True, slots=True)
class RegionMeasurements:
    valid: Tensor
    target_inside: Tensor
    target_upward: Tensor
    wrong_object_count: Tensor
    inside: Tensor
    property_errors: Tensor


@dataclass(frozen=True, slots=True)
class SelectionRegion:
    object_names: tuple[str, ...]
    collision_meshes_object: tuple[PlanningMesh, ...]
    region_position_env_xy_m: tuple[float, float]
    region_size_m: tuple[float, float]

    def _project_mesh(
        self, mesh: PlanningMesh, positions_env_m: Tensor, axes_env_xy: Tensor, half_size_m: Tensor,
    ) -> tuple[Tensor, Tensor]:
        vertices_object_m = torch.as_tensor(mesh.vertices_m, device=positions_env_m.device, dtype=positions_env_m.dtype)
        vertices_region_xy_m = (vertices_object_m @ axes_env_xy.transpose(-1, -2)
                                + positions_env_m[..., None, :2] - positions_env_m.new_tensor(self.region_position_env_xy_m))
        overhang_m = (vertices_region_xy_m.abs() - half_size_m).amax(dim=(-1, -2)).clamp_min(0)
        return vertices_region_xy_m, overhang_m

    def measure_region(
        self, observation: BatchedEvaluatorObservation, target: Tensor, candidate_values: tuple[float, ...],
    ) -> RegionMeasurements:
        positions_env_m = observation["positions_env_m"]
        axes_env_xy, up_dot, valid = _pose_geometry(positions_env_m, observation["orientations_env_xyzw"])
        half_size_m = positions_env_m.new_tensor(self.region_size_m) / 2
        overhangs_m, occupancies = [], []
        for index, mesh in enumerate(self.collision_meshes_object):
            vertices_region_xy_m, overhang_m = self._project_mesh(
                mesh, positions_env_m[:, index], axes_env_xy[:, index], half_size_m,
            )
            faces = torch.as_tensor(mesh.faces, device=positions_env_m.device, dtype=torch.long)
            occupancies.append(_projected_mesh_overlaps_region(vertices_region_xy_m, faces, half_size_m))
            overhangs_m.append(overhang_m)
        target_mask, property_errors = match_target(target, candidate_values)
        inside = _inside_region(valid, torch.stack(overhangs_m, dim=1))
        valid_poses = valid.all(dim=1)
        return RegionMeasurements(
            valid=valid_poses & target_mask.any(dim=1),
            target_inside=(target_mask & inside).any(dim=1),
            target_upward=(target_mask & (up_dot > torch.finfo(up_dot.dtype).eps)).any(dim=1),
            wrong_object_count=(torch.stack(occupancies, dim=1) & ~target_mask).sum(dim=1),
            inside=inside & valid_poses[:, None],
            property_errors=property_errors,
        )

    def target_constraint(
        self, observation: EvaluatorObservation, target: Tensor, candidate_values: tuple[float, ...],
    ) -> dict[str, dict[str, bool]]:
        result = {}
        target_mask, _ = match_target(target, candidate_values)
        for index in target_mask.nonzero().flatten().tolist():
            position_env_m = observation["positions_env_m"][index:index + 1]
            axes_env_xy, _, valid = _pose_geometry(position_env_m, observation["orientations_env_xyzw"][index:index + 1])
            _, overhang_m = self._project_mesh(
                self.collision_meshes_object[index], position_env_m, axes_env_xy,
                position_env_m.new_tensor(self.region_size_m) / 2,
            )
            result[self.object_names[index]] = {"inside_region": bool(_inside_region(valid, overhang_m).item())}
        return result


def _pose_geometry(positions_env_m: Tensor, orientations_env_xyzw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    norms = orientations_env_xyzw.norm(dim=-1, keepdim=True)
    x, y, z, w = (orientations_env_xyzw / norms.clamp_min(1e-8)).unbind(-1)
    axes_env_xy = torch.stack((
        1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
    ), dim=-1).unflatten(-1, (2, 3))
    valid = positions_env_m.isfinite().all(-1) & orientations_env_xyzw.isfinite().all(-1) & (norms[..., 0] > 1e-8)
    return axes_env_xy, 1 - 2*(x*x + y*y), valid


def _inside_region(valid: Tensor, overhang_m: Tensor) -> Tensor:
    return valid & (overhang_m <= 1e-6)


def _projected_mesh_overlaps_region(
    vertices_region_xy_m: Tensor, faces: Tensor, region_half_size_m: Tensor,
) -> Tensor:
    triangles_region_xy_m = vertices_region_xy_m[:, faces]
    lower_m = triangles_region_xy_m.amin(-2)
    upper_m = triangles_region_xy_m.amax(-2)
    bounds_overlap = ((lower_m < region_half_size_m - 1e-6)
                      & (upper_m > -region_half_size_m + 1e-6)).all(-1)
    edges_region_xy_m = triangles_region_xy_m.roll(-1, dims=-2) - triangles_region_xy_m
    axes_region_xy = torch.stack((-edges_region_xy_m[..., 1], edges_region_xy_m[..., 0]), -1)
    axis_norms = axes_region_xy.norm(dim=-1, keepdim=True)
    axes_region_xy = axes_region_xy / axis_norms.clamp_min(1e-8)
    projections_m = (axes_region_xy.unsqueeze(-2) * triangles_region_xy_m.unsqueeze(-3)).sum(-1)
    region_radii_m = (axes_region_xy.abs() * region_half_size_m).sum(-1)
    axes_overlap = ((projections_m.amin(-1) < region_radii_m - 1e-6)
                    & (projections_m.amax(-1) > -region_radii_m + 1e-6))
    return (bounds_overlap & (axes_overlap | (axis_norms[..., 0] <= 1e-8)).all(-1)).any(-1)
