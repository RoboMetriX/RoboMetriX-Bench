"""Convex planning hulls derived from an asset's authored collision geometry."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

from robometricx.skills.context import PlanningMesh


def load_planning_mesh(
    usd_path: Path,
    scale: tuple[float, float, float],
    grid_resolution_m: float,
) -> PlanningMesh | None:
    """Build a hull on the configured grid; return None for absent or degenerate geometry."""
    resolved_usd_path = usd_path.resolve()
    return _cached_planning_mesh(
        str(resolved_usd_path),
        resolved_usd_path.stat().st_mtime_ns,
        scale,
        grid_resolution_m,
    )


@cache
def _cached_planning_mesh(
    usd_path: str,
    _usd_modified_ns: int,
    scale: tuple[float, float, float],
    grid_resolution_m: float,
) -> PlanningMesh | None:
    collision_vertices_object_m = _collision_vertices_object_m(usd_path)
    if collision_vertices_object_m is None:
        return None
    # SciPy loads OpenBLAS, which must not be imported before Isaac Lab forks.
    from scipy.spatial import ConvexHull, QhullError

    collision_vertices_object_m *= np.asarray(scale)
    hull_input_vertices_object_m = np.unique(
        np.round(collision_vertices_object_m / grid_resolution_m) * grid_resolution_m,
        axis=0,
    )
    try:
        hull = ConvexHull(hull_input_vertices_object_m)
    except QhullError:
        return None
    hull_vertices_object_m = hull_input_vertices_object_m[hull.vertices]
    input_to_hull_vertex = np.full(len(hull_input_vertices_object_m), -1, dtype=np.int64)
    input_to_hull_vertex[hull.vertices] = np.arange(len(hull.vertices))
    hull_faces = input_to_hull_vertex[hull.simplices]
    # Qhull orients each facet independently; mesh SDF queries need outward faces.
    face_normals_object = np.cross(
        hull_vertices_object_m[hull_faces[:, 1]] - hull_vertices_object_m[hull_faces[:, 0]],
        hull_vertices_object_m[hull_faces[:, 2]] - hull_vertices_object_m[hull_faces[:, 0]],
    )
    outward_normals_object = hull.equations[:, :3]
    inward_faces = np.sum(face_normals_object * outward_normals_object, axis=1) < 0.0
    hull_faces[inward_faces] = hull_faces[inward_faces][:, [0, 2, 1]]
    return PlanningMesh(hull_vertices_object_m, hull_faces)


def _collision_vertices_object_m(usd_path: str) -> np.ndarray | None:
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    transforms = UsdGeom.XformCache(0.0)
    mesh_vertices_object_m = []
    for prim in stage.Traverse():
        if not (prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh)):
            continue
        mesh_transform_object = np.asarray(transforms.GetLocalToWorldTransform(prim))
        # USD applies affine transforms to row vectors.
        mesh_vertices_object_m.append(
            np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
            @ mesh_transform_object[:3, :3]
            + mesh_transform_object[3, :3]
        )
    if not mesh_vertices_object_m:
        return None
    return np.concatenate(mesh_vertices_object_m)


__all__ = ["load_planning_mesh"]


@cache
def load_link_collision_mesh(
    usd_path: Path, body_path: str, usd_modified_ns: int,
) -> PlanningMesh:
    """Retain a body's enabled collision surfaces in its own frame."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    body = stage.GetPrimAtPath(body_path)
    transforms = UsdGeom.XformCache(0.0)
    body_transform_world_inverse = transforms.GetLocalToWorldTransform(body).GetInverse()
    vertices_object_m = []
    faces = []
    vertex_offset = 0
    for prim in Usd.PrimRange(body):
        if not (prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh)):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        mesh = UsdGeom.Mesh(prim)
        mesh_transform_object = np.asarray(
            transforms.GetLocalToWorldTransform(prim) * body_transform_world_inverse,
        )
        points_object_m = (
            np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            @ mesh_transform_object[:3, :3] + mesh_transform_object[3, :3]
        )
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        index_offset = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            polygon = indices[index_offset:index_offset + count] + vertex_offset
            faces.extend((polygon[0], polygon[index], polygon[index + 1]) for index in range(1, count - 1))
            index_offset += count
        vertices_object_m.append(points_object_m)
        vertex_offset += len(points_object_m)
    if not vertices_object_m:
        raise ValueError(f'No collision mesh for {body_path!r} in {usd_path}')
    return PlanningMesh(np.concatenate(vertices_object_m), np.asarray(faces, dtype=np.int64))
