"""Apply camera-visible task guides and per-episode asset colors."""

from collections.abc import Sequence

import omni.usd
import torch
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import EventTermCfg, ManagerTermBase
from pxr import Gf, Sdf, UsdGeom, UsdShade

from robometricx.isaaclab.mdp.events import resolve_env_ids
from robometricx.tasks.common.placement import PlacementContext
from robometricx.tasks.common.task import EvaluationMode, Task
from robometricx.tasks.common.visuals import VisualCuboid


class UpdateTaskVisuals(ManagerTermBase):
    """Keep the task's USD visual guides aligned with its current layout."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._task: Task = cfg.params["task"]
        self._context: PlacementContext = cfg.params["context"]
        self._stage = omni.usd.get_context().get_stage()
        self._root_path = "/World/TaskVisuals"
        UsdGeom.Scope.Define(self._stage, self._root_path)
        UsdGeom.Scope.Define(self._stage, f"{self._root_path}/Materials")
        self._materials: dict[tuple[float, float, float], UsdShade.Material] = {}
        self._asset_materials: dict[tuple[int, str], UsdShade.Shader] = {}
        self._cubes: list[list[UsdGeom.Cube]] = [[] for _ in range(env.num_envs)]
        self._meshes: list[list[UsdGeom.Mesh]] = [[] for _ in range(env.num_envs)]

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: Sequence[int] | torch.Tensor | slice | None,
        task: Task,
        context: PlacementContext,
    ) -> None:
        del task, context
        layouts = env.event_manager.get_term_cfg("task_layout").func.layouts
        for env_id in resolve_env_ids(env_ids, env.num_envs):
            origin_world_m = env.scene.env_origins[env_id].tolist()
            visuals = self._task.visuals(self._context, layouts[env_id])
            cuboids = visuals.cuboids + (
                visuals.assistance_cuboids if self._task.config.evaluation.mode == EvaluationMode.VISUAL_ASSISTED else ()
            )
            cubes, meshes = self._cubes[env_id], self._meshes[env_id]
            for prims, count in ((cubes, len(cuboids)), (meshes, len(visuals.meshes))):
                for prim in prims[count:]:
                    self._stage.RemovePrim(prim.GetPath())
                del prims[count:]
            for index, guide in enumerate(visuals.meshes):
                if index == len(meshes):
                    mesh = UsdGeom.Mesh.Define(self._stage, f"{self._root_path}/env_{env_id}/mesh_{index}")
                    mesh.CreateSubdivisionSchemeAttr("none")
                    mesh.CreateDoubleSidedAttr(True)
                    mesh.AddTranslateOp()
                    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self._material(guide.color_rgb))
                    meshes.append(mesh)
                mesh = meshes[index]
                mesh.GetPointsAttr().Set([Gf.Vec3f(*point) for point in guide.vertices_m])
                mesh.GetFaceVertexCountsAttr().Set(guide.face_vertex_counts)
                mesh.GetFaceVertexIndicesAttr().Set(guide.face_vertex_indices)
                mesh.GetOrderedXformOps()[0].Set(Gf.Vec3d(*(
                    coordinate + origin for coordinate, origin in zip(
                        guide.position_env_m, origin_world_m, strict=True,
                    )
                )))
            for asset_name, color in visuals.asset_colors.items():
                key = env_id, asset_name
                if key not in self._asset_materials:
                    path = f"{self._root_path}/Materials/env_{env_id}_{asset_name}"
                    material = UsdShade.Material.Define(self._stage, path)
                    shader = UsdShade.Shader.Define(self._stage, f"{path}/Surface")
                    shader.CreateIdAttr("UsdPreviewSurface")
                    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
                    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.34)
                    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                    root = f"{env.scene.env_prim_paths[env_id]}/Task/Objects/{asset_name}"
                    UsdShade.MaterialBindingAPI.Apply(self._stage.GetPrimAtPath(f"{root}/visual")).Bind(material)
                    self._asset_materials[key] = shader
                self._asset_materials[key].GetInput("diffuseColor").Set(Gf.Vec3f(*color))
            for index, cuboid in enumerate(cuboids):
                if index == len(cubes):
                    cubes.append(self._create_cuboid(env_id, index, cuboid))
                translation, orientation, scale = cubes[index].GetOrderedXformOps()
                position_world_m = [
                    coordinate + origin
                    for coordinate, origin in zip(cuboid.position_env_m, origin_world_m, strict=True)
                ]
                translation.Set(Gf.Vec3d(*position_world_m))
                x, y, z, w = cuboid.orientation_env_xyzw
                orientation.Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
                scale.Set(Gf.Vec3f(*cuboid.size_m))

    def _create_cuboid(
        self, env_id: int, index: int, cuboid: VisualCuboid,
    ) -> UsdGeom.Cube:
        env_path = f"{self._root_path}/env_{env_id}"
        UsdGeom.Scope.Define(self._stage, env_path)
        cube = UsdGeom.Cube.Define(self._stage, f"{env_path}/guide_{index}")
        cube.CreateSizeAttr(1.0)
        cube.CreateExtentAttr([
            Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5),
        ])
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(self._material(cuboid.color_rgb))
        cube.AddTranslateOp()
        cube.AddOrientOp()
        cube.AddScaleOp()
        return cube

    def _material(self, color_rgb: tuple[float, float, float]) -> UsdShade.Material:
        if color_rgb not in self._materials:
            path = f"{self._root_path}/Materials/color_{len(self._materials)}"
            material = UsdShade.Material.Define(self._stage, path)
            shader = UsdShade.Shader.Define(self._stage, f"{path}/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color_rgb))
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            self._materials[color_rgb] = material
        return self._materials[color_rgb]
