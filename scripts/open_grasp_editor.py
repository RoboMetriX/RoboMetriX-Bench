"""Load asset grasp annotations into Isaac Sim's Grasp Editor."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import TYPE_CHECKING

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from robometricx.config.loader import load_config
from robometricx.config.models.grasp import AssetGraspsConfig
from robometricx.config.models.robot import RobotConfig
from robometricx.skills.geometry import compose_pose, inverse_pose
from robometricx.skills.models import Pose

if TYPE_CHECKING:
    from isaacsim import SimulationApp
    from isaacsim.robot_setup.grasp_editor.ui_builder import UIBuilder
    from pxr import Usd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object_usd", type=Path, help="Object USD beside grasps-<robot>.yaml")
    parser.add_argument(
        "--robot-config", type=Path, default=PROJECT_ROOT / "configs/robots/franka_panda.yml",
        help="Robot configuration.",
    )
    args = parser.parse_args()
    args.object_usd = args.object_usd.expanduser().resolve()
    if not args.object_usd.is_file():
        parser.error(f"Object USD does not exist: {args.object_usd}")
    return args


def prepare_object_frame(stage: Usd.Stage, object_usd: Path) -> str:
    """Expose the bound grasp link as a free rigid body in the editor session."""
    from pxr import PhysxSchema, Sdf, Usd, UsdPhysics

    source_stage = Usd.Stage.Open(str(object_usd))
    source_root_path = source_stage.GetDefaultPrim().GetPath()
    metadata_path = object_usd.with_name("metadata.json")
    source_frame_path = source_root_path
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        source_frame_path = Sdf.Path(metadata.get("grasp_frame", str(source_root_path)))
    source_frame = source_stage.GetPrimAtPath(source_frame_path)
    if not source_frame or not source_frame_path.HasPrefix(source_root_path):
        raise ValueError(f"Grasp frame must exist under {source_root_path}: {source_frame_path}")
    object_frame_path = source_frame_path.ReplacePrefix(source_root_path, Sdf.Path("/World/Object"))
    if source_frame_path != source_root_path:
        if not source_frame.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"The bound grasp link must be a rigid body: {source_frame_path}")
        # Grasp Editor moves a free object during import and gravity testing.
        for prim in reversed(list(Usd.PrimRange(stage.GetPrimAtPath("/World/Object")))):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
            if prim.IsA(UsdPhysics.Joint) or (
                prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetPath() != object_frame_path
            ):
                prim.SetActive(False)
    return str(object_frame_path)


def create_scene(object_usd: Path, robot: RobotConfig) -> tuple[str, str]:
    import omni.usd
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    physics_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics_scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    physics_scene.CreateGravityMagnitudeAttr(9.81)
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(1500.0)
    for path, source in (("/World/Robot", Path(robot.usd_path)), ("/World/Object", object_usd)):
        source_stage = Usd.Stage.Open(str(source))
        if not source_stage.GetDefaultPrim():
            raise ValueError(f"USD must have a default prim: {source}")
        if UsdGeom.GetStageMetersPerUnit(source_stage) != 1.0:
            raise ValueError(f"USD must use metres: {source}")
        stage.DefinePrim(path, "Xform").GetReferences().AddReference(str(source))

    robot_prim = stage.GetPrimAtPath("/World/Robot")
    for prim in Usd.PrimRange(robot_prim):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            api.CreateArticulationEnabledAttr(True)
            api.CreateEnabledSelfCollisionsAttr(robot.self_collisions)
    parents = [p for p in Usd.PrimRange(robot_prim) if p.GetName() == robot.kinematics.tcp.parent_frame]
    # X5 repeats link names under visual/collision geometry; Piper uses a nonrigid TCP helper.
    rigid_parents = [p for p in parents if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if rigid_parents:
        parents = rigid_parents
    if len(parents) != 1:
        raise ValueError(f"Expected one TCP parent {robot.kinematics.tcp.parent_frame!r}, found {len(parents)}")
    tcp_path = str(parents[0].GetPath().AppendChild("GraspTCP"))
    tcp = UsdGeom.Xform.Define(stage, tcp_path)
    tcp.AddTranslateOp().Set(Gf.Vec3d(*robot.kinematics.tcp.position_m))
    tcp_orientation_parent_xyzw = robot.kinematics.tcp.orientation_xyzw
    tcp.AddOrientOp().Set(Gf.Quatf(
        tcp_orientation_parent_xyzw[3], Gf.Vec3f(*tcp_orientation_parent_xyzw[:3]),
    ))
    return tcp_path, prepare_object_frame(stage, object_usd)


def write_import_file(
    path: Path, robot: RobotConfig, grasps: AssetGraspsConfig, tcp_path: str, object_frame_path: str,
) -> None:
    if grasps.tcp.parent_frame != robot.kinematics.tcp.parent_frame:
        raise ValueError("Grasp and robot TCP parent frames must match for TCP conversion")
    recorded_tcp_pose_parent = Pose(grasps.tcp.position_m, grasps.tcp.orientation_xyzw)
    tcp_pose_parent = Pose(robot.kinematics.tcp.position_m, robot.kinematics.tcp.orientation_xyzw)
    candidates = {}
    for candidate in grasps.candidates:
        if candidate.robot != robot.name:
            raise ValueError(f"Candidate {candidate.candidate_id} belongs to {candidate.robot}, not {robot.name}")
        if set(candidate.closed_joint_positions_m) != set(robot.gripper.joint_names):
            raise ValueError(f"Candidate {candidate.candidate_id}: gripper joint names do not match robot")
        recorded_tcp_pose_object = Pose(
            candidate.pose_object_tcp_xyz_xyzw[:3], candidate.pose_object_tcp_xyz_xyzw[3:],
        )
        parent_pose_object = compose_pose(recorded_tcp_pose_object, inverse_pose(recorded_tcp_pose_parent))
        tcp_pose_object = compose_pose(parent_pose_object, tcp_pose_parent)
        candidates[f"grasp_{candidate.candidate_id}"] = {
            "confidence": 1.0,
            "position": list(tcp_pose_object.position_m),
            "orientation": {
                "w": tcp_pose_object.orientation_xyzw[3],
                "xyz": list(tcp_pose_object.orientation_xyzw[:3]),
            },
            "cspace_position": dict(candidate.closed_joint_positions_m),
            "pregrasp_cspace_position": {
                name: robot.initial_joint_positions[name] for name in robot.gripper.joint_names
            },
        }
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump({
            "format": "isaac_grasp", "format_version": 1.0,
            "object_frame": object_frame_path, "gripper_frame": tcp_path, "grasps": candidates,
        }, stream, sort_keys=False)


def update_until(app: SimulationApp, ready: Callable[[], bool], description: str) -> None:
    deadline = time.monotonic() + 60.0
    while not ready():
        if not app.is_running() or time.monotonic() > deadline:
            raise RuntimeError(f"Timed out waiting for {description}")
        app.update()


def open_editor(
    app: SimulationApp, robot: RobotConfig, tcp_path: str, object_frame_path: str, import_path: Path,
) -> UIBuilder:
    import numpy as np
    import omni.physx
    import omni.ui as ui
    import omni.usd
    from isaacsim.core.experimental.utils.xform import get_world_pose
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.gui.components.element_wrappers import ScrollingWindow
    from isaacsim.robot_setup.grasp_editor.ui_builder import UIBuilder
    from pxr import PhysicsSchemaTools

    # Isaac Sim 6.0.1 exposes the importer, but UI setup uses its UIBuilder internals.
    class AssetGraspEditor(UIBuilder):
        def __init__(self) -> None:
            super().__init__()
            self.gravity_enabled = False

        def _on_run_test_a_text(self) -> None:
            grasp = self._import_data_editor.data["grasps"][self._grasp_dropdown.get_selection()]
            # Native import displays the recorded closed state. Simulate from pregrasp.
            for name, value in grasp["pregrasp_cspace_position"].items():
                self._joint_settings_ui_state.set_open_position(name, value)
            self._last_grasp_test_results = None
            self.gravity_enabled = False
            self._rigid_body.set_enabled_gravities(False)
            self._import_frame.enabled = False
            super()._on_run_test_a_text()

        def _update_test(self, step: float, context: object) -> None:
            if self.gravity_enabled:
                return
            super()._update_test(step, context)
            if self._last_grasp_test_results is not None:
                self._rigid_body.set_enabled_gravities(True)
                # Changing the gravity flag alone may leave a settled rigid body asleep.
                omni.physx.get_physx_simulation_interface().wake_up(
                    omni.usd.get_context().get_stage_id(),
                    PhysicsSchemaTools.sdfPathToInt(self._rigid_body.prims[0].GetPath()),
                )
                self.gravity_enabled = True
                self._status_text_block.set_text(
                    "Closure finished. Gravity ON (9.81 m/s^2).\n"
                    "Observe whether the object slips or falls. RESET restores gravity OFF."
                )
                self._status_text_block.set_num_lines(3)

        def _on_run_test_b_text(self) -> None:
            self._rigid_body.set_enabled_gravities(False)
            self.gravity_enabled = False
            self._articulation.set_dof_velocity_targets(np.zeros(self._articulation.num_dofs))
            super()._on_run_test_b_text()
            self._import_frame.enabled = True

    editor = AssetGraspEditor()
    editor.window = ScrollingWindow(title="Asset Grasp Editor", width=540, height=900)
    with editor.window.frame:
        with ui.VStack(spacing=5, height=0):
            ui.Label(f"{robot.name} | {object_frame_path}", height=24)
            editor.build_ui()
    update_until(app, lambda: hasattr(editor, "_gripper_selection_dropdown"), "editor UI")
    editor._gripper_selection_dropdown.repopulate()
    editor._gripper_selection_dropdown.set_selection("/World/Robot")
    if editor._gripper_selection_dropdown.get_selection() != "/World/Robot":
        raise RuntimeError("Grasp Editor could not discover /World/Robot as an articulation")
    editor._rb_conversion_stringfield.set_value(object_frame_path)
    editor._export_path.set_value(str(import_path.with_name("edited-grasps.yaml")))
    editor._selection_ready_btn.trigger_click_if_a_state()
    if editor._selection_frame_helper_text.visible:
        raise RuntimeError(f"Grasp Editor rejected object selection: {editor._selection_frame_helper_text.get_text()}")
    update_until(app, lambda: hasattr(editor, "_gripper_subframe"), "Grasp Editor articulation initialization")
    articulation = editor._articulation
    initial_joint_state = np.array([robot.initial_joint_positions[name] for name in articulation.dof_names])
    articulation.set_dof_positions(initial_joint_state)
    articulation.set_dof_position_targets(initial_joint_state)
    articulation.set_dof_velocities(np.zeros_like(initial_joint_state))
    app.update()
    # The articulation wrapper may resolve to base_link; the TCP is its sibling in these USDs.
    editor._gripper_subframe.set_items([tcp_path])
    editor._gripper_subframe.set_selection(tcp_path)
    editor._rb_subframe.set_selection(object_frame_path)
    editor._finalize_frame_btn.trigger_click()
    editor._selection_frame.collapsed = True
    update_until(app, lambda: hasattr(editor, "_joint_settings_frame"), "joint settings")
    editor._joint_settings_frame.collapsed = True
    editor._external_forces_frame.collapsed = True
    editor._import_frame.collapsed = False
    update_until(app, lambda: hasattr(editor, "_import_btn"), "import controls")
    editor._import_path.set_value(str(import_path))
    editor._import_btn.trigger_click()
    update_until(app, lambda: editor._test_state_btn is not None, "grasp import")
    for _ in range(5):
        app.update()
    tcp_position_world_m = get_world_pose(tcp_path, device="cpu")[0].numpy()
    set_camera_view(eye=tcp_position_world_m + np.array([0.45, -0.45, 0.3]), target=tcp_position_world_m)
    viewport = ui.Workspace.get_window("Viewport")
    if viewport:
        editor.window.dock_in(viewport, ui.DockPosition.LEFT, 0.36)
    return editor


def main() -> None:
    args = parse_args()
    robot = load_config(args.robot_config, RobotConfig, asset_root=PROJECT_ROOT)
    source = args.object_usd.with_name(f"grasps-{robot.name}.yaml")
    grasps = load_config(source, AssetGraspsConfig)
    if grasps.tcp != robot.kinematics.tcp:
        print(f"Converting annotated TCP {grasps.tcp.model_dump()} "
              f"to robot TCP {robot.kinematics.tcp.model_dump()}", flush=True)
    output_root = PROJECT_ROOT / "outputs" / "grasp_editor"
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = Path(tempfile.mkdtemp(prefix=f"{grasps.object}-", dir=output_root))
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False, "hide_ui": False, "width": 1600, "height": 1000})
    exit_code = 0
    try:
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("isaacsim.robot_setup.grasp_editor")
        tcp_path, object_frame_path = create_scene(args.object_usd, robot)
        import_path = output_dir / "imported-grasps.yaml"
        write_import_file(import_path, robot, grasps, tcp_path, object_frame_path)
        editor = open_editor(app, robot, tcp_path, object_frame_path, import_path)
        print(f"Loaded {len(grasps.candidates)} grasps from {source}\n"
              f"Grasp object frame: {object_frame_path}\n"
              f"Grasp Editor import: {import_path}\n"
              f"Editor export: {output_dir / 'edited-grasps.yaml'}", flush=True)
        while app.is_running():
            app.update()
        editor.cleanup()
    except Exception:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
