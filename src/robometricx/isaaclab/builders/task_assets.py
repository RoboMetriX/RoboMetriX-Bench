"""Spawn rigid tasks or authored passive articulation tasks."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg

from robometricx.isaaclab.mdp.events import configure_joint_friction
from robometricx.tasks.common.articulated_object import ArticulatedObjects
from robometricx.tasks.common.layout import AssetPlacement, TaskLayout
from robometricx.tasks.common.task import Task


def build_task_assets(task: Task, layout: TaskLayout) -> dict[str, RigidObjectCfg | ArticulationCfg]:
    """Rigid assets use mass overrides; articulations preserve their authored links."""
    task.validate_asset_layout(layout)
    if not isinstance(task.objects, ArticulatedObjects):
        return {
            name: _build_rigid_object_asset(task, name, layout.assets[name])
            for name in task.assets
        }
    return {
        name: ArticulationCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Task/Objects/{name}',
            spawn=sim_utils.UsdFileCfg(usd_path=asset.usd_path),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=layout.assets[name].position_m,
                rot=layout.assets[name].orientation_xyzw,
                joint_pos=layout.joint_state[name],
                joint_vel={joint: 0.0 for joint in layout.joint_state[name]},
            ),
            actuators={},
        )
        for name, asset in task.objects.assets.items()
    }


def _build_rigid_object_asset(
    task: Task,
    name: str,
    placement: AssetPlacement,
) -> RigidObjectCfg:
    asset = task.assets[name]
    metadata = task.metadata[name]
    physics = task.objects.config.physics
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Task/Objects/{name}",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=placement.position_m,
            rot=placement.orientation_xyzw,
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=asset.usd_path,
            scale=asset.scale,
            mass_props=sim_utils.MassPropertiesCfg(mass=metadata.mass),
            rigid_props=sim_utils.PhysxRigidBodyPropertiesCfg(
                kinematic_enabled=asset.kinematic,
                linear_damping=physics.linear_damping,
                angular_damping=physics.angular_damping,
                sleep_threshold=physics.sleep_threshold,
                stabilization_threshold=physics.stabilization_threshold,
            ),
            physics_material=RigidBodyMaterialBaseCfg(
                static_friction=metadata.friction,
                dynamic_friction=metadata.friction,
                restitution=physics.restitution,
            ),
        ),
    )


def build_task_physics_events(task: Task) -> dict[str, EventTermCfg]:
    if not isinstance(task.objects, ArticulatedObjects):
        return {}
    return {'joint_friction': EventTermCfg(
        func=configure_joint_friction, mode='startup',
        params={'joint_friction': {
            name: asset.joint_friction for name, asset in task.objects.assets.items()
        }},
    )}
