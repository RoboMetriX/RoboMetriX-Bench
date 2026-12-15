"""Compose mounted robot trees without changing their source assets."""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from scipy.spatial.transform import Rotation

from robometricx.config.models.robot import RobotConfig

from .curobo_planner import TCP_FRAME, _load_collision_robot_config

ARMS = ("left", "right")
BASE_FRAME = "robometricx_environment"


def validate_dual_arm_robot(robot: RobotConfig) -> None:
    arm_joints = tuple(robot.kinematics.arm_joint_names)
    fingers = tuple(robot.gripper.joint_names)
    commands = tuple(robot.gripper.command_joint_names)
    def reject(message: str) -> None:
        raise ValueError(f"joint planning: {message}; explicitly select planning_mode: independent")

    if not robot.fixed_base:
        reject("floating bases are not supported by the mounted model")
    root = ET.parse(robot.urdf_path).getroot()
    links = {link.get("name") for link in root.findall("link")}
    required_links = {robot.kinematics.base_body, robot.kinematics.ee_body,
                      robot.kinematics.tcp.parent_frame, *robot.gripper.finger_body_names}
    if not required_links <= links:
        reject(f"configured robot links missing from URDF: {sorted(required_links - links)}")
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    for name in (*arm_joints, *fingers):
        joint = joints.get(name)
        if joint is None or joint.get("type") not in {"revolute", "prismatic"}:
            reject(f"{name} must be a bounded revolute or prismatic joint")
        limit = joint.find("limit")
        if limit is None:
            reject(f"{name} has no joint limits")
        lower, upper = float(limit.get("lower", "nan")), float(limit.get("upper", "nan"))
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            reject(f"{name} requires finite ordered joint limits")
        axis = joint.find("axis")
        values = tuple(float(v) for v in (axis.get("xyz") if axis is not None else "1 0 0").split())
        if len(values) != 3 or sum(abs(v) == 1 for v in values) != 1 or sum(v != 0 for v in values) != 1:
            reject(f"{name} has an axis unsupported by the cuRobo URDF parser")
        mimic = joint.find("mimic")
        if name in arm_joints or name in commands:
            if mimic is not None:
                reject(f"independent joint {name} must not mimic another joint")
        else:
            if mimic is None or mimic.get("joint") not in commands:
                reject(f"passive finger {name} must directly mimic a configured command joint")
            if not all(math.isfinite(float(mimic.get(k, default))) for k, default in (("multiplier", "1"), ("offset", "0"))):
                reject(f"{name} has non-finite mimic parameters")
        if name not in robot.initial_joint_positions:
            reject(f"{name} has no configured initial position")
    source = _load_collision_robot_config(robot)["kinematics"]
    if tuple(source["cspace"]["joint_names"]) != arm_joints:
        reject("cuRobo cspace joint order differs from configured arm_joint_names")
    reachable = {robot.kinematics.base_body}
    pending = list(joints.values())
    moving = set()
    while pending:
        children = [j for j in pending if j.find("parent").get("link") in reachable]
        if not children:
            break
        for joint in children:
            reachable.add(joint.find("child").get("link"))
            if joint.get("type") != "fixed":
                moving.add(joint.get("name"))
            pending.remove(joint)
    if moving != set(arm_joints) | set(fingers) or not required_links <= reachable:
        reject("mounted URDF tree must contain exactly the configured arm and gripper joints")


def build_dual_arm_model(robot: RobotConfig, table_top_z_m: float, directory: Path) -> dict[str, Any]:
    validate_dual_arm_robot(robot)
    source = _load_collision_robot_config(robot)
    single = source["kinematics"]
    root = ET.parse(robot.urdf_path).getroot()
    links = {robot.kinematics.base_body}
    joints = []
    pending = list(root.findall("joint"))
    while pending:
        reachable = [joint for joint in pending if joint.find("parent").get("link") in links]
        if not reachable:
            break
        for joint in reachable:
            links.add(joint.find("child").get("link"))
            joints.append(joint)
            pending.remove(joint)
    combined = ET.Element("robot", name="robometricx_dual_arm")
    moving_joints = {joint.get("name") for joint in joints if joint.get("type") != "fixed"}
    if moving_joints != set(robot.kinematics.arm_joint_names) | set(robot.gripper.joint_names):
        raise ValueError("joint planning requires all moving joints in the mounted URDF tree to be declared as arm or gripper joints")
    ET.SubElement(combined, "link", name=BASE_FRAME)
    for arm in ARMS:
        prefix = f"{arm}_"
        for element in root:
            if ((element.tag == "link" and element.get("name") in links)
                    or element in joints or element.tag == "material"):
                element = copy.deepcopy(element)
                for node in element.iter():
                    for key in ("name", "link", "joint"):
                        if key in node.attrib:
                            node.set(key, prefix + node.get(key))
                    if node.tag == "mesh":
                        filename = node.get("filename")
                        mesh_path = Path(filename)
                        if filename.startswith("package://"):
                            mesh_path = Path(single["asset_root_path"]) / filename.removeprefix("package://")
                        elif not mesh_path.is_absolute():
                            mesh_path = Path(robot.urdf_path).parent / mesh_path
                        if not mesh_path.is_file():
                            raise FileNotFoundError(f"joint planning mesh missing: {mesh_path}; independent also requires its robot assets to be complete")
                        node.set("filename", str(mesh_path.resolve()))
                combined.append(element)
        mount = getattr(robot.robot_mounts, arm)
        joint = ET.SubElement(combined, "joint", name=f"{arm}_mount", type="fixed")
        ET.SubElement(joint, "parent", link=BASE_FRAME)
        ET.SubElement(joint, "child", link=prefix + robot.kinematics.base_body)
        ET.SubElement(joint, "origin", xyz=" ".join(map(str, (*mount.position_xy_m, table_top_z_m))),
                      rpy=" ".join(map(str, Rotation.from_quat(mount.orientation_xyzw).as_euler("xyz"))))
    directory.mkdir(parents=True, exist_ok=True)
    urdf_path = directory / "dual_arm.urdf"
    ET.indent(combined)
    ET.ElementTree(combined).write(urdf_path, encoding="utf-8", xml_declaration=True)

    kinematics = copy.deepcopy(single)
    kinematics.update(base_link=BASE_FRAME, urdf_path=str(urdf_path),
                      tool_frames=[f"{arm}_{TCP_FRAME}" for arm in ARMS])
    for key in ("collision_link_names", "mesh_link_names", "grasp_contact_link_names"):
        kinematics[key] = [f"{arm}_{name}" for arm in ARMS for name in single[key]]
    for key in ("collision_spheres", "self_collision_buffer", "extra_collision_spheres", "lock_joints"):
        kinematics[key] = {f"{arm}_{name}": copy.deepcopy(value)
                           for arm in ARMS for name, value in single[key].items()}
    kinematics["self_collision_ignore"] = {
        f"{arm}_{name}": [f"{arm}_{other}" for other in others]
        for arm in ARMS for name, others in single["self_collision_ignore"].items()
    }
    kinematics["extra_links"] = {}
    for arm in ARMS:
        for name, link in single["extra_links"].items():
            link = copy.deepcopy(link)
            for key in ("link_name", "parent_link_name", "joint_name"):
                link[key] = f"{arm}_{link[key]}"
            kinematics["extra_links"][f"{arm}_{name}"] = link
    kinematics["cspace"] = {
        name: ([f"{arm}_{joint}" for arm in ARMS for joint in value] if name == "joint_names"
               else value * 2 if isinstance(value, list) else value)
        for name, value in single["cspace"].items()
    }
    return {**source, "kinematics": kinematics}
