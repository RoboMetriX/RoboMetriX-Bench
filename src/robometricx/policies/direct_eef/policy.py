"""Cartesian policy agent adapted from XPolicyLab; see NOTICE and LICENSE."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from robometricx.config.models.policy import DirectEefConfig
from robometricx.skills.models import Arm, Pose
from robometricx.tasks.common.answers import AnswerField
from robometricx.runtime.agent import (
    AgentObservation, CapabilityFailure, EefActionSpec, EefAnswerCommand, EefCommand, EefDoneCommand,
    EefStopCommand,
    EventSink, ToolFeedback,
)
from robometricx.runtime.episodes import TerminationReason

from . import pose
from .client import ModelClient
from .images import compact_image_history, encode_jpeg_data_uri


class EefAgentPolicy:
    def __init__(
        self,
        *,
        action_spec: EefActionSpec,
        config: DirectEefConfig,
        client: ModelClient,
        emit: EventSink,
        answer_schema: Mapping[str, AnswerField],
        collision_notes: str,
    ) -> None:
        self.action_spec = action_spec
        self._client = client
        self._emit = emit
        self._config = config
        self._answer_schema = {
            spec.submission_name(field): (field, spec) for field, spec in answer_schema.items()
        }
        self._collision_notes = collision_notes
        self._tools = self._build_tools()
        self.reset()

    def reset(self) -> None:
        self._last_targets: Mapping[Arm, Pose] = {}
        self._client.reset()
        self._messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_message()},
        ]
        self._goal_text = ""
        self._calls = 0
        self._repairs = 0

    @property
    def calls(self) -> int:
        return self._calls

    def observe(self, observation: AgentObservation) -> None:
        self._observation = observation
        self._repairs = 0
        if not self._goal_text:
            self._goal_text = f"Goal: {observation.instruction}"
            self._messages.append({"role": "user", "content": self._goal_text})
        parts: list[dict[str, Any]] = [
            {
                "type": "input_text",
                "text": self._state_block(observation)
                + f"\nControl-step budget remaining: {observation.remaining_steps}"
                + f"\nModel-call budget remaining: {self._config.max_llm_calls - self._calls}",
            }
        ]
        self._last_targets = {}
        for name, rgb in observation.images.items():
            parts.extend((
                {"type": "input_text", "text": f"camera '{name}' (step {observation.step}):"},
                {"type": "input_image", "image_url": encode_jpeg_data_uri(rgb)},
            ))
        self._messages.append({"role": "user", "content": parts})

    def act(self) -> EefCommand | EefDoneCommand | EefAnswerCommand | EefStopCommand:
        while self._calls < self._config.max_llm_calls:
            if self._config.image_history == "recent":
                compact_image_history(self._messages)
            response = self._client.complete(self._messages, self._tools)
            self._calls += 1
            output = response.get("output", [])
            content = "".join(
                part["text"] for item in output if item["type"] == "message"
                for part in item.get("content", []) if part.get("text")
            )
            requested_calls = [
                {
                    "type": "function_call", "call_id": item["call_id"],
                    "name": item["name"], "arguments": item["arguments"] or "{}",
                }
                for item in output if item["type"] == "function_call"
            ]
            tool_calls = self._normalize_tool_calls(requested_calls)
            if len(tool_calls) != 1:
                repair = "Respond with exactly one tool call from the provided tools."
                if content:
                    self._messages.append({"role": "assistant", "content": content})
                self._messages.append({"role": "user", "content": repair})
                self._record_feedback(ToolFeedback(repair, "invalid"))
                continue
            if len(requested_calls) > 1:
                self._emit(
                    "tool_merge", request_id=self._client.request_id,
                    call_ids=[call["call_id"] for call in requested_calls],
                )
            self._messages.extend(
                {key: value for key, value in item.items() if key != "status"}
                for item in output if item["type"] == "reasoning"
            )
            if content:
                self._messages.append({"role": "assistant", "content": content})
            call = tool_calls[0]
            self._messages.append(call)
            self._call_id = call["call_id"]
            name = call["name"]
            try:
                arguments = json.loads(call["arguments"])
                if not isinstance(arguments, dict):
                    raise ValueError("tool arguments must be an object")
            except (ValueError, TypeError) as error:
                self.feedback(ToolFeedback(f"Invalid JSON arguments: {error}", "invalid"))
                continue
            if name == "give_up" and not self._answer_schema:
                self.feedback(ToolFeedback("Acknowledged give_up.", "rejected"))
                return EefStopCommand(TerminationReason.GIVE_UP, str(arguments.get("reason", "")))
            if name == "done" and not self._answer_schema:
                if arguments:
                    self.feedback(ToolFeedback("done takes no arguments.", "invalid"))
                    continue
                self._command: EefCommand | EefDoneCommand | EefAnswerCommand = EefDoneCommand()
                return self._command
            if name == "answer" and self._answer_schema:
                answers = arguments.get("answers")
                if (
                    set(arguments) != {"answers"} or not isinstance(answers, dict)
                    or set(answers) != set(self._answer_schema)
                    or any(type(value) not in (int, float) or not math.isfinite(value)
                           for value in answers.values())
                ):
                    self.feedback(ToolFeedback(
                        "answer requires one finite numeric value for each of "
                        + ", ".join(self._answer_schema), "invalid",
                    ))
                    continue
                self._command = EefAnswerCommand({
                    field: spec.to_internal(float(answers[name]))
                    for name, (field, spec) in self._answer_schema.items()
                })
                return self._command
            if name != "move_eef":
                self.feedback(ToolFeedback(f"Unknown tool {name!r}", "invalid"))
                continue
            try:
                self._command = self._parse_command(arguments)
            except ValueError as error:
                self.feedback(ToolFeedback(str(error), "invalid"))
                continue
            return self._command
        return EefStopCommand(TerminationReason.LLM_CALL_LIMIT, "LLM call budget exhausted")

    def feedback(self, feedback: ToolFeedback) -> None:
        self._messages.append({
            "type": "function_call_output", "call_id": self._call_id,
            "output": feedback.message,
        })
        if feedback.status == "accepted" and isinstance(self._command, EefCommand):
            self._last_targets = self._command.grasp_targets_env
        self._record_feedback(feedback)

    def _record_feedback(self, feedback: ToolFeedback) -> None:
        self._emit(
            "tool_result", request_id=self._client.request_id,
            message=feedback.message, status=feedback.status,
        )
        if feedback.status == "invalid":
            self._repairs += 1
        if self._repairs >= 3:
            raise CapabilityFailure("Model kept failing to produce a valid tool call")

    def _build_tools(self) -> list[dict[str, Any]]:
        tools = [
            {
                "type": "function",
                "name": "move_eef",
                "description": (
                    "Move the TCPs to absolute environment-frame targets. Name only the "
                    "dimensions you intend to change; unnamed dimensions hold their observed "
                    "value. Positions are metres. Angles are degrees from a straight-down "
                    "grasp: at pitch_deg=roll_deg=yaw_deg=0 the tool approaches along -Z "
                    "and the jaw opening axis is X. pitch_deg rotates about +X "
                    "(+90 points along +Y), then roll_deg about +Y, then yaw_deg "
                    "about +Z. Both arms can move along time-aligned paths. The "
                    "gripper moves after the arm arrives. Gripper 0 is fully closed and "
                    "1 fully open. Motions longer than 10 seconds at safe joint speed "
                    "must be split. Bounds reject gross magnitude errors; CuRobo checks "
                    "reachability, robot self-collisions, the other arm, the table, and "
                    "the camera stand. "
                    f"Task collision scope: {self._collision_notes} "
                    "TCP targets do not guarantee straight-line paths. "
                    f"Per-dimension bounds: {pose.bounds_text(self.action_spec)}."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "targets": {
                            "type": "object",
                            "additionalProperties": {"type": "number"},
                            "description": "Valid dimensions: " + ", ".join(pose.LABELS),
                        },
                        "note": {
                            "type": "string",
                            "description": "Explain what you observe and why you chose this motion.",
                        },
                    },
                    "required": ["targets", "note"],
                },
            },
        ]
        if self._answer_schema:
            parameters = {
                "type": "object",
                "properties": {"answers": {
                    "type": "object",
                    "description": "Answers to the task questions: " + "; ".join(
                        f"{field}: {spec.description}" for field, (_, spec) in self._answer_schema.items()
                    ),
                    "properties": {field: {"type": "number"} for field in self._answer_schema},
                    "required": list(self._answer_schema),
                    "additionalProperties": False,
                }},
                "required": ["answers"],
                "additionalProperties": False,
            }
            tools.append({
                "type": "function",
                "name": "answer",
                "description": (
                    "Submit your final answers to the task questions for scoring and end the episode. "
                    "Report all numeric answers rounded to exactly three decimal places. "
                    "Use centimetres (cm) for lengths, degrees (°) for angles, square centimetres (cm^2) "
                    "for areas, and cubic centimetres (cm^3) for volumes."
                ),
                "parameters": parameters,
            })
        else:
            tools.extend([
                {
                    "type": "function",
                    "name": "done",
                    "description": "End the session when you believe the task is complete.",
                    "parameters": {
                        "type": "object", "properties": {}, "required": [],
                        "additionalProperties": False,
                    },
                },
                {
                    "type": "function",
                    "name": "give_up",
                    "description": "End the episode because the task cannot be completed.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reason": {"type": "string"},
                            "hindsight": {"type": "string"},
                        },
                        "required": ["reason"],
                    },
                },
            ])
        return tools

    def _system_message(self) -> str:
        spec = self.action_spec
        return (
            f"You control two {spec.robot_name} robot arms in RoboMetriX. "
            "You receive RGB images, the measured TCP state in the same dimensions as "
            "move_eef, joint angles as read-only context, and a task instruction. "
            "Estimate Cartesian targets from RGB; no depth or object-coordinate query is "
            "available. Respond with exactly one tool call per turn. Check fresh images and "
            "the arrival error after each motion. "
            "The episode also ends when the reported model-call or control-step budget "
            "is exhausted."
            "\n\nCoordinate frame:\n"
            "Every position, direction and angle in the instruction, the tools and the "
            "reported state uses one fixed right-handed environment frame. +X points from "
            "the left robot base to the right robot base, +Y points from the robot bases "
            "toward the far side of the table, and +Z points up. "
            f"The table surface is z={spec.table_top_z_env_m:.4f} m. "
            f"Base origins: {dict(spec.base_positions_env_m)}."
            "\n\nEmbodiment notes:\n"
            f"Each arm has {len(spec.joint_names)} joints. "
            "The TCP is the centre point between the two gripper fingers, not the centre of "
            "the wrist-camera image. move_eef positions and the reported state refer to "
            "the TCP; do not add an offset. "
            f"The fully open gripper aperture is {spec.max_aperture_m:.4f} m. "
            "The wrist cameras move with their arms."
        )

    def _state_block(self, observation: AgentObservation) -> str:
        lines = [
            f"Instruction: {observation.instruction}",
            "TCP state (metres; degrees from the straight-down reference):",
        ]
        for arm in pose.ARMS:
            robot = observation.arms[arm]
            measured = pose.pose_to_values(robot.grasp_pose_env)
            measured["gripper"] = robot.gripper_open_fraction
            lines.extend(f"{arm}_{axis}={value:.4f}" for axis, value in measured.items())
            lines.append(f"{arm} arm joint angles, radians, read-only context:")
            lines.extend(
                f"{arm}_{name}={value:.4f}"
                for name, value in zip(
                    self.action_spec.joint_names,
                    robot.joint_state.detach().cpu().tolist(),
                    strict=True,
                )
            )
        for arm, target in self._last_targets.items():
            measured = pose.to_wxyz(observation.arms[arm].grasp_pose_env)
            target_grasp_pose_env_wxyz = pose.to_wxyz(target)
            offset_mm = np.linalg.norm(measured[:3] - target_grasp_pose_env_wxyz[:3]) * 1000
            angle = pose.orientation_error_deg(measured[3:], target_grasp_pose_env_wxyz[3:])
            lines.append(
                f"Arrival check: {arm} TCP {offset_mm:.1f} mm and {angle:.1f} deg away."
            )
        return "\n".join(lines)

    def _parse_command(self, arguments: Mapping[str, Any]) -> EefCommand:
        raw = arguments.get("targets")
        if not isinstance(raw, Mapping) or not raw:
            raise ValueError("move_eef.targets must be a non-empty object.")
        by_arm: dict[str, dict[str, float]] = {}
        for label, raw_value in raw.items():
            if label not in pose.LABELS:
                raise ValueError(f"Unknown dimension {label!r}.")
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                raise ValueError(f"{label} must be a finite number.")
            value = float(raw_value)
            low, high = pose.bounds(self.action_spec, label)
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{label} must be in [{low:.4g}, {high:.4g}].")
            arm, _, axis = label.partition("_")
            by_arm.setdefault(arm, {})[axis] = value

        targets: dict[Arm, Pose] = {}
        for arm, overrides in by_arm.items():
            axes = {key: value for key, value in overrides.items() if key != "gripper"}
            if not axes:
                continue
            measured = pose.pose_to_values(self._observation.arms[arm].grasp_pose_env)
            targets[arm] = pose.values_to_pose({**measured, **axes})
        return EefCommand(
            grasp_targets_env=targets,
            gripper_targets={
                arm: overrides["gripper"] for arm, overrides in by_arm.items()
                if "gripper" in overrides
            },
        )

    @staticmethod
    def _normalize_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(tool_calls) < 2:
            return tool_calls
        targets: dict[str, float] = {}
        notes: list[str] = []
        for call in tool_calls:
            if call["name"] != "move_eef":
                return tool_calls
            try:
                arguments = json.loads(call["arguments"])
                named = arguments["targets"]
                if not isinstance(named, dict) or targets.keys() & named.keys():
                    return tool_calls
                targets.update(named)
                notes.append(str(arguments.get("note", "")))
            except (KeyError, ValueError, TypeError):
                return tool_calls
        return [
            {
                "call_id": tool_calls[0]["call_id"],
                "type": "function_call",
                "name": "move_eef",
                "arguments": json.dumps({"targets": targets, "note": " | ".join(notes)}),
            }
        ]
