"""Append agent events, media and video to an episode archive."""

from __future__ import annotations

import base64
import json
import logging
import shutil
import time
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image

from robometricx.config.models.policy import ModelPricing

from .agent import AgentObservation
from .agent_replay import trajectory_event_html, trajectory_view_event
from .agent_usage import AgentUsage
from .agent_video import render_episode_video
from .episodes import EpisodeResult
from .result_files import write_json


LOGGER = logging.getLogger(__name__)


class AgentRecorder:
    def __init__(self, output_dir: Path, secret: str, pricing: ModelPricing | None) -> None:
        self._output_dir = output_dir
        self._secret = secret
        self._pricing = pricing
        self._active = False
        self.statistics: dict[str, dict[str, Any]] = {}

    def start(self, episode_id: str, metadata: dict[str, Any], started: float) -> None:
        self.close()
        self._episode_id = episode_id
        self._started = started
        self._usage = AgentUsage(self._pricing)
        self._directory = self._output_dir / episode_id
        if self._directory.exists():
            shutil.rmtree(self._directory)
        self._directory.mkdir(parents=True)
        for name in ("media", "requests", "responses"):
            (self._directory / name).mkdir()
        self._events_path = self._directory / "events.jsonl"
        self._view_path = self._directory / "timeline.jsonl"
        self._html_path = self._directory / "index.html"
        self._events_path.write_text("")
        self._view_path.write_text("")
        self._html_path.write_text(
            Path(__file__).with_name("agent_trajectory.html").read_text(),
        )
        self._control_dt_s = metadata["control_dt_s"]
        self._sequence = 0
        self._has_frames = False
        self._control_step = 0
        self._request_id = 0
        self._active = True
        self.emit(
            "episode_start", episode_id=episode_id,
            started_at=(datetime.now(UTC) - timedelta(seconds=time.monotonic() - started)).isoformat(),
            **metadata,
        )

    def emit(self, kind: str, **data: Any) -> None:
        self._usage.record(kind, data)
        if kind == "http_request":
            self._request_id = data["request_id"]
            data["path"] = self._save_json("requests", {
                "base_url": data["base_url"],
                "api_protocol": data["api_protocol"],
                "timeout_s": data.pop("timeout_s"),
                "request": data["request"],
            })
            data["request"] = self._archive_request_images(data["request"])
        elif "envelope" in data:
            data["path"] = self._save_json("responses", data.pop("envelope"))
        elif kind in ("planning_request", "planning_result", "step"):
            data["request_id"] = self._request_id
        self._sequence += 1
        event = {
            "seq": self._sequence, "kind": kind,
            "time_s": time.monotonic() - self._started,
            "control_step": self._control_step, **data,
        }
        encoded = self._encode(event)
        with self._events_path.open("a") as stream:
            stream.write(encoded + "\n")
        view = trajectory_view_event(event)
        if view is None:
            return
        encoded_view = self._encode(view)
        with self._view_path.open("a") as stream:
            stream.write(encoded_view + "\n")
        with self._html_path.open("a") as stream:
            stream.write(trajectory_event_html(encoded_view))

    def record_observation(
        self, kind: str, observation: AgentObservation, *, control_step: int, **data: Any,
    ) -> None:
        self._control_step = control_step
        state = {}
        ee_body_poses_env = {}
        for arm, robot in observation.arms.items():
            x, y, z, w = robot.grasp_pose_env.orientation_xyzw
            state[f"{arm}_arm_joint_state"] = robot.joint_state.detach().cpu().tolist()
            state[f"{arm}_ee_joint_state"] = [robot.gripper_open_fraction]
            state[f"{arm}_ee_pose"] = [*robot.grasp_pose_env.position_m, w, x, y, z]
            ee_body_poses_env[arm] = [
                *robot.ee_body_pose_env.position_m, *robot.ee_body_pose_env.orientation_xyzw,
            ]
        images = {}
        for name, pixels in observation.images.items():
            relative = f"media/step-{control_step:06d}-{name}.png"
            Image.fromarray(pixels).save(self._directory / relative, compress_level=1)
            images[name] = relative
        self._has_frames = True
        self.emit(
            kind, state=state, ee_body_poses_env=ee_body_poses_env,
            images=images, **data,
        )

    def finish_episode(self, result: EpisodeResult) -> None:
        self._finish(
            status="completed", task=result.spec.task_id, seed=result.spec.seed,
            layout=result.spec.layout.model_dump(mode="json"),
            success=result.success, steps=result.steps,
            verification_steps=result.verification_steps,
            evaluation={
                "progress": result.evaluation.progress,
                "metrics": dict(result.evaluation.metrics),
                "hard_constraints": {name: dict(indicators) for name, indicators
                                     in result.evaluation.hard_constraints.items()},
                "failure_reason": result.evaluation.failure_reason,
            },
            termination=asdict(result.termination),
        )

    def close(self) -> None:
        if self._active:
            self._finish(status="interrupted")

    def _finish(self, **result: Any) -> None:
        statistics = {
            "status": result["status"],
            "wall_time_s": time.monotonic() - self._started,
            "wall_time_complete": True,
            **self._usage.summary(),
        }
        self.statistics[self._episode_id] = statistics
        self._active = False
        result.update(statistics)
        if result["status"] == "completed":
            write_json(self._directory / "result.json", result)
        try:
            if self._has_frames:
                self.emit(
                    "video_ready", **render_episode_video(self._directory, self._control_dt_s),
                )
        except (OSError, RuntimeError, ValueError) as error:
            LOGGER.warning("Video export failed for %s: %s", self._directory, error)
            self.emit("video_error", error=str(error))
        finally:
            self.emit("episode_end", **result)

    def _save_json(self, directory: str, data: dict[str, Any]) -> str:
        relative = f"{directory}/{self._request_id:05d}.json"
        (self._directory / relative).write_text(self._encode(data) + "\n")
        return relative

    def _archive_request_images(self, request: dict[str, Any]) -> dict[str, Any]:
        messages = list(request["input"])
        for index, message in enumerate(messages):
            if message.get("role") != "user" or not isinstance(message["content"], list):
                continue
            parts = list(message["content"])
            for position, part in enumerate(parts):
                if part["type"] != "input_image":
                    continue
                relative = f"media/message-{index:04d}-part-{position:02d}.jpg"
                path = self._directory / relative
                if not path.exists():
                    _, encoded = part["image_url"].split(",", 1)
                    path.write_bytes(base64.b64decode(encoded, validate=True))
                parts[position] = {**part, "image_url": relative}
            messages[index] = {**message, "content": parts}
        return {**request, "input": messages}

    def _encode(self, value: dict[str, Any]) -> str:
        return json.dumps(value, ensure_ascii=False, allow_nan=False).replace(
            self._secret, "[redacted]",
        )
