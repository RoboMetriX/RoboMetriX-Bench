"""Rebuild an agent replay from its saved events and images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / "src/robometricx/runtime"
sys.path.append(str(RUNTIME))
sys.path.append(str(RUNTIME.parents[1]))

from agent_replay import trajectory_event_html, trajectory_view_event
from agent_usage import AgentUsage
from agent_video import render_episode_video
from robometricx.config.models.policy import ModelPricing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    directory = parser.parse_args().episode_dir.resolve()
    events_path = directory / "events.jsonl"
    with events_path.open("rb") as stream:
        events = [json.loads(line) for line in stream if line.endswith(b"\n")]
    if not events or events[0]["kind"] != "episode_start":
        raise ValueError("recording has no episode start event")
    if not any(event["kind"] in ("observation", "step") for event in events):
        raise ValueError("recording has no saved frames")

    pricing = events[0]["configuration"].get("pricing")
    usage = AgentUsage(ModelPricing.model_validate(pricing) if pricing is not None else None)
    for event in events:
        usage.record(event["kind"], event)
    last = events[-1]
    checkpoint = directory / "result.json"
    if checkpoint.is_file():
        result = json.loads(checkpoint.read_bytes())
    elif last["kind"] == "episode_end":
        result = {
            key: value for key, value in last.items()
            if key not in ("seq", "kind", "time_s", "control_step")
        }
    else:
        result = {
            "status": "interrupted", "wall_time_s": last["time_s"],
            "wall_time_complete": False,
        }
    result.update(usage.summary())
    video = render_episode_video(directory, events[0]["control_dt_s"])
    events = [event for event in events if event["kind"] not in ("video_ready", "video_error", "episode_end")]
    for kind, data in (("video_ready", video), ("episode_end", result)):
        last = {
            "seq": events[-1]["seq"] + 1, "kind": kind, "time_s": last["time_s"],
            "control_step": last["control_step"], **data,
        }
        events.append(last)

    encoded_events = [json.dumps(event, ensure_ascii=False, allow_nan=False) for event in events]
    encoded_views = [
        json.dumps(view, ensure_ascii=False, allow_nan=False)
        for event in events if (view := trajectory_view_event(event)) is not None
    ]
    (directory / "timeline.jsonl").write_text("".join(line + "\n" for line in encoded_views))
    html = (RUNTIME / "agent_trajectory.html").read_text()
    (directory / "index.html").write_text(html + "".join(map(trajectory_event_html, encoded_views)))
    temporary = events_path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(line + "\n" for line in encoded_events))
    temporary.replace(events_path)
    print(f"Recovered {video['frames']} frames: {directory / 'index.html'}")


if __name__ == "__main__":
    main()
