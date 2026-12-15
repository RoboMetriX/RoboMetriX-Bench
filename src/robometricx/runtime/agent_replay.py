"""Project recorded agent events into the HTML replay timeline."""

from typing import Any


def trajectory_event_html(encoded_event: str) -> str:
    return (
        '<script type="application/json" class="trajectory-event">'
        + encoded_event.replace("<", "\\u003c")
        + '</script><script>ingest(document.currentScript.previousElementSibling.textContent)</script>\n'
    )


def _response_blocks(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for item in output:
        match item["type"]:
            case "reasoning":
                readable = [
                    {"kind": kind, "text": part["text"]}
                    for field, kind in (("content", "reasoning_text"), ("summary", "reasoning_summary"))
                    for part in item.get(field) or ()
                    if part.get("text")
                ]
                blocks.extend(readable or [{
                    "kind": "reasoning_unavailable", "encrypted": bool(item.get("encrypted_content")),
                }])
            case "message":
                blocks.extend(
                    {"kind": "message", "text": part["text"]}
                    for part in item["content"] if part.get("text")
                )
            case "function_call":
                blocks.append({
                    "kind": "tool_call",
                    **{key: item[key] for key in ("call_id", "name", "arguments")},
                })
    return blocks


def trajectory_view_event(event: dict[str, Any]) -> dict[str, Any] | None:
    kind = event["kind"]
    view = {key: event[key] for key in ("seq", "kind", "time_s", "control_step")}
    if "request_id" in event:
        view["request_id"] = event["request_id"]
    match kind:
        case "episode_start":
            view.update({key: event[key] for key in (
                "episode_id", "started_at", "instruction", "seed", "control_dt_s",
            )})
            view["evaluation_mode"] = event["evaluation_mode"]
            view["model"] = event["configuration"]["model"]
            view["robot_name"] = event["robot"]["name"]
        case "observation" | "step":
            view["images"] = [
                {"camera": camera, "path": path}
                for camera, path in event["images"].items()
            ]
            if "execution_complete" in event:
                view["execution_complete"] = event["execution_complete"]
        case "http_request":
            inputs = event["request"]["input"]
            view["context"] = [
                {"role": item["role"], "text": item["content"]}
                for item in inputs
                if item.get("role") in ("system", "developer")
                or item.get("role") == "user" and isinstance(item["content"], str)
            ]
            view["tools"] = [
                {key: tool[key] for key in ("name", "description")}
                for tool in event["request"]["tools"]
            ]
            observation = next(
                item for item in reversed(inputs)
                if item.get("role") == "user" and isinstance(item["content"], list)
                and any(part["type"] == "input_image" for part in item["content"])
            )
            images = []
            camera = ""
            for part in observation["content"]:
                if part["type"] == "input_text":
                    text = part["text"]
                    if text.startswith("camera '"):
                        camera = text.split("'")[1]
                elif part["type"] == "input_image":
                    images.append({"camera": camera, "path": part["image_url"]})
            view["images"] = images
            view["prompt"] = "\n".join(
                part["text"] for part in observation["content"]
                if part["type"] == "input_text"
            )
        case "http_response":
            view.update(
                output=_response_blocks(event["output"]), status=event.get("status"), reason=event.get("reason"),
            )
        case "http_failure":
            view["message"] = (
                event["failure"]["message"] if "failure" in event else event["message"]
            )
        case "http_cancelled":
            view["message"] = "请求已取消"
        case "tool_merge":
            view["call_ids"] = event["call_ids"]
        case "tool_result":
            view["message"] = event["message"]
            if "status" in event:
                view["status"] = event["status"]
            elif event["invalid"]:
                view["status"] = "invalid"
        case "planning_result":
            view.update(arm=event["arm"], status=event["status"])
        case "policy_stop":
            view["reason"] = event["reason"]
        case "policy_error":
            view["message"] = event["error"]
        case "video_ready":
            view.update(path=event["path"], duration_s=event["duration_s"])
        case "video_error":
            view["message"] = event["error"]
        case "episode_end":
            view.update({
                key: event.get(key) for key in (
                    "status", "success", "evaluation", "termination", "steps", "verification_steps",
                    "wall_time_s", "wall_time_complete", "usage", "cost",
                )
            })
        case _:
            return None
    return view
