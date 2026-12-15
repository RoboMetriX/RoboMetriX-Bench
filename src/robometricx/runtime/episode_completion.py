"""Recognize scored agent episodes, including archived generic terminations."""

import json
from enum import StrEnum
from pathlib import Path


class Completion(StrEnum):
    DONE = "done"
    ANSWER = "answer"
    GIVE_UP = "give_up"
    MAX_STEPS = "max_steps"
    MAX_LLM_CALLS = "max_llm_calls"
    INVALID = "invalid"


def episode_completion(result: dict, directory: Path, max_steps: int) -> Completion:
    if result["status"] != "completed":
        return Completion.INVALID
    termination = result["termination"]
    reason = termination["reason"]
    explicit = {
        "done": Completion.DONE, "answer": Completion.ANSWER,
        "give_up": Completion.GIVE_UP, "llm_call_limit": Completion.MAX_LLM_CALLS,
    }
    if reason in explicit:
        return explicit[reason]
    if reason == "horizon_reached":
        steps = result["steps"] - result["verification_steps"]
        return Completion.MAX_STEPS if steps == max_steps else Completion.INVALID
    if reason != "controller_finished":
        return Completion.INVALID
    message = termination["message"]
    if message == "LLM call budget exhausted":
        return Completion.MAX_LLM_CALLS
    events = terminal_events(directory / "events.jsonl")
    stops = [event for event in events if event["kind"] in ("policy_stop", "policy_error")]
    acknowledged = {
        "Acknowledged done.": Completion.DONE,
        "Final answers submitted.": Completion.ANSWER,
        "Acknowledged give_up.": Completion.GIVE_UP,
    }
    calls = [event for event in events if event["kind"] == "tool_result"
             and event["message"] in acknowledged]
    if not calls:
        return Completion.INVALID
    call = calls[-1]
    completion = acknowledged[call["message"]]
    if completion == Completion.GIVE_UP:
        request_id = max((event.get("request_id", 0) for event in events), default=0)
        if (stops and stops[-1]["kind"] == "policy_stop"
                and stops[-1]["reason"] == message and call["request_id"] == request_id):
            return completion
    elif call["status"] == "accepted" and not stops and message is None:
        return completion
    return Completion.INVALID


def terminal_events(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    size = path.stat().st_size
    window = min(size, 65536)
    kinds = {"tool_result", "policy_stop", "policy_error", "http_response", "http_failure"}
    while window:
        with path.open("rb") as stream:
            stream.seek(size - window)
            raw = stream.read(window)
        lines = raw.splitlines()
        if window < size:
            lines = lines[1:]
        if not raw.endswith(b"\n"):
            lines = lines[:-1]
        events = [event for line in lines if (event := json.loads(line))["kind"] in kinds]
        terminal = any(
            event["kind"] in ("policy_stop", "policy_error")
            or (event["kind"] == "tool_result" and event["message"] in {
                "Acknowledged done.", "Acknowledged give_up.", "Final answers submitted.",
            }) for event in events
        )
        if terminal or window == size:
            return events
        window = min(size, window * 2)
    return []
