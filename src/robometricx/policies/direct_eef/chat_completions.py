"""Translate Chat Completions at the model transport boundary."""

from typing import Any


def chat_request(request: dict[str, Any]) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    assistant: dict[str, Any] = {}

    for item in request["input"]:
        match item.get("type"):
            case "reasoning":
                assistant["reasoning_content"] = "".join(part["text"] for part in item["content"])
            case "function_call":
                assistant.setdefault("tool_calls", []).append({
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                })
            case _:
                if item.get("role") == "assistant":
                    assistant["content"] = item["content"]
                    continue
                if assistant:
                    messages.append({"role": "assistant", **assistant})
                    assistant = {}
                if item.get("type") == "function_call_output":
                    messages.append({
                        "role": "tool", "tool_call_id": item["call_id"], "content": item["output"],
                    })
                else:
                    content = item["content"]
                    if isinstance(content, list):
                        content = [_chat_part(part) for part in content]
                    messages.append({"role": item["role"], "content": content})
    if assistant:
        messages.append({"role": "assistant", **assistant})

    result = {
        "model": request["model"],
        "messages": messages,
        "tools": [
            {"type": tool["type"], "function": {key: value for key, value in tool.items() if key != "type"}}
            for tool in request["tools"]
        ],
        "parallel_tool_calls": request["parallel_tool_calls"],
        "extra_headers": request["extra_headers"],
    }
    if "reasoning" in request:
        result["reasoning_effort"] = request["reasoning"]["effort"]
    return result


def _chat_part(part: dict[str, Any]) -> dict[str, Any]:
    match part["type"]:
        case "input_text":
            return {"type": "text", "text": part["text"]}
        case "input_image":
            return {"type": "image_url", "image_url": {"url": part["image_url"]}}
        case kind:
            raise ValueError(f"Unsupported chat input part: {kind}")


def chat_response(completion: dict[str, Any]) -> dict[str, Any]:
    choice = completion["choices"][0]
    message = choice["message"]
    finish_reason = choice["finish_reason"]
    output = []
    if reasoning := message.get("reasoning_content"):
        output.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": reasoning}]})
    if content := message.get("content"):
        output.append({"type": "message", "content": [{"type": "output_text", "text": content}]})
    for call in message.get("tool_calls") or ():
        output.append({"type": "function_call", "call_id": call["id"], **call["function"]})

    usage = completion.get("usage")
    return {
        "id": completion["id"],
        "model": completion["model"],
        "service_tier": completion.get("service_tier"),
        "status": "completed" if finish_reason in ("stop", "tool_calls") else "incomplete",
        "incomplete_details": {
            "reason": "max_output_tokens" if finish_reason == "length" else finish_reason,
        } if finish_reason not in ("stop", "tool_calls") else None,
        "output": output,
        "usage": {
            "input_tokens": usage["prompt_tokens"],
            "input_tokens_details": usage.get("prompt_tokens_details"),
            "output_tokens": usage["completion_tokens"],
            "output_tokens_details": usage.get("completion_tokens_details"),
        } if usage is not None else None,
    }
