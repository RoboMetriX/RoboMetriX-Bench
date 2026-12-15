"""Isolated model worker adapted from XPolicyLab; see NOTICE and LICENSE."""

import json
import os
import re
import sys
from typing import Any

from openai import OpenAI

from . import API_KEY_ENV
from .chat_completions import chat_request, chat_response


def _classify_error(error: Exception) -> dict[str, Any]:
    status = getattr(error, "status_code", None)
    body = getattr(error, "body", None)
    detail = body.get("error", body) if isinstance(body, dict) else {}
    detail = detail if isinstance(detail, dict) else {}
    code = str(detail.get("code", "")).lower()
    if any(token in code for token in ("content_filter", "content_policy", "refusal")):
        return {"kind": "capability", "message": "model refusal"}
    if any(token in str(error).lower() for token in ("content filter", "content_policy", "refusal")):
        return {"kind": "capability", "message": "model refusal"}
    if status is not None:
        fields = [
            f"{name}={detail[name]}"
            for name in ("type", "code", "param")
            if name in detail and re.fullmatch(r"[A-Za-z0-9_.\[\]/:-]{1,120}", str(detail[name]))
        ]
        suffix = f" ({', '.join(fields)})" if fields else ""
        configuration_error = status == 401 or code == "model_not_found" or (
            status == 403 and code in {
                "permission_denied", "insufficient_permissions", "insufficient_user_quota",
            }
        )
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {})
        retry_after = headers.get("retry-after")
        try:
            delay = float(retry_after) if retry_after is not None else None
        except (TypeError, ValueError):
            delay = None
        return {
            "kind": "configuration" if configuration_error else "infrastructure",
            "message": f"HTTP {status}{suffix}",
            "retryable": not configuration_error and (status in {408, 429} or status >= 500),
            "retry_after_s": delay,
        }
    name = type(error).__name__
    return {
        "kind": "infrastructure", "message": name,
        "retryable": "timeout" in name.lower() or "connection" in name.lower(), "retry_after_s": None,
    }


def main() -> None:
    try:
        payload = json.load(sys.stdin)
        with OpenAI(
            api_key=os.environ[API_KEY_ENV], base_url=payload["base_url"],
            max_retries=0, timeout=None,
        ) as client:
            request = payload["request"]
            if payload["api_protocol"] == "chat_completions":
                raw = client.chat.completions.with_raw_response.create(**chat_request(request))
                response = chat_response(json.loads(raw.parse().model_dump_json()))
            else:
                raw = client.responses.with_raw_response.create(**request)
                response = json.loads(raw.parse().model_dump_json())
            cache_writes = {
                f"ttl_{ttl}_tokens": int(raw.headers[header])
                for ttl in ("5m", "1h")
                if (header := f"Msh-Usage-Cache-Write-Tokens-{ttl}") in raw.headers
            }
            if cache_writes:
                response["usage"]["input_tokens_details"]["cache_write_tokens_details"] = cache_writes
        envelope = {"response": response}
    except Exception as error:
        envelope = {"failure": _classify_error(error)}
    json.dump(envelope, sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main()
