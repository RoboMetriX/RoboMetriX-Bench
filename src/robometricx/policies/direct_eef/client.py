"""Isolated model requests and transport retries; see NOTICE and LICENSE."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, NoReturn

from robometricx.config.models.policy import DirectEefConfig
from robometricx.runtime.agent import CapabilityFailure, EventSink, InfrastructureFailure, ModelConfigurationError

from . import API_KEY_ENV


class ModelClient:
    def __init__(
        self, config: DirectEefConfig, emit: EventSink,
    ) -> None:
        self._config = config
        self._emit = emit
        self.reset()

    def reset(self) -> None:
        self.session_id = uuid.uuid4().hex
        self.request_id = 0

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        attempt = 0
        while True:
            try:
                return self._isolated_complete(messages, tools)
            except InfrastructureFailure as error:
                failure = error
            if not failure.retryable or attempt == self._config.max_retries:
                raise failure from None
            delay = failure.retry_after_s
            time.sleep(delay if delay is not None and delay > 0 else min(attempt + 1, 2))
            attempt += 1

    def _isolated_complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        config = self._config
        request = {
            "model": config.model,
            "input": messages,
            "tools": tools,
            "parallel_tool_calls": False,
            "extra_headers": {
                "extra": json.dumps({"session_id": self.session_id}),
                "azureai-stateful-session-enabled": "true",
                "azureai-model-sessionid": self.session_id,
            },
        }
        if config.reasoning_effort is not None:
            request["reasoning"] = {"effort": config.reasoning_effort}
        base_url = config.base_url.rstrip("/")
        for suffix in ("/v2/crawl", "/v1/crawl", "/crawl"):
            if base_url.endswith(suffix):
                base_url = base_url[:-len(suffix)]
                break
        self.request_id += 1
        self._emit(
            "http_request", request_id=self.request_id,
            model=config.model, base_url=base_url,
            api_protocol=config.api_protocol,
            request=request,
            timeout_s=config.timeout_s,
        )
        payload = json.dumps({
            "base_url": base_url, "api_protocol": config.api_protocol, "request": request,
        })
        worker_env = os.environ.copy()
        worker_env[API_KEY_ENV] = config.api_key.get_secret_value()
        worker_env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
        started = time.monotonic()
        process = subprocess.Popen(
            [
                sys.executable, "-m",
                "robometricx.policies.direct_eef.http_worker",
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=worker_env,
        )
        try:
            stdout, stderr = process.communicate(
                payload, timeout=config.timeout_s - (time.monotonic() - started),
            )
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
            self._worker_failure(
                started, stdout, stderr, f"Model request exceeded {config.timeout_s:g}s timeout",
            )
        except BaseException:
            process.kill()
            stdout, stderr = process.communicate()
            self._emit(
                "http_cancelled", request_id=self.request_id,
                envelope={"cancelled": True, "stdout": stdout, "stderr": stderr},
            )
            raise
        if process.returncode != 0:
            self._worker_failure(
                started, stdout, stderr, f"HTTP worker exited with status {process.returncode}",
            )
        try:
            envelope = json.loads(stdout)
        except ValueError:
            self._worker_failure(started, stdout, stderr, "HTTP worker returned unreadable JSON")
        failure = envelope.get("failure")
        if failure is not None:
            self._emit(
                "http_failure", request_id=self.request_id, envelope=envelope,
                latency_s=time.monotonic() - started, failure=failure,
            )
            if failure["kind"] == "capability":
                raise CapabilityFailure(str(failure["message"]))
            if failure["kind"] == "configuration":
                raise ModelConfigurationError(str(failure["message"]))
            raise InfrastructureFailure(
                str(failure["message"]), retryable=bool(failure["retryable"]),
                retry_after_s=failure["retry_after_s"],
            )
        response = envelope["response"]
        self._emit(
            "http_response", request_id=self.request_id, envelope=envelope,
            latency_s=time.monotonic() - started, response_id=response.get("id"),
            status=response.get("status"),
            reason=(response.get("incomplete_details") or {}).get("reason")
            or (response.get("error") or {}).get("message"),
            output=response.get("output", []), usage=response.get("usage", {}),
            model=response.get("model"), service_tier=response.get("service_tier"),
        )
        return response

    def _worker_failure(
        self, started: float, stdout: str, stderr: str, message: str,
    ) -> NoReturn:
        self._emit(
            "http_failure", request_id=self.request_id,
            envelope={"failure": message, "stdout": stdout, "stderr": stderr},
            latency_s=time.monotonic() - started, message=message,
        )
        raise InfrastructureFailure(message, retryable=True)
