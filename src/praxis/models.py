"""Synchronous model connectors for the PRAXIS runtime."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .types import Message, ModelReply, ToolCall


class ModelError(RuntimeError):
    """A model request failed or returned an unsupported response."""


class OpenAICompatibleModel:
    """Connect to an explicitly configured Chat Completions endpoint.

    Only text messages and function tools are supported. Providers must report
    finish_reason as ``stop`` for a final answer or ``tool_calls`` for a tool
    request; incomplete turns and missing termination metadata are rejected.
    Requests are never retried automatically, so callers control each turn.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout: float = 60,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty model identifier")
        if not isinstance(base_url, str):
            raise ValueError("base_url must be an HTTP or HTTPS API base URL")
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "base_url must be an HTTP or HTTPS API base URL "
                "without credentials, query, or fragment"
            )
        if api_key is not None and (
            not isinstance(api_key, str) or "\n" in api_key or "\r" in api_key
        ):
            raise ValueError("api_key must be a single-line string")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive number of seconds")
        self.model = model.strip()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> OpenAICompatibleModel:
        """Read PRAXIS_MODEL, PRAXIS_BASE_URL, and PRAXIS_API_KEY."""
        model = os.environ.get("PRAXIS_MODEL", "").strip()
        if not model:
            raise ValueError(
                "Set PRAXIS_MODEL to a model identifier supported by your provider"
            )
        return cls(
            model=model,
            base_url=os.environ.get("PRAXIS_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.environ.get("PRAXIS_API_KEY") or None,
        )

    def complete(self, messages: Sequence[Message], tools: list[dict]) -> ModelReply:
        """Return one assistant turn, including any requested function calls."""
        payload = {
            "model": self.model,
            "messages": [_message_payload(message) for message in messages],
        }
        if tools:
            payload["tools"] = tools
        try:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            raise ValueError("Messages and tools must contain JSON-serializable values") from None
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            request = Request(
                f"{self.base_url}/chat/completions", data=body, headers=headers, method="POST"
            )
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except HTTPError as exc:
            # Provider response bodies can contain request content or credentials.
            # Keep only the status code in the public exception.
            exc.close()
            raise ModelError(
                f"Model request failed with HTTP {exc.code}; "
                "check provider access and configuration"
            ) from None
        except (URLError, OSError, ValueError):
            raise ModelError(
                "Model request could not be completed; "
                "check the endpoint, connection, and timeout"
            ) from None
        try:
            result = json.loads(raw, parse_constant=_invalid_constant)
        except (ValueError, UnicodeError):
            raise ModelError("Model endpoint returned invalid JSON") from None
        return _model_reply(result)


def _message_payload(message: Message) -> dict:
    payload = {"role": message.role, "content": message.content}
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments, ensure_ascii=False, allow_nan=False),
                },
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id is not None:
        payload["tool_call_id"] = message.tool_call_id
    return payload


def _invalid_constant(value: str) -> None:
    raise ValueError("Non-finite JSON values are unsupported")


def _model_reply(result: object) -> ModelReply:
    if not isinstance(result, dict):
        raise ModelError("Model response must be a JSON object")
    choices = result.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ModelError("Model response did not include an assistant choice")
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason not in ("stop", "tool_calls"):
        raise ModelError(
            "Model response did not complete normally; "
            "finish_reason must be stop or tool_calls"
        )
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ModelError("Model response did not include an assistant message")
    content = message.get("content")
    if content is None:
        content = message.get("refusal") or ""
    if not isinstance(content, str):
        raise ModelError("Model response content must be text or null")
    raw_calls = message.get("tool_calls")
    if raw_calls is None:
        raw_calls = []
    if not isinstance(raw_calls, list):
        raise ModelError("Model response tool_calls must be a list")
    if (finish_reason == "tool_calls") != bool(raw_calls):
        raise ModelError("Model response finish_reason does not match its tool calls")
    calls = []
    for index, raw_call in enumerate(raw_calls):
        if not isinstance(raw_call, dict) or raw_call.get("type") != "function":
            raise ModelError(f"Model tool call {index} must be a function call")
        function = raw_call.get("function")
        call_id = raw_call.get("id")
        if not isinstance(function, dict) or not isinstance(call_id, str) or not call_id:
            raise ModelError(f"Model tool call {index} is missing its identifier or function")
        name = function.get("name")
        arguments = function.get("arguments")
        if not isinstance(name, str) or not name or not isinstance(arguments, str):
            raise ModelError(f"Model tool call {index} requires a name and JSON argument string")
        try:
            decoded = json.loads(arguments, parse_constant=_invalid_constant)
        except ValueError:
            raise ModelError(f"Model tool call {index} contains invalid JSON arguments") from None
        if not isinstance(decoded, dict):
            raise ModelError(f"Model tool call {index} arguments must be a JSON object")
        calls.append(ToolCall(id=call_id, name=name, arguments=decoded))
    usage = result.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise ModelError("Model response usage must be an object")
    return ModelReply(content=content, tool_calls=calls, usage=usage)
