"""Provider-independent messages and model contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Tool call id must be a nonempty string")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Tool call name must be a nonempty string")
        if not isinstance(self.arguments, dict):
            raise ValueError("Tool call arguments must be an object")

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ToolCall:
        if not isinstance(value, Mapping) or set(value) != {"id", "name", "arguments"}:
            raise ValueError("Invalid tool call fields")
        return cls(id=value["id"], name=value["name"], arguments=value["arguments"])


@dataclass
class Message:
    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Unsupported message role")
        if not isinstance(self.content, str):
            raise ValueError("Message content must be a string")
        if not isinstance(self.tool_calls, list) or any(
            not isinstance(call, ToolCall) for call in self.tool_calls
        ):
            raise ValueError("Message tool_calls must be a list of ToolCall objects")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("Only assistant messages can request tools")
        if self.role == "tool" and (
            not isinstance(self.tool_call_id, str) or not self.tool_call_id
        ):
            raise ValueError("Tool messages require tool_call_id")
        if self.role != "tool" and self.tool_call_id is not None:
            raise ValueError("Only tool messages can have tool_call_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "tool_call_id": self.tool_call_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Message:
        fields = {"role", "content", "tool_calls", "tool_call_id"}
        if not isinstance(value, Mapping) or "role" not in value or set(value) - fields:
            raise ValueError("Invalid message fields")
        calls = value.get("tool_calls", [])
        if not isinstance(calls, list):
            raise ValueError("Message tool_calls must be an array")
        return cls(
            role=value["role"], content=value.get("content", ""),
            tool_calls=[ToolCall.from_dict(call) for call in calls],
            tool_call_id=value.get("tool_call_id"),
        )


@dataclass
class ModelReply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        Message(role="assistant", content=self.content, tool_calls=self.tool_calls)
        if not isinstance(self.usage, dict):
            raise ValueError("Model usage must be an object")


class Model(Protocol):
    """An application can supply any synchronous implementation of this method."""

    def complete(self, messages: Sequence[Message], tools: list[dict]) -> ModelReply:
        ...
