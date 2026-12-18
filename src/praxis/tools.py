"""Explicit tool registration, argument checking, and JSON-safe execution.

The supported JSON Schema subset is ``type``, ``description``, ``enum``, object
``properties``/``required``/``additionalProperties`` and array ``items``. Types
are single JSON type names. Unsupported keywords are rejected at registration.
Objects default to ``additionalProperties: false`` to catch argument mistakes.
Only callables registered by the application can be invoked.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import re
from typing import Any


class ToolError(ValueError):
    """A requested tool is missing, invalid, failed, or returned invalid JSON."""


_JSON_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}


def _json_safe(value: Any, path: str) -> None:
    """Check actual JSON values, including finite numbers and string keys."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ToolError(f"{path} must contain finite numbers")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ToolError(f"{path} must use string object keys")
            _json_safe(item, f"{path}.{key}")
        return
    raise ToolError(f"{path} contains a non-JSON value: {type(value).__name__}")


def _check_json(value: Any, path: str) -> None:
    try:
        # Detect circular containers before descending into their values.
        json.dumps(value, allow_nan=False)
        _json_safe(value, path)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ToolError(f"{path} must be JSON-compatible: {exc}") from exc


def _normalize_schema(schema: dict[str, Any], path: str = "parameters") -> dict[str, Any]:
    if not isinstance(schema, dict):
        raise ValueError(f"{path} must be a schema object")
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in _JSON_TYPES:
        raise ValueError(f"{path}.type must be a single supported JSON type")
    allowed = {"type", "description", "enum"}
    if kind == "object":
        allowed |= {"properties", "required", "additionalProperties"}
    elif kind == "array":
        allowed.add("items")
    unsupported = set(schema) - allowed
    if unsupported:
        raise ValueError(f"Unsupported schema keywords at {path}: {', '.join(sorted(unsupported))}")
    if "description" in schema and not isinstance(schema["description"], str):
        raise ValueError(f"{path}.description must be a string")
    normalized = deepcopy(schema)
    if "enum" in normalized:
        if not isinstance(normalized["enum"], list) or not normalized["enum"]:
            raise ValueError(f"{path}.enum must be a nonempty JSON array")
        _check_json(normalized["enum"], f"{path}.enum")
    if kind == "object":
        properties = normalized.get("properties", {})
        if not isinstance(properties, dict) or any(not isinstance(key, str) for key in properties):
            raise ValueError(f"{path}.properties must map string names to schemas")
        normalized["properties"] = {
            name: _normalize_schema(value, f"{path}.{name}")
            for name, value in properties.items()
        }
        required = normalized.get("required", [])
        if not isinstance(required, list) or any(not isinstance(key, str) for key in required):
            raise ValueError(f"{path}.required must be an array of property names")
        if len(set(required)) != len(required) or not set(required) <= properties.keys():
            raise ValueError(f"{path}.required must contain unique declared property names")
        normalized["required"] = list(required)
        extra = normalized.get("additionalProperties", False)
        if not isinstance(extra, bool):
            raise ValueError(f"{path}.additionalProperties must be a boolean")
        normalized["additionalProperties"] = extra
    elif kind == "array" and "items" in normalized:
        normalized["items"] = _normalize_schema(normalized["items"], f"{path}.items")
    return normalized


def _same_json(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_json(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    return left == right


def _validate(value: Any, schema: dict[str, Any], path: str) -> None:
    kind = schema["type"]
    matches = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "null": value is None,
    }[kind]
    if not matches:
        raise ToolError(f"{path} must be {kind}")
    if "enum" in schema and not any(_same_json(value, option) for option in schema["enum"]):
        raise ToolError(f"{path} is not one of the allowed values")
    if kind == "object":
        missing = set(schema["required"]) - value.keys()
        if missing:
            raise ToolError(f"{path} missing required arguments: {', '.join(sorted(missing))}")
        properties = schema["properties"]
        unknown = value.keys() - properties.keys()
        if unknown and not schema["additionalProperties"]:
            raise ToolError(f"{path} has unknown arguments: {', '.join(sorted(unknown))}")
        for name, child in properties.items():
            if name in value:
                _validate(value[name], child, f"{path}.{name}")
    elif kind == "array" and "items" in schema:
        for index, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{index}]")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", self.name):
            raise ValueError("Tool name must be 1–64 letters, digits, underscores or hyphens, starting with a letter or underscore")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("Tool description must be a nonempty string")
        if not callable(self.handler):
            raise ValueError("Tool handler must be callable")
        parameters = _normalize_schema(self.parameters)
        if parameters["type"] != "object":
            raise ValueError("Tool parameters must have type object")
        object.__setattr__(self, "parameters", parameters)


class ToolRegistry:
    """A named collection of application-supplied, explicitly allowed tools."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def register(self, tool: Tool) -> None:
        if not isinstance(tool, Tool):
            raise TypeError("ToolRegistry.register expects a Tool")
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        """Return Chat Completions function schemas as independent copies."""
        return [
            {"type": "function", "function": {
                "name": tool.name, "description": tool.description,
                "parameters": deepcopy(tool.parameters),
            }}
            for tool in self._tools.values()
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"Unknown tool: {name}")
        if not isinstance(arguments, dict):
            raise ToolError("Tool arguments must be an object")
        _check_json(arguments, "arguments")
        _validate(arguments, tool.parameters, "arguments")
        try:
            result = tool.handler(**arguments)
        except Exception as exc:
            raise ToolError(f"Tool {name} failed: {exc}") from exc
        _check_json(result, f"Tool {name} result")
        return result
