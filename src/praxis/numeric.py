"""The public example tool and its domain permissions."""

import statistics

from .policy import PermissionPolicy
from .tools import Tool, ToolRegistry


def numeric_policy() -> PermissionPolicy:
    return PermissionPolicy(domain_tools={"omics": {"summarize_numbers"}})


def summarize_numbers(values):
    if not values:
        raise ValueError("At least one measurement is required")
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def numeric_tools():
    return ToolRegistry([
        Tool(
            name="summarize_numbers",
            description="Compute the count, mean, minimum, and maximum of numeric measurements.",
            parameters={
                "type": "object",
                "properties": {"values": {"type": "array", "items": {"type": "number"}}},
                "required": ["values"],
                "additionalProperties": False,
            },
            handler=summarize_numbers,
        )
    ])
