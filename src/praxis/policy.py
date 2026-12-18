"""Runtime phase and explicit tool permissions."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import Enum

from .types import ToolCall


class Phase(str, Enum):
    RETRIEVE = "retrieve"
    ANTI_FILTER = "anti_filter"
    PLAN = "plan"
    EXECUTE = "execute"
    SEAL = "seal"


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    reason: str


class PermissionPolicy:
    """Restrict registered tools; retrieved textual rules remain model context.

    This is an invocation allowlist, not a sandbox for application tool handlers.
    """

    def __init__(
        self, allowed_tools: set[str] | None = None, *,
        domain_tools: Mapping[str, set[str]] | None = None,
    ) -> None:
        def names(values: set[str]) -> frozenset[str]:
            if not isinstance(values, set) or any(
                not isinstance(name, str) or not name.strip() for name in values
            ):
                raise ValueError("Tool permissions must be a set of nonempty tool names")
            return frozenset(values)

        self.allowed_tools = None if allowed_tools is None else names(allowed_tools)
        if domain_tools is not None and (
            not isinstance(domain_tools, Mapping)
            or any(not isinstance(key, str) or not key.strip() for key in domain_tools)
        ):
            raise ValueError("domain_tools must map domain names to sets of tool names")
        self.domain_tools = None if domain_tools is None else {
            domain: names(values) for domain, values in domain_tools.items()
        }

    def check(
        self, call: ToolCall | str, phase: Phase, available_tools: Collection[str],
        *, domain: str | None = None,
    ) -> PolicyDecision:
        name = call.name if isinstance(call, ToolCall) else call
        if phase != Phase.EXECUTE:
            return PolicyDecision(False, "Tools may only run during execute")
        if name not in available_tools:
            return PolicyDecision(False, f"Tool is not registered: {name}")
        if self.domain_tools is not None and name not in self.domain_tools.get(domain, ()):
            return PolicyDecision(False, f"Tool is not available in this domain: {name}")
        if self.allowed_tools is not None and name not in self.allowed_tools:
            return PolicyDecision(False, f"Tool is not allowed by policy: {name}")
        return PolicyDecision(True, "Registered tool allowed")
