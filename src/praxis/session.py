"""Inspectable run state and JSON checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
import tempfile
from typing import Any

from .handoff import Envelope
from .policy import Phase
from .types import Message


class RunStatus(str, Enum):
    RUNNING = "running"
    SEALED = "sealed"
    EXHAUSTED = "exhausted"
    FAILED = "failed"


def _write_json(path: str | Path, value: Any) -> Path:
    """Replace checkpoints only after their full JSON has been written."""
    destination = Path(path)
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


@dataclass
class Session:
    agent: str
    domain: str
    task: str
    messages: list[Message] = field(default_factory=list)
    phase: Phase = Phase.RETRIEVE
    status: RunStatus = RunStatus.RUNNING
    output: str = ""
    steps: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name in ("agent", "domain", "task"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"Session {name} must be a nonempty string")
        if not isinstance(self.messages, list) or any(
            not isinstance(message, Message) for message in self.messages
        ):
            raise ValueError("Session messages must be a list of Message objects")
        if not isinstance(self.phase, Phase) or not isinstance(self.status, RunStatus):
            raise ValueError("Session phase and status must use the public enums")
        if not isinstance(self.output, str):
            raise ValueError("Session output must be a string")
        if type(self.steps) is not int or self.steps < 0:
            raise ValueError("Session steps must be a nonnegative integer")
        for name in ("trace", "evidence"):
            value = getattr(self, name)
            if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
                raise ValueError(f"Session {name} must be an array of objects")
        if not isinstance(self.constraints, list) or any(
            not isinstance(item, str) for item in self.constraints
        ):
            raise ValueError("Session constraints must be an array of strings")
        if (self.status == RunStatus.SEALED) != (self.phase == Phase.SEAL):
            raise ValueError("Only sealed sessions may use the seal phase")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1, "agent": self.agent, "domain": self.domain,
            "task": self.task, "messages": [message.to_dict() for message in self.messages],
            "phase": self.phase.value, "status": self.status.value, "output": self.output,
            "steps": self.steps, "trace": self.trace,
            "evidence": self.evidence, "constraints": self.constraints,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Session:
        fields = {
            "schema_version", "agent", "domain", "task", "messages", "phase", "status",
            "output", "steps", "trace", "evidence", "constraints",
        }
        if not isinstance(value, Mapping) or set(value) != fields:
            raise ValueError("Invalid session fields")
        if type(value["schema_version"]) is not int or value["schema_version"] != 1:
            raise ValueError("Unsupported session schema_version")
        if not isinstance(value["messages"], list):
            raise ValueError("Session messages must be an array")
        data = dict(value)
        del data["schema_version"]
        data["messages"] = [Message.from_dict(message) for message in value["messages"]]
        data["phase"] = Phase(value["phase"])
        data["status"] = RunStatus(value["status"])
        return cls(**data)

    def save(self, path: str | Path) -> Path:
        return _write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> Session:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class RunResult:
    session: Session

    @property
    def output(self) -> str:
        return self.session.output

    @property
    def status(self) -> RunStatus:
        return self.session.status

    def to_envelope(self, recipient: str) -> Envelope:
        if self.status != RunStatus.SEALED:
            raise ValueError("Only a sealed result can become a handoff envelope")
        return Envelope(
            sender=self.session.agent, recipient=recipient, task=self.session.task,
            summary=self.output, evidence=list(self.session.evidence),
            constraints=list(self.session.constraints),
        )

    def save_trace(self, path: str | Path) -> Path:
        return _write_json(path, {
            "agent": self.session.agent, "domain": self.session.domain,
            "task": self.session.task, "status": self.status.value,
            "trace": self.session.trace,
        })
