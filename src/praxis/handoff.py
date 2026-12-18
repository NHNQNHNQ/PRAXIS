"""Portable summaries exchanged between application agents."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class Envelope:
    sender: str
    recipient: str
    task: str
    summary: str
    evidence: list[dict[str, Any]] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported envelope schema_version")
        for name in ("sender", "recipient", "task"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"Envelope {name} must be a nonempty string")
        if not isinstance(self.summary, str):
            raise ValueError("Envelope summary must be a string")
        if not isinstance(self.evidence, list) or any(
            not isinstance(item, dict) for item in self.evidence
        ):
            raise ValueError("Envelope evidence must be an array of objects")
        if not isinstance(self.constraints, list) or any(
            not isinstance(item, str) for item in self.constraints
        ):
            raise ValueError("Envelope constraints must be an array of strings")
        json.dumps(self.to_dict(), allow_nan=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "sender": self.sender,
            "recipient": self.recipient, "task": self.task, "summary": self.summary,
            "evidence": self.evidence, "constraints": self.constraints,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Envelope:
        fields = {"schema_version", "sender", "recipient", "task", "summary", "evidence", "constraints"}
        if not isinstance(value, Mapping) or set(value) != fields:
            raise ValueError("Invalid envelope fields")
        return cls(**value)

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> Envelope:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
