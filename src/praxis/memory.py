"""Small, inspectable memory records and deterministic lexical retrieval.

JSON files contain either one record object or a list of record objects. A record
has ``id``, ``kind``, ``domain``, ``title``, ``content`` and optional ``tags``.
This module deliberately uses local term matching; it needs no embedding service.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any


MEMORY_KINDS = ("case", "negative", "rule", "skill")
_FUNCTION_WORDS = frozenset((
    "a an and are as at be by can could did do does for from had has have how in into is it "
    "many of on or should that the their there these this those to was were what when where "
    "which who why will with would"
).split())


@dataclass(frozen=True)
class MemoryRecord:
    """A reusable observation, counterexample, rule, or workflow description."""

    id: str
    kind: str
    domain: str
    title: str
    content: str
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("id", "kind", "domain", "title", "content"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Memory record {name} must be a nonempty string")
        if self.kind not in MEMORY_KINDS:
            raise ValueError(f"Memory kind must be one of {MEMORY_KINDS}")
        if not isinstance(self.tags, tuple) or any(
            not isinstance(tag, str) or not tag.strip() for tag in self.tags
        ):
            raise ValueError("Memory tags must be a tuple of nonempty strings")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MemoryRecord:
        """Read the JSON record shape, rejecting missing or unknown fields."""
        if not isinstance(value, Mapping):
            raise ValueError("A memory record must be an object")
        required = {"id", "kind", "domain", "title", "content"}
        missing = required - value.keys()
        unknown = value.keys() - required - {"tags"}
        if missing:
            raise ValueError(f"Missing memory fields: {', '.join(sorted(missing))}")
        if unknown:
            raise ValueError(f"Unknown memory fields: {', '.join(sorted(unknown))}")
        tags = value.get("tags", ())
        if not isinstance(tags, (list, tuple)):
            raise ValueError("Memory tags must be an array of strings")
        return cls(
            id=value["id"], kind=value["kind"], domain=value["domain"],
            title=value["title"], content=value["content"], tags=tuple(tags),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible record; tuples become JSON arrays."""
        return {
            "id": self.id, "kind": self.kind, "domain": self.domain,
            "title": self.title, "content": self.content, "tags": list(self.tags),
        }


@dataclass(frozen=True)
class SearchHit:
    record: MemoryRecord
    score: float


def _terms(text: str) -> set[str]:
    """Split mixed text and index overlapping Chinese bigrams and trigrams."""
    terms = set()
    for word in re.findall(r"[\u3400-\u9fff]+|[^\W_\u3400-\u9fff]+", text.casefold()):
        if "\u3400" <= word[0] <= "\u9fff" and len(word) > 2:
            for size in (2, 3):
                terms.update(word[i:i + size] for i in range(len(word) - size + 1))
        else:
            terms.add(word)
    return terms - _FUNCTION_WORDS


class MemoryStore:
    """An in-memory record collection with unique IDs and lexical search."""

    def __init__(self, records: Iterable[MemoryRecord] = ()) -> None:
        self._records: dict[str, MemoryRecord] = {}
        for record in records:
            self.add(record)

    @property
    def records(self) -> tuple[MemoryRecord, ...]:
        return tuple(self._records.values())

    @property
    def common_rules(self) -> tuple[MemoryRecord, ...]:
        """Load shared guidance separately from ranked domain hits."""
        return tuple(record for record in self._records.values()
                     if record.domain == "_common" and record.kind == "rule")

    def add(self, record: MemoryRecord) -> None:
        if not isinstance(record, MemoryRecord):
            raise TypeError("MemoryStore.add expects a MemoryRecord")
        if record.id in self._records:
            raise ValueError(f"Duplicate memory ID: {record.id}")
        self._records[record.id] = record

    @classmethod
    def from_directory(cls, path: str | Path) -> MemoryStore:
        """Read every ``*.json`` file recursively in sorted relative-path order.

        Invalid JSON, invalid records and duplicate IDs raise an error with the
        source path. Other file extensions are not memory inputs.
        """
        directory = Path(path)
        if not directory.is_dir():
            raise ValueError(f"Memory directory does not exist: {directory}")
        store = cls()
        files = sorted(
            (p for p in directory.rglob("*.json") if not p.name.startswith("._")),
            key=lambda p: p.relative_to(directory).as_posix(),
        )
        for file in files:
            try:
                value = json.loads(file.read_text(encoding="utf-8"))
                records = value if isinstance(value, list) else [value]
                for index, record in enumerate(records):
                    try:
                        store.add(MemoryRecord.from_dict(record))
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"record {index}: {exc}") from exc
            except (OSError, UnicodeError, ValueError) as exc:
                raise ValueError(f"Cannot load memory file {file}: {exc}") from exc
        return store

    def search(
        self, query: str, domain: str | None = None, limit: int = 5,
    ) -> list[SearchHit]:
        """Rank matching records by weighted query-term coverage.

        A term present in the title contributes 3, in tags 2, and in content 1.
        The sum is divided by the number of distinct query terms. Repetition
        does not inflate scores. Ties are ordered by record ID.
        """
        if not isinstance(query, str):
            raise TypeError("Search query must be a string")
        if domain is not None and not isinstance(domain, str):
            raise TypeError("Search domain must be a string or None")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("Search limit must be a nonnegative integer")
        query_terms = _terms(query)
        if not query_terms or limit == 0:
            return []
        hits = []
        for record in self._records.values():
            if domain is not None and record.domain != domain:
                continue
            score = (
                3 * len(query_terms & _terms(record.title))
                + 2 * len(query_terms & _terms(" ".join(record.tags)))
                + len(query_terms & _terms(record.content))
            ) / len(query_terms)
            if score > 0:
                hits.append(SearchHit(record, score))
        return sorted(hits, key=lambda hit: (-hit.score, hit.record.id))[:limit]
