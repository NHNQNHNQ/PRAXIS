"""Behavior checks for local retrieval and explicitly registered tools."""

import json
from pathlib import Path
import tempfile
import unittest

from praxis.memory import MemoryRecord, MemoryStore
from praxis.tools import Tool, ToolError, ToolRegistry


def record(identifier, *, domain="general", title="Table inspection", content="Count records.", tags=("table",)):
    return MemoryRecord(identifier, "case", domain, title, content, tags)


class MemoryTests(unittest.TestCase):
    def test_directory_loading_and_relevant_domain_search_are_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            # Create files in reverse order; reading order follows their names.
            (path / "d.json").write_text(json.dumps(record("weak", title="Records", content="Table notes.", tags=()).to_dict()))
            (path / "c.json").write_text(json.dumps(record("other", domain="other").to_dict()))
            (path / "b.json").write_text(json.dumps(record("alpha").to_dict()))
            (path / "a.json").write_text(json.dumps([record("zeta").to_dict()]))
            (path / "._a.json").write_bytes(b"\x00AppleDouble metadata")
            store = MemoryStore.from_directory(path)

        self.assertEqual([item.id for item in store.records], ["zeta", "alpha", "other", "weak"])
        hits = store.search("TABLE", domain="general")
        self.assertEqual([hit.record.id for hit in hits], ["alpha", "zeta", "weak"])
        self.assertGreater(hits[1].score, hits[2].score)
        self.assertEqual([hit.record.id for hit in store.search("table", domain="other")], ["other"])
        self.assertEqual(store.search("unmatched", domain="general"), [])
        self.assertEqual(len(store.search("table", domain="general", limit=1)), 1)

    def test_invalid_record_fields_are_rejected(self):
        invalid = (
            {"kind": "unknown"}, {"id": ""}, {"tags": "table"},
            {"tags": [False]}, {"content": None}, {"unexpected": "field"},
        )
        for changes in invalid:
            with self.subTest(changes=changes):
                value = record("one").to_dict()
                value.update(changes)
                with self.assertRaises(ValueError):
                    MemoryRecord.from_dict(value)
        value = record("one").to_dict()
        del value["domain"]
        with self.assertRaisesRegex(ValueError, "Missing memory fields"):
            MemoryRecord.from_dict(value)
        self.assertEqual(MemoryRecord.from_dict(record("one").to_dict()), record("one"))

    def test_duplicate_ids_are_rejected_in_memory_and_files(self):
        with self.assertRaisesRegex(ValueError, "Duplicate memory ID"):
            MemoryStore([record("same"), record("same")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "a.json").write_text(json.dumps(record("same").to_dict()))
            (path / "b.json").write_text(json.dumps(record("same").to_dict()))
            with self.assertRaisesRegex(ValueError, r"b\.json.*Duplicate memory ID"):
                MemoryStore.from_directory(path)

    def test_bad_json_and_invalid_records_report_the_source_file(self):
        for text in ("{broken", json.dumps({"id": "incomplete"})):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "broken.json"
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, r"broken\.json"):
                    MemoryStore.from_directory(directory)


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def total(items, mode):
            self.calls.append((items, mode))
            return {"total": sum(item["value"] for item in items), "mode": mode}

        self.registry = ToolRegistry([Tool(
            "total", "Total values in a list of entries.",
            {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"value": {"type": "number"}},
                            "required": ["value"],
                        },
                    },
                    "mode": {"type": "string", "enum": ["sum"]},
                },
                "required": ["items", "mode"],
            },
            total,
        )])

    def test_invalid_calls_are_rejected_before_the_handler_runs(self):
        requests = (
            ("missing", {"items": [], "mode": "sum"}),
            ("total", {"items": [], "mode": "sum", "extra": 1}),
            ("total", {"mode": "sum"}),
            ("total", {"items": [{"value": True}], "mode": "sum"}),
            ("total", {"items": [{"value": 1, "extra": 1}], "mode": "sum"}),
            ("total", {"items": [], "mode": "unknown"}),
        )
        for name, arguments in requests:
            with self.subTest(name=name, arguments=arguments):
                with self.assertRaises(ToolError):
                    self.registry.execute(name, arguments)
                self.assertEqual(self.calls, [])

    def test_nested_valid_input_returns_serializable_results(self):
        arguments = {"items": [{"value": 2}, {"value": 1.5}], "mode": "sum"}
        result = self.registry.execute("total", arguments)
        self.assertEqual(json.loads(json.dumps(result)), {"total": 3.5, "mode": "sum"})
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.registry.names, ("total",))

    def test_schema_snapshots_cannot_change_registered_arguments(self):
        snapshot = self.registry.schemas()
        snapshot[0]["function"]["parameters"]["properties"].clear()
        snapshot[0]["function"]["name"] = "changed"
        self.assertEqual(self.registry.schemas()[0]["function"]["name"], "total")
        self.assertEqual(self.registry.execute("total", {"items": [{"value": 4}], "mode": "sum"})["total"], 4)
        with self.assertRaises(ToolError):
            self.registry.execute("total", {"items": [], "mode": "sum", "extra": 1})

    def test_unsupported_schema_keywords_are_rejected_at_registration(self):
        with self.assertRaisesRegex(ValueError, "Unsupported schema keywords"):
            Tool("unsupported", "Unsupported schema.", {"type": "object", "anyOf": []}, lambda: {})


if __name__ == "__main__":
    unittest.main()
