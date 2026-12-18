"""Regression checks for the public runtime, independent of any model service."""

import json
from pathlib import Path
import tempfile
import unittest

from praxis import (
    Agent, MemoryRecord, MemoryStore, ModelReply, PermissionPolicy, RunStatus,
    Tool, ToolCall, ToolRegistry,
)


class Script:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.shown = []

    def complete(self, messages, tools):
        self.shown.append([item["function"]["name"] for item in tools])
        return next(self.turns)


class PublicRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.cjk_sample = "".join(map(chr, range(0x4E00, 0x4E05)))
        self.memory = MemoryStore([
            MemoryRecord("units", "rule", "_common", "Units", "Retain the units."),
            MemoryRecord("m", "case", "omics", self.cjk_sample, "Numeric measurements"),
            MemoryRecord("n", "case", "md", self.cjk_sample, "Other domain"),
        ])
        self.invocations = []
        self.tools = ToolRegistry([
            Tool(name, "Test only", {"type": "object"}, self.measure)
            for name in ("mean", "other")
        ])
        self.request = ModelReply(tool_calls=[ToolCall("c1", "mean", {})])
        self.answer = ModelReply(content="I computed the mean=3.")

    def measure(self):
        self.invocations.append(True)
        return {"mean": 3}

    def agent(self, model, **options):
        return Agent("reader", "omics", model, tools=self.tools, memory=self.memory, **options)

    def test_mixed_query_and_common_rules(self):
        result = self.agent(Script(ModelReply(content="OK"))).run(chr(0x4E10) + self.cjk_sample + "QC")
        self.assertEqual([r["id"] for r in result.session.evidence], ["units", "m"])
        self.assertEqual(result.session.constraints, ["Retain the units."])

    def test_no_domain_hit_is_visible_even_with_common_rules(self):
        run = self.agent(Script(ModelReply(content="OK"))).run("xyzzy")
        self.assertEqual(run.status, RunStatus.SEALED)
        self.assertEqual(run.session.trace[0]["reason"], "no_domain_match")
        self.assertEqual(run.session.constraints, ["Retain the units."])

    def test_domain_and_user_restrictions_apply_to_schemas_and_handlers(self):
        for mapping, allowed in [({"omics": {"other"}}, {"mean"}), ({"md": {"mean"}}, None)]:
            with self.subTest(mapping=mapping):
                policy = PermissionPolicy(allowed_tools=allowed, domain_tools=mapping)
                model = Script(self.request, ModelReply(content="Cannot run."))
                session = self.agent(model, policy=policy).run("Check availability").session
                self.assertEqual(model.shown, [[], []])
                self.assertEqual(self.invocations, [])
                self.assertEqual(json.loads(session.messages[-2].content)["error"]["type"],
                                 "permission_denied")

    def test_domain_policy_rejects_ambiguous_input(self):
        for bad in [[], {"": set()}, {"omics": "mean"}, {"omics": {""}}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PermissionPolicy(domain_tools=bad)

    def test_claim_without_calculation_cannot_be_handed_off(self):
        for text in ("I computed the mean=3.", "We have calculated 3."):
            with self.subTest(text=text):
                run = self.agent(Script(ModelReply(content=text))).run("measurements")
                self.assertEqual(run.status, RunStatus.FAILED)
                self.assertNotIn("3", run.output)
                with self.assertRaises(ValueError):
                    run.to_envelope("next")

    def test_missing_denied_failed_or_wrong_tool_is_not_evidence(self):
        for calls, allowed in [
            ([], {"mean"}),
            ([self.request], set()),
            ([ModelReply(tool_calls=[ToolCall("bad", "mean", {"x": 1})])], {"mean"}),
            ([ModelReply(tool_calls=[ToolCall("other-id", "other", {})])], {"other", "mean"}),
        ]:
            with self.subTest(allowed=allowed):
                model = Script(*calls, ModelReply(content="Done."))
                result = self.agent(model, policy=PermissionPolicy(allowed),
                                    required_tool="mean").run("measurements")
                self.assertEqual(result.status, RunStatus.FAILED)
                self.assertIn("mean", result.output)

    def test_required_tool_uses_actual_return_after_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            first = self.agent(Script(self.request), max_steps=1, required_tool="mean")
            self.assertEqual(first.run("measurements", path).status, RunStatus.EXHAUSTED)
            with self.assertRaises(ValueError):
                self.agent(Script(self.answer)).resume(path)
            second = self.agent(Script(ModelReply(content="mean=999")), required_tool="mean")
            result = second.resume(path)
            self.assertEqual(result.status, RunStatus.SEALED)
            self.assertEqual(json.loads(result.output),
                             {"tool": "mean", "call_id": "c1", "result": {"mean": 3}})
            self.assertEqual(len(self.invocations), 1)

    def test_failed_last_attempt_invalidates_earlier_success(self):
        bad = ModelReply(tool_calls=[ToolCall("c2", "mean", {"unexpected": 1})])
        model = Script(self.request, bad, self.answer)
        result = self.agent(model, required_tool="mean").run("measurements")
        self.assertEqual(len(self.invocations), 1)
        self.assertEqual(result.status, RunStatus.FAILED)

    def test_inconsistent_checkpoint_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            first = self.agent(Script(self.request), max_steps=1, required_tool="mean")
            first.run("measurements", path)
            saved = path.read_text(encoding="utf-8")
            for key, value in [("call_id", "wrong"), ("result", {"mean": 9}), ("arguments", {"x": 1})]:
                with self.subTest(field=key):
                    state = json.loads(saved)
                    state["evidence"][-1][key] = value
                    path.write_text(json.dumps(state), encoding="utf-8")
                    second = self.agent(Script(self.answer), required_tool="mean")
                    self.assertEqual(second.resume(path).status, RunStatus.FAILED)

    def test_common_rules_do_not_consume_domain_slots(self):
        for i in range(6):
            self.memory.add(MemoryRecord(f"a{i}", "case", "omics", "Priority", "Topic"))
        session = self.agent(Script(ModelReply(content="OK"))).run("Priority").session
        self.assertEqual(len(session.trace[0]["record_ids"]), 5)
        self.assertEqual(session.trace[0]["common_ids"], ["units"])
