import json
from pathlib import Path
import tempfile
import unittest

from praxis import (
    Agent, Envelope, MemoryRecord, MemoryStore, ModelReply, PermissionPolicy,
    Phase, RunStatus, Session, Tool, ToolCall, ToolRegistry,
)


class ReplySequence:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    def complete(self, messages, tools):
        self.calls.append((list(messages), tools))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.invocations = []

        def measure(value):
            self.invocations.append(value)
            return {"measured": value * 2}

        self.tools = ToolRegistry([Tool(
            "measure", "Double a numeric measurement",
            {"type": "object", "properties": {"value": {"type": "number"}},
             "required": ["value"]}, measure,
        )])

    def agent(self, model, **kwargs):
        return Agent("analyst", "omics", model, tools=self.tools, **kwargs)

    @staticmethod
    def call(call_id="call-1", value=4):
        return ModelReply(tool_calls=[ToolCall(call_id, "measure", {"value": value})])

    def test_tool_evidence_survives_checkpoint_and_handoff(self):
        memory = MemoryStore([
            MemoryRecord("rule-1", "rule", "omics", "Measurement rule", "Use measured values", ("measurement",)),
            MemoryRecord("case-1", "case", "omics", "Measurement example", "Record the input", ("measurement",)),
        ])
        model = ReplySequence(self.call(), ModelReply(content="Measured value: 8"))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "session.json"
            result = self.agent(model, memory=memory).run("measurement summary", checkpoint)
            self.assertEqual(result.status, RunStatus.SEALED)
            self.assertEqual(self.invocations, [4])
            self.assertIn("Use measured values", model.calls[0][0][0].content)
            self.assertEqual(json.loads(model.calls[1][0][-1].content),
                             {"ok": True, "result": {"measured": 8}})
            self.assertEqual(Session.load(checkpoint).to_dict(), result.session.to_dict())
            path = Path(directory) / "handoff.json"
            result.to_envelope("reviewer").save(path)
            envelope = Envelope.load(path)
            tools = [item for item in envelope.evidence if item.get("kind") == "tool_result"]
            self.assertEqual(tools[0]["result"], {"measured": 8})
            self.assertEqual(envelope.constraints, ["Use measured values"])
            self.assertEqual(envelope.recipient, "reviewer")

    def test_permission_denial_is_returned_without_running_handler(self):
        model = ReplySequence(self.call(), ModelReply(content="Tool not permitted"))
        result = self.agent(model, policy=PermissionPolicy(allowed_tools=set())).run("measure")
        self.assertEqual(self.invocations, [])
        self.assertEqual(result.status, RunStatus.SEALED)
        denial = json.loads(model.calls[1][0][-1].content)
        self.assertEqual(denial["error"]["type"], "permission_denied")
        self.assertFalse(any(row.get("kind") == "tool_result" for row in result.session.evidence))

    def test_exhausted_checkpoint_continues_without_replaying_tool(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "session.json"
            first = self.agent(ReplySequence(self.call()), max_steps=1).run("measure", checkpoint)
            self.assertEqual(first.status, RunStatus.EXHAUSTED)
            self.assertEqual(first.session.phase, Phase.EXECUTE)
            with self.assertRaises(ValueError):
                first.to_envelope("reviewer")
            resumed = self.agent(ReplySequence(ModelReply(content="Finished")), max_steps=3).resume(checkpoint)
            self.assertEqual(resumed.status, RunStatus.SEALED)
            self.assertEqual(resumed.session.steps, 2)
            self.assertEqual(self.invocations, [4])
            unused_model = ReplySequence(AssertionError("A sealed checkpoint must not call the model"))
            again = self.agent(unused_model).resume(checkpoint)
            self.assertEqual(again.output, "Finished")
            self.assertEqual(unused_model.calls, [])

    def test_repeated_call_id_does_not_repeat_side_effect(self):
        model = ReplySequence(self.call(), self.call(), ModelReply(content="Finished"))
        result = self.agent(model).run("measure")
        self.assertEqual(result.status, RunStatus.SEALED)
        self.assertEqual(self.invocations, [4])
        duplicate = json.loads(model.calls[2][0][-1].content)
        self.assertEqual(duplicate["error"]["type"], "duplicate_call")

    def test_invalid_arguments_do_not_execute_tool_and_model_can_recover(self):
        model = ReplySequence(self.call(value=True), self.call("call-2", 3), ModelReply(content="Finished"))
        result = self.agent(model).run("measure")
        self.assertEqual(result.status, RunStatus.SEALED)
        self.assertEqual(self.invocations, [3])
        failure = json.loads(model.calls[1][0][-1].content)
        self.assertEqual(failure["error"]["type"], "tool_error")

    def test_model_failure_is_failed_and_checkpoint_identity_is_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "session.json"
            result = self.agent(ReplySequence(RuntimeError("Endpoint unavailable"))).run("measure", checkpoint)
            self.assertEqual(result.status, RunStatus.FAILED)
            self.assertEqual(result.output, "")
            self.assertEqual(self.invocations, [])
            self.assertEqual(Session.load(checkpoint).status, RunStatus.FAILED)
            with self.assertRaisesRegex(ValueError, "must match"):
                Agent("different-agent", "omics", ReplySequence()).resume(checkpoint)

    def test_phase_permissions_and_unknown_tools_are_denied(self):
        policy = PermissionPolicy()
        self.assertFalse(policy.check("measure", Phase.PLAN, self.tools.names).allowed)
        self.assertFalse(policy.check("missing", Phase.EXECUTE, self.tools.names).allowed)
        self.assertTrue(policy.check("measure", Phase.EXECUTE, self.tools.names).allowed)

    def test_unknown_serialized_versions_and_inconsistent_states_are_rejected(self):
        session = Session("analyst", "omics", "measure")
        data = session.to_dict()
        data["schema_version"] = 999
        with self.assertRaises(ValueError):
            Session.from_dict(data)
        data = session.to_dict()
        data["status"] = "sealed"
        with self.assertRaises(ValueError):
            Session.from_dict(data)
        envelope = Envelope("sender", "recipient", "task", "summary").to_dict()
        envelope["schema_version"] = 999
        with self.assertRaises(ValueError):
            Envelope.from_dict(envelope)


if __name__ == "__main__":
    unittest.main()
