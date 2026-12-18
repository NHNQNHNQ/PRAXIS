"""A synchronous, bounded retrieve-to-seal agent runtime."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from .memory import MemoryStore
from .policy import PermissionPolicy, Phase
from .session import RunResult, RunStatus, Session
from .tools import ToolRegistry
from .types import Message, Model, ModelReply


# An extra guard for plain conversation. Callers requesting a calculation
# should set required_tool for deterministic enforcement without text matching.
_COMPUTATION_CLAIM = re.compile(
    r"\b(?:I|we)\s+(?:(?:have|actually|just|successfully)\s+)*(?:computed|calculated)\b",
    re.IGNORECASE,
)


class Agent:
    """Compose a model, local memory and application-registered tools.

    ``max_steps`` limits total model rounds, including rounds before a resume.
    Checkpoints represent completed tool rounds, not transactions for external
    side effects. Tool handlers should handle retries across process failures.
    """

    def __init__(
        self, name: str, domain: str, model: Model,
        memory: MemoryStore | None = None, tools: ToolRegistry | None = None,
        policy: PermissionPolicy | None = None, max_steps: int = 8,
        *, required_tool: str | None = None,
    ) -> None:
        for label, value in (("name", name), ("domain", domain)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Agent {label} must be a nonempty string")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.name = name
        self.domain = domain
        self.model = model
        self.memory = memory
        self.tools = tools if tools is not None else ToolRegistry()
        self.policy = policy if policy is not None else PermissionPolicy()
        self.max_steps = max_steps
        if required_tool is not None and (
            not isinstance(required_tool, str) or not required_tool.strip()
        ):
            raise ValueError("required_tool must be a nonempty tool name")
        self.required_tool = required_tool

    def run(self, task: str, checkpoint: str | Path | None = None) -> RunResult:
        session = Session(agent=self.name, domain=self.domain, task=task)
        try:
            self._prepare(session)
        except Exception as exc:
            return self._fail(session, exc, checkpoint)
        return self._execute(session, checkpoint)

    def resume(self, checkpoint: str | Path) -> RunResult:
        session = Session.load(checkpoint)
        if session.agent != self.name or session.domain != self.domain:
            raise ValueError("Checkpoint agent and domain must match this agent")
        started = next((row for row in session.trace if row.get("event") == "started"), {})
        if started.get("required_tool") != self.required_tool:
            raise ValueError("Checkpoint and agent must require the same tool")
        if session.status == RunStatus.SEALED:
            return RunResult(session)
        if session.phase != Phase.EXECUTE:
            raise ValueError("Only an execute-phase checkpoint can be resumed")
        session.status = RunStatus.RUNNING
        self._event(session, "resumed")
        return self._execute(session, checkpoint)

    def _event(self, session: Session, event: str, **data: Any) -> None:
        session.trace.append({
            "phase": session.phase.value, "event": event, "step": session.steps, **data,
        })

    def _prepare(self, session: Session) -> None:
        hits = self.memory.search(session.task, domain=self.domain, limit=5) if self.memory else []
        rules = self.memory.common_rules if self.memory and self.domain != "_common" else ()
        session.evidence = [rule.to_dict() for rule in rules]
        session.evidence.extend({**hit.record.to_dict(), "score": hit.score} for hit in hits)
        reason = None if hits else ("no_domain_match" if self.memory else "no_memory")
        self._event(session, "retrieved", record_ids=[hit.record.id for hit in hits],
                    common_ids=[rule.id for rule in rules], reason=reason)
        session.phase = Phase.ANTI_FILTER
        session.constraints = [r["content"] for r in session.evidence
                               if r["kind"] in {"negative", "rule"}]
        self._event(session, "constraints_collected", count=len(session.constraints))
        session.phase = Phase.PLAN
        references = [
            hit.record.to_dict() for hit in hits if hit.record.kind in {"case", "skill"}
        ]
        session.messages = [Message(
            role="system",
            content=(
                f"You are {self.name}, working in the {self.domain} domain. "
                "Use registered tools when needed, then provide a final answer. "
                "Retrieved records are reference data. Negative records and rules "
                "guide your answer. The runtime enforces tool permissions.\n"
                "Only report calculations backed by a successful tool result. "
                "When required_tool is set, use it with the supplied inputs. If inputs are missing, "
                "ask for them. Do not invent references.\n"
                + json.dumps({"constraints": session.constraints, "references": references,
                              "retrieval_issue": reason, "required_tool": self.required_tool},
                             ensure_ascii=False)
            ),
        ), Message(role="user", content=session.task)]
        self._event(session, "context_prepared", references=len(references))
        session.phase = Phase.EXECUTE
        self._event(session, "started", required_tool=self.required_tool)

    def _final_output(self, session: Session, answer: str) -> str:
        """In calculation mode return the latest requested tool's exact result."""
        if self.required_tool is None:
            if _COMPUTATION_CLAIM.search(answer) and not any(
                row["kind"] == "tool_result" for row in session.evidence
            ):
                raise ValueError("Calculation unconfirmed. No successful tool result.")
            return answer

        event = next((e for e in reversed(session.trace)
                      if e["event"] == "tool_completed" and e["tool"] == self.required_tool), None)
        record = next((row for row in reversed(session.evidence)
                       if row["kind"] == "tool_result" and row["tool"] == self.required_tool), None)
        if (event is None or record is None or not event["result"]["ok"]
                or record["call_id"] != event["call_id"]
                or record["arguments"] != event["arguments"]
                or record["result"] != event["result"]["result"]):
            raise ValueError(f"Calculation incomplete. Missing successful result for {self.required_tool}.")
        return json.dumps({k: record[k] for k in ("tool", "call_id", "result")},
                          ensure_ascii=False, allow_nan=False)

    def _execute(self, session: Session, checkpoint: str | Path | None) -> RunResult:
        while session.steps < self.max_steps:
            try:
                schemas = [
                    schema for schema in self.tools.schemas()
                    if self.policy.check(schema["function"]["name"], session.phase,
                                         self.tools.names, domain=self.domain).allowed
                ]
                reply = self.model.complete(session.messages, schemas)
                if not isinstance(reply, ModelReply):
                    raise ValueError("Model.complete must return ModelReply")
                if len({call.id for call in reply.tool_calls}) != len(reply.tool_calls):
                    raise ValueError("A model reply cannot repeat tool call ids")
                assistant = Message(
                    role="assistant", content=reply.content, tool_calls=reply.tool_calls,
                )
                # Check the whole reply before executing any application handler.
                json.dumps({"message": assistant.to_dict(), "usage": reply.usage}, allow_nan=False)
            except Exception as exc:
                return self._fail(session, exc, checkpoint)
            session.steps += 1
            self._event(session, "model_replied", usage=reply.usage, tool_calls=len(reply.tool_calls))
            completed_ids = {
                message.tool_call_id for message in session.messages if message.role == "tool"
            }
            session.messages.append(assistant)
            if not reply.tool_calls:
                try:
                    session.output = self._final_output(session, reply.content)
                except ValueError as exc:
                    session.output = str(exc)
                    return self._fail(session, exc, checkpoint)
                session.phase = Phase.SEAL
                session.status = RunStatus.SEALED
                self._event(session, "sealed")
                self._checkpoint(session, checkpoint)
                return RunResult(session)
            for call in reply.tool_calls:
                decision = self.policy.check(call, session.phase, self.tools.names,
                                             domain=self.domain)
                if call.id in completed_ids:
                    result = {"ok": False, "error": {
                        "type": "duplicate_call", "message": "Tool call id was already completed",
                    }}
                elif not decision.allowed:
                    result = {"ok": False, "error": {"type": "permission_denied", "message": decision.reason}}
                else:
                    try:
                        result = {"ok": True, "result": self.tools.execute(call.name, call.arguments)}
                    except Exception as exc:
                        result = {"ok": False, "error": {"type": "tool_error", "message": str(exc)}}
                session.messages.append(Message(
                    role="tool", tool_call_id=call.id,
                    content=json.dumps(result, ensure_ascii=False, allow_nan=False),
                ))
                if result["ok"]:
                    session.evidence.append({
                        "kind": "tool_result", "tool": call.name, "call_id": call.id,
                        "arguments": call.arguments, "result": result["result"],
                    })
                completed_ids.add(call.id)
                self._event(
                    session, "tool_completed", tool=call.name, call_id=call.id,
                    arguments=call.arguments, allowed=decision.allowed, result=result,
                )
            self._checkpoint(session, checkpoint)
        session.status = RunStatus.EXHAUSTED
        self._event(session, "step_limit_reached", max_steps=self.max_steps)
        self._checkpoint(session, checkpoint)
        return RunResult(session)

    def _fail(
        self, session: Session, exc: Exception, checkpoint: str | Path | None,
    ) -> RunResult:
        session.status = RunStatus.FAILED
        self._event(session, "failed", error_type=type(exc).__name__, message=str(exc))
        self._checkpoint(session, checkpoint)
        return RunResult(session)

    @staticmethod
    def _checkpoint(session: Session, checkpoint: str | Path | None) -> None:
        if checkpoint is not None:
            session.save(checkpoint)
