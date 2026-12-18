"""Small deterministic model and numeric tool used by the local examples."""

import json
from pathlib import Path

from praxis import Agent, MemoryStore, ModelReply, ToolCall
from praxis.numeric import numeric_policy, numeric_tools


EXAMPLE_ROOT = Path(__file__).resolve().parent
OUTPUT = EXAMPLE_ROOT.parent / "runs"
TASK = "Summarize these numeric measurements: [3, 5, 8, 13, 21]"


class LocalDemoModel:
    """Exercise the model/tool protocol without an external service."""

    def complete(self, messages, tools):
        if messages[-1].role == "tool":
            return ModelReply(content=messages[-1].content)
        values = json.loads(messages[-1].content.partition(":")[2])
        if not values:
            return ModelReply(content="Please provide at least one measurement.")
        return ModelReply(tool_calls=[
            ToolCall(id="summary-1", name="summarize_numbers", arguments={"values": values})
        ])


def build_agent(model=None, max_steps=8):
    return Agent(
        name="measurement-analyst",
        domain="omics",
        model=model if model is not None else LocalDemoModel(),
        memory=MemoryStore.from_directory(EXAMPLE_ROOT.parent / "knowledge"),
        tools=numeric_tools(),
        policy=numeric_policy(),
        required_tool="summarize_numbers",
        max_steps=max_steps,
    )


def print_result(result):
    print(result.output or result.session.trace[-1].get("message", ""))
    print("Knowledge:", ", ".join(r["id"] for r in result.session.evidence if "id" in r))
    print("\nStatus:", result.status.value)
    print("Model rounds:", result.session.steps)
