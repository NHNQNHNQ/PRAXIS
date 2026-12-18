# API guide

## Register tools

Each tool combines a public name, a description, a parameter schema and a Python callable.

```python
from statistics import fmean
from praxis import Tool, ToolRegistry

def summarize(values):
    if not values:
        raise ValueError("At least one value is required")
    return {"count": len(values), "mean": fmean(values)}

tools = ToolRegistry([
    Tool(
        name="summarize",
        description="Compute sample count and arithmetic mean.",
        parameters={
            "type": "object",
            "properties": {
                "values": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["values"],
            "additionalProperties": False,
        },
        handler=summarize,
    ),
])

print(tools.execute("summarize", {"values": [2, 4, 6]}))
```

Arguments are checked before the handler runs. Missing required values, unknown arguments, and incompatible JSON types raise `ToolError`. Handler outputs must be JSON-compatible and use finite numbers. `schemas()` returns independent copies of the model-facing function definitions.

The supported parameter-schema keywords are `type`, `description`, `enum`, `properties`, `required`, `additionalProperties`, and `items`. Nested objects and arrays are supported. Unsupported schema keywords are rejected at registration. Objects default to `additionalProperties: false`. A `skill` memory record does not register a handler by itself.

## Add memory

```python
from praxis import MemoryRecord, MemoryStore

memory = MemoryStore([
    MemoryRecord(
        id="report-measurements",
        kind="rule",
        domain="omics",
        title="Report measured values with evidence",
        content="Retain sample count and distinguish tool output from interpretation.",
        tags=("measurements", "summary"),
    ),
])

for hit in memory.search("summary of measurements", domain="omics"):
    print(hit.record.id, hit.score)
```

`MemoryStore.from_directory(path)` reads JSON objects or arrays of objects in sorted file order. It searches subdirectories, rejects invalid records and duplicate IDs, and ignores macOS AppleDouble sidecars. JSON records use the same fields as `MemoryRecord`, with a JSON array for `tags`. See [the Omics records](../knowledge/omics.json).

Record kinds are `case`, `negative`, `rule`, and `skill`. IDs must be unique within a store. Search ranks distinct query-term matches with weights of 3 for titles, 2 for tags, and 1 for content, divided by the number of query terms. This score measures lexical overlap. Use `memory.common_rules` to read shared rules separately.

## Compose an agent

```python
from praxis import Agent, OpenAICompatibleModel, PermissionPolicy, RunStatus

agent = Agent(
    name="analyst",
    domain="omics",
    model=OpenAICompatibleModel.from_env(),
    memory=memory,
    tools=tools,
    policy=PermissionPolicy(allowed_tools={"summarize"}, domain_tools={"omics": {"summarize"}}),
    required_tool="summarize",
    max_steps=8,
)
result = agent.run("Summarize the measurements 2, 4, 6.", checkpoint="runs/analysis.json")

if result.status == RunStatus.SEALED:
    print(result.output)
    result.to_envelope(recipient="reviewer").save("runs/handoff.json")
else:
    print(result.status.value)
```

`Agent.run(task, checkpoint=None)` creates a new session. `Agent.resume(checkpoint)` continues a compatible saved session. `max_steps` is a total model-round budget, including rounds before resumption. `PermissionPolicy()` permits registered tools during Execute. An empty `allowed_tools` set denies all calls. With `domain_tools`, only names in the selected domain are visible and permitted. An omitted domain in that mapping gets no tools. Both restrictions apply when supplied together.

Set `required_tool` to return its verified result as JSON and require the same setting when resuming. Without this setting, a model can answer an explanatory question in plain text. See [evidence checks](anti-hallucination.md).

## Inspect run state

`RunResult` exposes `output`, `status`, and `session`. The table lists all possible states.

| Status | Meaning |
| --- | --- |
| `running` | Session is in progress. |
| `sealed` | The model finished and any required evidence checks passed. |
| `exhausted` | The configured model-round budget was reached. |
| `failed` | Preparation, a model turn or an evidence check failed. Inspect the trace for details. |

Tool errors are returned to the model as `{"ok": false, "error": ...}` and do not by themselves end the run. Successful tools return `{"ok": true, "result": ...}`. A sealed status describes completion of the model/tool interaction. It does not independently validate a scientific conclusion.

```python
from praxis import Session

session = Session.load("runs/analysis.json")
print(session.phase.value, session.steps)
for event in session.trace:
    print(event["event"], event["phase"])
result.save_trace("runs/analysis-trace.json")
```

The [checkpoint example](../examples/checkpoint_resume.py) uses one round and continues with a larger budget. The [architecture guide](architecture.md) explains how to handle side effects when a run is interrupted.

## Exchange handoffs

```python
from praxis import Envelope

handoff = Envelope.load("runs/handoff.json")
print(handoff.sender, handoff.recipient)
print(handoff.summary)
for observation in handoff.evidence:
    print(observation)
```

An envelope is an explicit data exchange. The receiving application decides which agent should consume it and how to incorporate the retained constraints.

## Implement a model

A model implements one synchronous method.

```python
from praxis import ModelReply

class MyModel:
    def complete(self, messages, tools):
        return ModelReply(content="Final answer from the configured model")
```

Return `ToolCall` objects in `ModelReply.tool_calls` to request registered functions. The local example in [example_support.py](../examples/example_support.py) exercises this protocol without a network request. For endpoint-backed models, see [model setup](MODELS.md).
