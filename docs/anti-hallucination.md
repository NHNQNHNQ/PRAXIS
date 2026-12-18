# Evidence checks

A retrieved record can explain how to interpret a result. A successful tool call provides the result itself. The runtime records both so a reader can check which role each played.

## Follow a calculation

Run the example from the repository root after [installation](../README.md#run-the-first-example).

```sh
python examples/quickstart.py --values 2 4 9
praxis inspect runs/quickstart.json
```

The checkpoint contains three useful views of the same run.

| Field | What to check |
| --- | --- |
| `trace` | The retrieval event lists shared and domain IDs. The tool event records its name, call ID, inputs, permission decision and outcome. |
| `evidence` | Knowledge entries keep their own record IDs. A successful calculation adds a separate `tool_result` with the arguments and returned values. |
| `output` | With a required tool, the JSON string contains the tool name, call ID and verified return value. For this input the mean is 5. |

To verify that the handler saw your intended inputs, compare the arguments in the checkpoint to your original task.

```python
from praxis import Session

session = Session.load("runs/quickstart.json")
for item in session.evidence:
    if item["kind"] == "tool_result":
        print(item["call_id"], item["arguments"], item["result"])
```

## When evidence is missing

- With no knowledge directory the trace records `no_memory`. If a search has no matching domain record it records `no_domain_match`. Shared rules are still available when loaded.
- A rejected, invalid or failed call produces an error message for the model. Only successful calls add tool evidence.
- With `required_tool`, the last attempt for that tool must succeed. Its call ID, arguments and return value must agree with the stored evidence. A mismatch leaves the session failed and prevents handoff.
- Without a required tool, a small text check catches some first-person claims of calculation when the session has no successful tool result. Ordinary explanatory answers can finish without a tool.

## Limits

Use a required tool for computations. The text check cannot recognize every possible phrasing. Successful execution confirms what a handler returned for its actual inputs. It cannot establish whether the model chose the intended inputs, whether the method is appropriate, or whether a scientific interpretation is valid. Checkpoints are editable local JSON files. Only resume files you trust.
