# Architecture

PRAXIS-Suit uses one synchronous Python runtime. A caller supplies a domain, a model adapter and optionally a local knowledge directory, trusted tool handlers and a permission policy. Each invocation creates a session.

```mermaid
flowchart TD
    Task[Task and domain] --> Search[Search domain records]
    Library[Knowledge directory] --> Search
    Library --> Common[Shared rules]
    Common --> Context[Constraints and references]
    Search --> Context
    Context --> Model[Model turn]
    Model -->|Tool request| Policy[Permission and argument checks]
    Policy -->|Allowed| Tool[Registered Python function]
    Policy -->|Denied| History[Tool message and trace]
    Tool --> History
    History --> Checkpoint[Session checkpoint]
    History -->|Next turn| Model
    Model -->|Final reply| Check[Check required evidence]
    Check -->|Pass| Result[Sealed result]
    Check -->|Fail| Failed[Failed session]
    Result --> Handoff[Optional role handoff]
```

## One run, five phases

| Phase | Behavior | Implementation |
| --- | --- | --- |
| Retrieve | Search the selected domain and include the shared rules separately. Record the IDs and any retrieval gap. | [memory.py](../src/praxis/memory.py) |
| Anti-filter | Collect negative examples and rules as guidance for the model. | [runtime.py](../src/praxis/runtime.py) |
| Plan | Assemble the task, constraints and case or skill references into model messages. This phase prepares context without a separate planning request. | [runtime.py](../src/praxis/runtime.py) |
| Execute | Expose allowed schemas, validate each tool request, run the handler and append the result. Repeat within the round budget. | [policy.py](../src/praxis/policy.py) and [tools.py](../src/praxis/tools.py) |
| Seal | Accept the final reply or require a matching successful tool result. A failed check prevents sealing. | [runtime.py](../src/praxis/runtime.py) |

## Boundaries

**Knowledge.** The [library](brain-library.md) consists of plain records. A rule can influence the model. Only application code can register a callable or enforce a permission. No code is loaded from a skill description.

**Models.** The example adapter reads a numeric list from a fixed task format. The [provider adapter](MODELS.md) exchanges text and tool requests with a configured endpoint. Applications can implement the same `complete(messages, tools)` interface.

**Permissions.** A tool must be registered and in the execution phase. When configured, the domain mapping and caller allowlist both apply. A missing domain in a supplied mapping denies all tools. The same checks apply when exposing schemas and when handling a call. Handlers execute in the application process with its privileges.

**Persistence.** A checkpoint stores messages, evidence, constraints, the trace and the cumulative model-round count. The runtime writes after complete tool rounds and at terminal states. Resume with the same agent name, domain and required tool. Increase the total round budget to continue an exhausted run. The checkpoint cannot roll back external side effects if a process stops midway through a tool round. Design handlers to tolerate retries.

**Handoffs.** Only a sealed result can produce an [Envelope](../src/praxis/handoff.py). The recipient application explicitly loads the task, summary, evidence and constraints. A handoff file never starts another agent automatically.

For an example that links retrieval, execution and verification, see [the evidence walkthrough](anti-hallucination.md).
