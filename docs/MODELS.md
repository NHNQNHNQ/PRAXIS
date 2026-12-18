# Model connectors

The synchronous method `complete(messages, tools)` returns a `ModelReply` containing text, function calls, and provider usage metadata. A model connector handles the wire format. The runtime handles registered tools and the execution loop.

## Configure a provider

`OpenAICompatibleModel` uses Python's standard library and sends a JSON request to `<base_url>/chat/completions`. Configure a provider that supports text messages and Chat Completions function tools. The default base URL is `https://api.openai.com/v1`. Select another provider or a local endpoint explicitly.

```sh
export PRAXIS_MODEL="your-model-id"
export PRAXIS_BASE_URL="https://api.openai.com/v1"
```

Supply `PRAXIS_API_KEY` through your local secret manager if the provider requires one. Keep it out of scripts, logs and version control.

`PRAXIS_MODEL` is required. `PRAXIS_BASE_URL` is optional. `PRAXIS_API_KEY` is optional for local servers that accept unauthenticated requests and is sent as a Bearer token when provided. The connector reads the process environment. It does not load `.env` files or discover credentials from other applications.

```python
from praxis import Message, OpenAICompatibleModel

model = OpenAICompatibleModel.from_env()
reply = model.complete(
    [Message(role="user", content="Explain what a registered tool does.")],
    tools=[],
)
print(reply.content)
```

Construct a connector directly to choose the timeout or a local endpoint.

```python
model = OpenAICompatibleModel(
    model="your-local-model-id",
    base_url="http://localhost:8000/v1",
    timeout=120,
)
```

Creating a connector does not make a request. Calling `complete` sends the supplied conversation and tool definitions to the configured endpoint. Model identifiers and support for function tools depend on the provider.

## Tool messages

The connector serializes assistant function calls with `id`, `type`, `function.name`, and JSON-encoded `function.arguments`. Tool results use the `tool` role and preserve `tool_call_id`, so the next model turn can associate a result with its request. Empty tool lists are omitted from requests. This follows the [official OpenAI Chat Completions request format](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

Model-provided arguments must decode to a JSON object before they become `ToolCall.arguments`. The runtime then validates those arguments against the registered tool schema. Text responses and function tools are supported. Streaming, image/audio content, and provider-specific tool types require a separate connector.

Compatible services must return a `finish_reason` of `stop` for a complete text
response, or `tool_calls` for a complete function-call response. Truncated,
filtered, missing, or inconsistent completion reasons raise `ModelError`.
Such responses cannot be sealed or handed off, and their tool requests are
not executed.

## Failure handling and custom connectors

Network errors, HTTP failures, and malformed responses raise `ModelError`. Error messages include a short description and an HTTP status when available. They exclude authorization headers and response bodies. The connector makes one attempt per `complete` call. Set a timeout appropriate for the provider and handle retries in the application, taking account of tools that may already have run.

A custom model only needs to implement the same interface.

```python
from collections.abc import Sequence
from praxis import Message, ModelReply

class MyModel:
    def complete(self, messages: Sequence[Message], tools: list[dict]) -> ModelReply:
        # Translate messages and tool definitions for your provider here.
        return ModelReply(content="Your provider's response")
```

Pass the connector to the runtime in the same way as `OpenAICompatibleModel`. See [architecture](architecture.md) for the full execution flow.
