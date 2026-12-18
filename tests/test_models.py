"""Connector contract tests; every HTTP request is replaced by a local mock."""

import io
import json
import os
from pathlib import Path
import tempfile
import traceback
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from praxis import Agent, RunStatus, Session, Tool, ToolRegistry
from praxis.models import ModelError, OpenAICompatibleModel
from praxis.types import Message, ToolCall


def response_body(message, usage=None, *, finish_reason="stop"):
    return io.BytesIO(
        json.dumps({
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": usage,
        }).encode()
    )


class ModelConnectorTests(unittest.TestCase):
    def test_tool_round_trip_preserves_schema_call_ids_arguments_and_usage(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "summarize_table",
                    "description": "Summarize numeric columns in a table",
                    "parameters": {
                        "type": "object",
                        "properties": {"column": {"type": "string"}},
                        "required": ["column"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
        messages = [
            Message(role="user", content="Summarize the measurements."),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id="call_previous", name="summarize_table", arguments={"column": "value"})
                ],
            ),
            Message(role="tool", content='{"mean": 3.5}', tool_call_id="call_previous"),
        ]
        assistant = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_next",
                    "type": "function",
                    "function": {"name": "summarize_table", "arguments": '{"column": "control"}'},
                }
            ],
        }
        usage = {"prompt_tokens": 16, "completion_tokens": 8, "total_tokens": 24}
        model = OpenAICompatibleModel(
            "test-model", "https://models.example/v1/", "fake-test-key", timeout=12
        )
        with patch(
            "praxis.models.urlopen",
            return_value=response_body(assistant, usage, finish_reason="tool_calls"),
        ) as send:
            reply = model.complete(messages, tools)

        send.assert_called_once()
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://models.example/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(send.call_args.kwargs["timeout"], 12)
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-test-key")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["tools"], tools)
        previous_call = payload["messages"][1]["tool_calls"][0]
        result = payload["messages"][2]
        self.assertEqual(previous_call["id"], result["tool_call_id"])
        self.assertEqual(previous_call["type"], "function")
        self.assertEqual(previous_call["function"]["name"], tools[0]["function"]["name"])
        self.assertEqual(json.loads(previous_call["function"]["arguments"]), {"column": "value"})
        self.assertEqual(result["role"], "tool")
        self.assertEqual(json.loads(result["content"]), {"mean": 3.5})
        self.assertEqual(reply.content, "")
        self.assertEqual(reply.tool_calls, [ToolCall("call_next", "summarize_table", {"column": "control"})])
        self.assertEqual(reply.usage, usage)

    def test_text_only_local_request_omits_tools_and_authorization(self):
        model = OpenAICompatibleModel("local-model", "http://localhost:8000/v1")
        with patch(
            "praxis.models.urlopen", return_value=response_body({"content": "Ready."})
        ) as send:
            reply = model.complete([Message(role="user", content="Hello")], [])
        request = send.call_args.args[0]
        self.assertNotIn("tools", json.loads(request.data))
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(reply.content, "Ready.")
        self.assertEqual(reply.tool_calls, [])
        self.assertEqual(reply.usage, {})

    def test_malformed_response_json_and_nonobject_response_are_rejected(self):
        for raw in (b"invalid-json", b"[]", b"null"):
            with self.subTest(raw=raw):
                with patch("praxis.models.urlopen", return_value=io.BytesIO(raw)):
                    with self.assertRaises(ModelError):
                        OpenAICompatibleModel("test-model").complete([], [])

    def test_tool_arguments_must_be_a_valid_json_object(self):
        for arguments in ('{"unfinished":', "[]", "null", '"text"', '{"value": NaN}'):
            assistant = {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_invalid",
                        "type": "function",
                        "function": {"name": "summarize_table", "arguments": arguments},
                    }
                ],
            }
            with self.subTest(arguments=arguments):
                with patch(
                    "praxis.models.urlopen",
                    return_value=response_body(assistant, finish_reason="tool_calls"),
                ):
                    with self.assertRaisesRegex(ModelError, "arguments"):
                        OpenAICompatibleModel("test-model").complete([], [])

    def test_incomplete_or_missing_finish_reason_is_rejected(self):
        for reason in ("length", "content_filter", "function_call", "unknown", None, [], {}):
            with self.subTest(reason=reason):
                with patch(
                    "praxis.models.urlopen",
                    return_value=response_body({"content": "Partial answer"}, finish_reason=reason),
                ):
                    with self.assertRaisesRegex(ModelError, "finish_reason"):
                        OpenAICompatibleModel("test-model").complete([], [])
        missing_reason = {"choices": [{"message": {"content": "Partial answer"}}]}
        with patch("praxis.models.urlopen", return_value=io.BytesIO(json.dumps(missing_reason).encode())):
            with self.assertRaisesRegex(ModelError, "finish_reason"):
                OpenAICompatibleModel("test-model").complete([], [])

    def test_finish_reason_must_match_tool_requests(self):
        assistant = {
            "content": None,
            "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "measure", "arguments": '{"value": 4}'},
            }],
        }
        for message, reason in ((assistant, "stop"), ({"content": "Done"}, "tool_calls")):
            with self.subTest(reason=reason):
                with patch(
                    "praxis.models.urlopen",
                    return_value=response_body(message, finish_reason=reason),
                ):
                    with self.assertRaisesRegex(ModelError, "does not match"):
                        OpenAICompatibleModel("test-model").complete([], [])

    def test_incomplete_answer_fails_checkpoint_and_cannot_be_handed_off(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "session.json"
            model = OpenAICompatibleModel("test-model")
            with patch(
                "praxis.models.urlopen",
                return_value=response_body({"content": "Partial answer"}, finish_reason="length"),
            ) as send:
                result = Agent("analyst", "measurement", model).run("Summarize", checkpoint)
            send.assert_called_once()
            self.assertEqual(result.status, RunStatus.FAILED)
            self.assertEqual(result.output, "")
            self.assertEqual(Session.load(checkpoint).status, RunStatus.FAILED)
            self.assertFalse(any(event["event"] == "sealed" for event in result.session.trace))
            with self.assertRaises(ValueError):
                result.to_envelope("reviewer")

    def test_truncated_tool_request_cannot_execute_handler(self):
        invocations = []
        tools = ToolRegistry([Tool(
            "measure", "Record a measurement",
            {"type": "object", "properties": {"value": {"type": "number"}},
             "required": ["value"]},
            lambda value: invocations.append(value),
        )])
        assistant = {
            "content": None,
            "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "measure", "arguments": '{"value": 4}'},
            }],
        }
        with patch(
            "praxis.models.urlopen",
            return_value=response_body(assistant, finish_reason="length"),
        ) as send:
            result = Agent("analyst", "measurement", OpenAICompatibleModel("test-model"),
                           tools=tools).run("Measure")
        send.assert_called_once()
        self.assertEqual(result.status, RunStatus.FAILED)
        self.assertEqual(invocations, [])
        self.assertEqual(result.session.steps, 0)
        self.assertFalse(any(row.get("kind") == "tool_result" for row in result.session.evidence))
        with self.assertRaises(ValueError):
            result.to_envelope("reviewer")

    def test_transport_errors_omit_secrets_and_provider_payloads_and_do_not_retry(self):
        secret = "fake-secret-do-not-echo"
        private_body = "private-provider-payload"
        errors = [
            HTTPError(
                "https://models.example/v1/chat/completions",
                401,
                secret,
                {"Authorization": f"Bearer {secret}"},
                io.BytesIO(private_body.encode()),
            ),
            URLError(f"{secret}: {private_body}"),
        ]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                with patch("praxis.models.urlopen", side_effect=error) as send:
                    try:
                        OpenAICompatibleModel("test-model", api_key=secret).complete([], [])
                    except ModelError as caught:
                        displayed = "".join(traceback.format_exception(type(caught), caught, caught.__traceback__))
                        self.assertNotIn(secret, displayed)
                        self.assertNotIn(private_body, displayed)
                        if isinstance(error, HTTPError):
                            self.assertIn("401", str(caught))
                            self.assertTrue(error.closed)
                    else:
                        self.fail("Expected a public ModelError")
                send.assert_called_once()

    def test_environment_configuration_uses_only_explicit_praxis_values(self):
        with patch.dict(os.environ, {"PRAXIS_MODEL": " test-model "}, clear=True):
            with patch("praxis.models.urlopen") as send:
                model = OpenAICompatibleModel.from_env()
            send.assert_not_called()
        self.assertEqual(model.model, "test-model")
        self.assertEqual(model.base_url, "https://api.openai.com/v1")
        self.assertIsNone(model.api_key)

        config = {
            "PRAXIS_MODEL": "local-model",
            "PRAXIS_BASE_URL": "http://localhost:8000/v1",
            "PRAXIS_API_KEY": "fake-config-key",
            "OPENAI_API_KEY": "unrelated-fake-key",
        }
        with patch.dict(os.environ, config, clear=True):
            model = OpenAICompatibleModel.from_env()
        self.assertEqual(model.model, "local-model")
        self.assertEqual(model.base_url, config["PRAXIS_BASE_URL"])
        self.assertEqual(model.api_key, config["PRAXIS_API_KEY"])

    def test_environment_requires_an_explicit_model_identifier(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "PRAXIS_MODEL"):
                OpenAICompatibleModel.from_env()


if __name__ == "__main__":
    unittest.main()
