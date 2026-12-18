"""Integration checks for the repository knowledge pack and command line."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from praxis import MemoryStore, ModelReply, ToolCall, ToolError
from praxis.cli import main
from praxis.domains import DOMAINS
from praxis.numeric import numeric_tools


PACK = Path(__file__).resolve().parents[1] / "knowledge"


class KnowledgeTests(unittest.TestCase):
    def test_each_domain_has_four_searchable_record_kinds(self):
        memory = MemoryStore.from_directory(PACK)
        self.assertEqual(len(memory.common_rules), 2)
        self.assertEqual({r.domain for r in memory.records}, set(DOMAINS) | {"_common"})
        self.assertEqual(len(memory.records), 54)
        for domain in DOMAINS:
            with self.subTest(domain=domain):
                rows = [row for row in memory.records if row.domain == domain]
                self.assertEqual({row.kind for row in rows}, {"case", "negative", "rule", "skill"})
                for row in rows:
                    hits = memory.search(row.title, domain=domain)
                    self.assertIn(row.id, {hit.record.id for hit in hits})
                    self.assertTrue(all(hit.record.domain == domain for hit in hits))

    def test_files_use_their_declared_domain(self):
        for domain in (*DOMAINS, "_common"):
            rows = json.loads((PACK / f"{domain}.json").read_text(encoding="utf-8"))
            self.assertTrue(all(row["domain"] == domain for row in rows))

    def test_common_words_do_not_match_unrelated_questions(self):
        memory = MemoryStore.from_directory(PACK)
        for question in ("What is the capital of Mongolia?", "How many lunar eclipses are there in 2026?"):
            self.assertEqual(memory.search(question, domain="omics"), [])
        self.assertTrue(memory.search("What is the sample count?", domain="omics"))

    def test_empty_measurements_are_distinct_from_zero(self):
        tools = numeric_tools()
        with self.assertRaises(ToolError):
            tools.execute("summarize_numbers", {"values": []})
        self.assertEqual(tools.execute("summarize_numbers", {"values": [0]})["mean"], 0)


class CommandTests(unittest.TestCase):
    def invoke(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["praxis", *args]), redirect_stdout(out), redirect_stderr(err):
            status = main()
        return status, out.getvalue(), err.getvalue()

    @patch("praxis.cli.OpenAICompatibleModel.from_env")
    def test_run_and_inspect_actual_tool_output(self, connector):
        model = connector.return_value
        model.complete.side_effect = [
            ModelReply(tool_calls=[ToolCall("example", "summarize_numbers", {"values": [2, 4, 9]})]),
            ModelReply(content="Unverified narrative"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "state.json")
            code, out, err = self.invoke("run", "Summarize numeric measurements 2, 4, 9",
                                         "--memory", str(PACK), "--domain", "omics",
                                         "--require-tool", "summarize_numbers", "--checkpoint", path)
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["result"]["mean"], 5)
            self.assertEqual(model.complete.call_args_list[0].args[1][0]["function"]["name"],
                             "summarize_numbers")
            code, out, err = self.invoke("inspect", path)
            self.assertEqual((code, err), (0, ""))
            summary = json.loads(out)
            self.assertEqual(summary["tool_calls"], ["example"])
            self.assertIn("numeric-summary", summary["retrieval"]["record_ids"])
            self.assertEqual(len(summary["retrieval"]["common_ids"]), 2)

    @patch("praxis.cli.OpenAICompatibleModel.from_env")
    def test_domain_rejection_happens_before_model_setup(self, connector):
        code, out, err = self.invoke("run", "summary", "--domain", "cell",
                                     "--require-tool", "summarize_numbers")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("not available in this domain", err)
        connector.assert_not_called()

    @patch("praxis.cli.OpenAICompatibleModel.from_env")
    def test_reference_only_mode_does_not_register_a_skill(self, connector):
        connector.return_value.complete.return_value = ModelReply(content="Here is a description.")
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self.invoke("run", "Summarize numeric measurements", "--memory", str(PACK),
                                         "--checkpoint", str(Path(tmp) / "state.json"))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("description", out)
        self.assertEqual(connector.return_value.complete.call_args.args[1], [])

    @patch("praxis.cli.OpenAICompatibleModel.from_env")
    def test_missing_tool_evidence_has_nonzero_exit_status(self, connector):
        connector.return_value.complete.return_value = ModelReply(content="Mean is 42.")
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self.invoke("run", "Compute mean", "--require-tool", "summarize_numbers",
                                         "--checkpoint", str(Path(tmp) / "state.json"))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("Missing successful result", err)
        self.assertNotIn("42", err)
