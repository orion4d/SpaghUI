"""Ollama Generate regression cases without a running model server."""
import io
import json
import unittest
from unittest.mock import patch

import spaghui_app
from nodes.ollama_models import NODES


class OllamaGenerateTests(unittest.TestCase):
    def generate(self, chunks, **params):
        body = b"".join(json.dumps(chunk).encode() + b"\n" for chunk in chunks)
        with patch("nodes.ollama_models.client.urlopen", return_value=io.BytesIO(body)) as send:
            result = NODES["ollama_generate"].process(
                {"model": "qwen3-vl:8b", **params}, None, "Describe", None, None, None,
                checkpoint=lambda: None)
        return json.loads(send.call_args.args[0].data), result

    def test_existing_qwen_workflows_and_stream(self):
        chunks = [{"message": {"thinking": "ignored"}}, {"message": {"content": "Été"}},
                  {"message": {"content": " en ville"}}, {"message": {"content": ""}, "done": True}]
        for model in ("qwen3-vl:8b", "qwen3-vl:4b", "library/Qwen3-VL"):
            payload, result = self.generate(chunks, model=model)
            self.assertIs(payload["think"], False)
            self.assertEqual(result["out"], "Été en ville")
            self.assertNotIn("ignored", result["metadata"])

    def test_model_defaults_and_overrides(self):
        chunks = [{"message": {"content": "OK"}, "done": True}]
        self.assertNotIn("think", self.generate(chunks, model="other")[0])
        self.assertIs(self.generate(chunks, thinking="on")[0]["think"], True)
        self.assertIs(self.generate(chunks, model="other", thinking="off")[0]["think"], False)

    def test_no_final_content_is_a_failed_run(self):
        with self.assertRaisesRegex(ValueError, "token limit"):
            self.generate([{"message": {"thinking": "ignored"}},
                           {"message": {"content": ""}, "done": True, "done_reason": "length"}])
        with self.assertRaisesRegex(ValueError, "without returning any text"):
            self.generate([{"message": {"content": "  "}, "done": True}])
