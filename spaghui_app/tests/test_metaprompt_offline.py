"""MetaPrompt integration checks without connecting to an Ollama service."""
import json
import unittest
from unittest.mock import patch

import spaghui_app
from nodes.orion4d_metaprompt import metaprompt as plain, metaprompt_ollama as ollama


class MetaPromptTests(unittest.TestCase):
    def setUp(self):
        self.state = {"groups": [
            {"kind": "text", "text": "été", "separator": "\\n"},
            {"kind": "text", "text": "ignored", "enabled": False},
            {"lines": ["blue", "green"], "seed_mode": "increment", "seed": 0},
        ]}

    def test_queue_and_disabled_ollama_use_same_prompt(self):
        state = json.dumps(self.state)
        queued = plain.prepare_prompt_queue({"metaprompt_state_json": state})["metaprompt_state_json"]
        regular = plain.PyCodeMax_MetaPrompt()
        enhanced = ollama.PyCodeMax_MetaPromptOllama()
        with patch.object(ollama, "_ollama_request") as request:
            for data, color in ((state, "blue"), (queued, "green")):
                result = regular.process(data)
                self.assertEqual(enhanced.process(data, '{"enabled":false}'), result)
                self.assertEqual(result[0], "été\n" + color)
                self.assertEqual(json.loads(result[1]), ["été", color])
                self.assertEqual(result[2], 2)
            request.assert_not_called()

    def test_override_and_automatic_api_fallback(self):
        self.state["previewOverride"] = "night"
        with patch.object(ollama, "_ollama_request", side_effect=["", "starry sky"]) as request:
            result, metadata, count = ollama.PyCodeMax_MetaPromptOllama().process(
                json.dumps(self.state), '{"enabled":true, "model":"offline"}')
        self.assertEqual((result, count), ("starry sky", 1))
        self.assertEqual(json.loads(metadata)["source_prompt"], "night")
        self.assertEqual([call.kwargs["mode"] for call in request.call_args_list], ["chat", "generate"])

    def test_retry_unchanged_response_and_without_seed(self):
        options = {"seedMode": "fixed", "apiMode": "chat"}
        with patch.object(ollama, "_ollama_request", side_effect=["sky", "", "sky at noon"]) as request:
            result, info = ollama._ollama_generate_sync(options, "sky")
        self.assertEqual(result, "sky at noon")
        self.assertTrue(request.call_args.kwargs["retry"])
        self.assertTrue(request.call_args.kwargs["force_seed_off"])
        self.assertEqual(info["used"], "chat without seed")

    def test_empty_response_policy(self):
        options = {"apiMode": "generate", "retryIdentical": False}
        with patch.object(ollama, "_ollama_request", return_value=""):
            text, info = ollama._ollama_generate_sync(options, "sky")
            self.assertEqual(text, "sky")
            self.assertEqual(info["fallback"], "source_prompt")
            with self.assertRaisesRegex(RuntimeError, "empty response"):
                ollama._ollama_generate_sync(dict(options, fallbackOnEmpty=False), "sky")
