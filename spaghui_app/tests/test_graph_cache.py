'''Regression tests for downstream caching across independent graph branches.'''
from collections import OrderedDict
import unittest
from unittest.mock import patch

import spaghui_app
import server
from utility_fields import utility


def node(key, kind, inputs=None, **params):
    return {"id": key, "type": kind, "inputs": inputs or {}, "params": params, "x": 0, "y": 0}


class GraphCacheTests(unittest.TestCase):
    def setUp(self):
        cache = patch.multiple(server, CACHE=OrderedDict(), CACHE_BYTES=0)
        cache.start()
        self.addCleanup(cache.stop)

    def test_independent_switches_in_both_orders_and_alone(self):
        graph = {"version": 1, "nodes": [node("unused", "source", asset=None)]}
        for key, word in (("a", "chat"), ("b", "maison")):
            graph["nodes"].extend([
                node("text_" + key, "text", value=word),
                node("switch_" + key, "boolean_switch",
                     {"road_a": "text_" + key, "road_b": "unused"}, toggle=False),
                node(key, "text_length", {"text": {"node": "switch_" + key, "port": "out_value"}}),
            ])
        expected = {"a": 4, "b": 6}
        for targets in (["a", "b"], ["b", "a"], ["a"], ["b"]):
            with self.subTest(targets=targets):
                values, steps = server.evaluate(graph, targets, multiple=True)
                self.assertEqual(values, {key: expected[key] for key in targets})
                self.assertNotIn("unused", [step["id"] for step in steps])

    def test_volatile_sources_are_distinct_but_fan_out_reuses_the_result(self):
        words = iter(("chat", "maison"))
        source = utility("Next word", "Values", lambda: next(words),
                         outputs=(("out", "Word", "text"),), volatile=True)
        graph = {"version": 1, "nodes": [
            node("first", "next_word"), node("second", "next_word"),
            node("a", "text_length", {"text": "first"}),
            node("b", "text_length", {"text": "second"}),
            node("copy", "text_length", {"text": "first"}),
        ]}
        with patch.dict(server.CATALOG, next_word=source):
            values, steps = server.evaluate(graph, ["a", "b", "copy"], multiple=True)
        self.assertEqual(values, {"a": 4, "b": 6, "copy": 4})
        self.assertTrue(next(step["cached"] for step in steps if step["id"] == "copy"))

    def test_static_results_stay_cached_between_runs(self):
        graph = {"version": 1, "nodes": [
            node("word", "text", value="chat"),
            node("length", "text_length", {"text": "word"}),
        ]}
        server.evaluate(graph, "length")
        value, steps = server.evaluate(graph, "length")
        self.assertEqual(value, 4)
        self.assertTrue(next(step["cached"] for step in steps if step["id"] == "length"))
