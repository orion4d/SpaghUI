"""Exercise the server's graph contract independently of rendering or model weights."""
import unittest
from copy import deepcopy

import spaghui_app
import server


def node(key, node_type, inputs=None, **params):
    return {"id": key, "type": node_type, "inputs": inputs or {}, "params": params}


def graph(*nodes):
    return {"version": 1, "nodes": list(nodes)}


def cluster(key, inner, inputs=None):
    return {**node(key, "cluster", inputs), "graph": inner}


class WorkflowGraphTests(unittest.TestCase):
    def test_scoped_connections_and_shared_dependencies(self):
        inner = graph(node("input", "cluster_input", kind="text"),
                      node("length", "text_length", {"text": "input"}),
                      node("result", "cluster_output", {"value": "length"}, kind="number"))
        data = graph(node("word", "text", value="abc"), cluster("box", inner, {"input": "word"}),
                     node("length", "text_length", {"text": {"node": "word", "port": "out"}}))
        original = deepcopy(data)
        index = server.index_workflow(data)
        server.validate_acyclic(index)
        self.assertEqual(index["box"]["_outputs"], {"result": "box/result"})
        self.assertEqual(index["box/length"]["inputs"]["text"], {"node": "box/input", "port": "out"})
        self.assertEqual(index["box/input"]["inputs"]["value"], {"node": "word", "port": "out"})
        self.assertEqual(index["box"]["_definition"].output_types["result"], "number")
        self.assertEqual(server.planned_nodes(index, ["box", "length"], "result"), 5)
        self.assertEqual(data, original)

    def test_cycle_crossing_a_cluster_boundary(self):
        inner = graph(node("entry", "cluster_input"), node("exit", "cluster_output", {"value": "entry"}))
        box = cluster("box", inner, {"entry": {"node": "box", "port": "exit"}})
        index = server.index_workflow(graph(box))
        with self.assertRaisesRegex(ValueError, "boucle"):
            server.validate_acyclic(index)

    def test_bus_names_are_local_to_a_canvas(self):
        bus = graph(node("sender", "secret_bus_set"), node("reader", "secret_bus_get"))
        index = server.index_workflow(graph(*bus["nodes"], cluster("box", deepcopy(bus))))
        self.assertEqual(index["reader"]["inputs"]["value"], "sender")
        self.assertEqual(index["box/reader"]["inputs"]["value"], "box/sender")
        with self.assertRaisesRegex(ValueError, "more than one sender"):
            server.index_workflow(graph(*bus["nodes"], node("other", "secret_bus_set")))

    def test_bypass_region_and_muted_nodes(self):
        data = graph({**node("a", "text"), "x": 0, "y": 2},
                     {**node("b", "text"), "x": 10, "y": 2},
                     {**node("c", "text"), "x": 1, "y": 2, "mode": "mute"})
        data["groups"] = [{"x": 0, "y": 0, "width": 10, "height": 10, "bypassed": True}]
        index = server.index_workflow(data)
        self.assertEqual([index[k]["mode"] for k in "abc"], ["bypass", None, "mute"])
        self.assertEqual(server.planned_nodes(index, ["a", "b", "c"], None), 1)
        data["groups"][0]["width"] = float("nan")
        with self.assertRaisesRegex(ValueError, "frame coordinates"):
            server.index_workflow(data)

    def test_invalid_graphs_and_depth_limit(self):
        item = node("a", "text")
        for invalid in (graph(item, item), graph(node("a/b", "text")), graph(node("p", "cluster_input")),
                        graph(*(node(str(i), "text") for i in range(101)))):
            with self.subTest(count=len(invalid["nodes"])), self.assertRaises(ValueError):
                server.index_workflow(invalid)
        data = graph(item)
        for _ in range(8):
            data = graph(cluster("box", data))
        self.assertIn("box/" * 8 + "a", server.index_workflow(data))
        with self.assertRaisesRegex(ValueError, "nested cluster"):
            server.index_workflow(graph(cluster("box", data)))

    def test_unavailable_nodes_are_only_accepted_for_validation(self):
        data = graph(node("a", "offline_fixture", {"external": "b"}), node("b", "text"))
        index = server.index_workflow(data, allow_missing=True)
        server.validate_acyclic(index)
        self.assertNotIn("offline_fixture", server.CATALOG)
        with self.assertRaisesRegex(ValueError, "Node missing"):
            server.index_workflow(data)
