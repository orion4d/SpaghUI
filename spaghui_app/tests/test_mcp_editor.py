"""Exercise the editor broker without running an image model or a GUI."""

from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spaghui_app.mcp_editor import EditorBridge, EditorError, PREFIX


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.enabled = True
        self.bridge = EditorBridge(lambda: self.enabled, poll_seconds=0, command_seconds=1)
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.bridge.reset)

    def poll(self, key="window", **options):
        return self.bridge.request("poll", {"editor_id": key, "focused": True, "visible": True, **options})

    def submit(self, key="window", action="list_tabs"):
        with self.bridge.changed:
            future = self.pool.submit(self.bridge.request, "command", {"editor_id": key, "action": action})
            self.assertTrue(self.bridge.changed.wait_for(lambda: self.bridge.editors[key].pending, 0.8))
            return future

    def reply(self, command, key="window", **payload):
        return self.bridge.request("reply", {"editor_id": key, "command_id": command["command_id"], **payload})

    def test_explicit_target_and_auto_selection(self):
        self.assertEqual(self.bridge.request("command", {"action": "list_editors"}), {"editors": []})
        with self.assertRaisesRegex(EditorError, "Open the SpaghUI editor"):
            self.bridge.request("command", {"action": "list_tabs"})
        self.poll("a", title="A")
        self.poll("b", title="B", visible=False, focused=False)
        listing = self.bridge.request("command", {"action": "list_editors"})
        self.assertEqual([x["title"] for x in listing["editors"]], ["A", "B"])
        with self.assertRaisesRegex(EditorError, "Multiple editors"):
            self.bridge.request("command", {"action": "list_tabs"})
        with self.assertRaisesRegex(EditorError, "no longer sharing"):
            self.bridge.request("command", {"action": "list_tabs", "editor_id": "c"})
        future = self.submit("b")
        self.assertEqual(self.poll("a"), {})
        command = self.poll("b")
        with self.assertRaises(EditorError):
            self.reply(command, "a", result={})
        self.reply(command, "b", result={"active": "second"})
        self.assertEqual(future.result(), {"active": "second"})
        self.poll("a", closed=True)
        self.bridge.poll_seconds = 0.8
        pending = self.pool.submit(self.poll, "b")
        future = self.pool.submit(self.bridge.request, "command", {"action": "list_tabs"})
        single = pending.result()
        self.assertEqual(single["command"], {"action": "list_tabs"})
        self.reply(single, "b", result={})
        self.assertEqual(future.result(), {})

    def test_dispatch_once_and_never_accept_old_replies(self):
        self.poll()
        first = self.submit(action="edit_tab")
        command = self.poll()
        self.assertEqual(command["command"]["action"], "edit_tab")
        self.assertTrue(command["expires_at"] > 0)
        self.assertEqual(self.poll(), {})
        with self.assertRaisesRegex(EditorError, "previous command"):
            self.bridge.request("command", {"action": "edit_tab"})
        with self.assertRaises(EditorError):
            self.reply(command, error="error", result={})
        self.reply(command, error="Revision changed")
        with self.assertRaisesRegex(EditorError, "Revision changed"):
            first.result()
        second = self.submit()
        next_command = self.poll()
        with self.assertRaises(EditorError):
            self.reply(command, result={"stale": True})
        self.reply(next_command, result={"live": True})
        self.assertEqual(second.result(), {"live": True})

    def test_disabled_and_closed_cancel_pending(self):
        self.poll()
        waiting = self.submit()
        self.enabled = False
        self.bridge.reset()
        with self.assertRaisesRegex(EditorError, "did not receive"):
            waiting.result()
        with self.assertRaises(EditorError) as caught:
            self.poll()
        self.assertEqual(caught.exception.status, 403)
        self.enabled = True
        self.assertEqual(self.poll(), {})
        dispatched = self.submit()
        command = self.poll()
        self.poll(closed=True)
        with self.assertRaisesRegex(EditorError, "Check the tab and queue"):
            dispatched.result()
        self.assertEqual(self.poll(), {})
        with self.assertRaises(EditorError):
            self.reply(command, result={})

    def test_expired_call_does_not_run_on_later_poll(self):
        self.poll()
        self.bridge.command_seconds = 0.01
        with self.assertRaisesRegex(EditorError, "did not receive"):
            self.bridge.request("command", {"action": "run_tab"})
        self.assertEqual(self.poll(), {})
        self.bridge.command_seconds = 1
        future = self.submit(action="run_tab")
        command = self.poll()
        self.bridge.editors["window"].pending.deadline = 0
        with self.assertRaisesRegex(EditorError, "expired"):
            self.reply(command, result={})
        self.bridge.reset()
        with self.assertRaisesRegex(EditorError, "reply lost"):
            future.result()

    def test_editor_expiry_and_limits(self):
        with patch("spaghui_app.mcp_editor.monotonic", return_value=10):
            for i in range(16):
                self.poll(str(i))
            with self.assertRaisesRegex(EditorError, "Too many"):
                self.poll("next")
        with patch("spaghui_app.mcp_editor.monotonic", return_value=19):
            self.assertEqual(self.bridge.request("command", {"action": "list_editors"}), {"editors": []})
        self.poll()
        for bad in ({"action": "anything"}, {"action": []}, {"action": "list_tabs", "editor_id": "bad/id"}):
            with self.assertRaises(EditorError):
                self.bridge.request("command", bad)
        with self.assertRaises(EditorError):
            self.poll(visible="false")

    def test_transport_boundaries(self):
        def post(route, data, *, origin=None, client="127.0.0.1", marker=True, size=None):
            body = json.dumps(data).encode()
            headers = Message()
            headers["Host"] = "127.0.0.1:8189"
            headers["Content-Type"] = "application/json"
            if origin:
                headers["Origin"] = origin
            if marker:
                headers["X-SpaghUI-Editor"] = "1"
            responses = []
            handler = SimpleNamespace(client_address=(client, 8000), headers=headers, rfile=BytesIO(body),
                                      json=lambda code, payload: responses.append((code, payload)))
            self.bridge.post(handler, PREFIX + route, size or len(body))
            return responses[0][0]

        command = {"action": "list_editors"}
        poll = {"editor_id": "a", "visible": True, "focused": False}
        origin = "http://127.0.0.1:8189"
        self.assertEqual(post("poll", poll, origin=origin), 200)
        self.assertEqual(post("poll", poll, origin="http://localhost:9000"), 403)
        self.assertEqual(post("poll", poll), 403)
        self.assertEqual(post("reply", {}, origin="null"), 403)
        self.assertEqual(post("command", command, origin=origin), 403)
        self.assertEqual(post("command", command, marker=False), 403)
        self.assertEqual(post("command", command, client="192.0.2.1"), 403)
        self.assertEqual(post("command", command, size=1 << 22), 400)
        self.assertEqual(post("command", {"value": float("nan")}), 400)
        self.assertEqual(post("command", command), 200)
        self.assertEqual(post("unknown", command), 404)
        self.enabled = False
        self.assertEqual(post("command", command), 403)


if __name__ == "__main__":
    unittest.main()
