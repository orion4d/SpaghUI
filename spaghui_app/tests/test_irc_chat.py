"""Local IRC transcripts. No DNS, credentials or public messages."""
import base64
import socket
import ssl
import time
import unittest
from unittest.mock import patch

from spaghui_app import irc_chat as irc


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.client, self.peer = socket.socketpair()
        self.peer.settimeout(4)
        self.stream = self.peer.makefile("rb")
        self.room = irc.Chat(lambda: self.client)
        self.addCleanup(self.peer.close)
        self.addCleanup(self.stream.close)
        self.addCleanup(self.client.close)
        self.addCleanup(self.room.close)
        self.owner = "a" * 32

    def request(self, action="poll", **args):
        return self.room.request({"session": self.owner, "action": action, **args})

    def receive(self):
        return self.stream.readline().decode().rstrip("\r\n")

    def reply(self, *lines):
        self.peer.sendall(("\r\n".join(lines) + "\r\n").encode())

    def wait(self, predicate):
        end = time.monotonic() + 4
        while time.monotonic() < end:
            data = self.request()
            if predicate(data):
                return data
            time.sleep(.02)
        self.fail(str(data))

    def join(self):
        self.request("connect", nick="Pixel")
        self.assertEqual(self.receive(), "NICK Pixel")
        self.assertTrue(self.receive().startswith("USER spaghui "))
        self.reply("PING :check", ":irc 001 Pixel :welcome")
        self.assertEqual(self.receive(), "PONG :check")
        self.assertEqual(self.receive(), "JOIN #spaghui")
        self.reply(":Pixel!user@host JOIN :#spaghui", ":irc 332 Pixel #spaghui :Welcome to SpaghUI",
                   ":irc 353 Pixel = #spaghui :@Pixel +Bob", ":irc 353 Pixel = #spaghui :Alice",
                   ":irc 366 Pixel #spaghui :End of /NAMES list")
        return self.wait(lambda s: len(s["members"]) == 3)

    def test_channel_members_messages_limits_and_shutdown(self):
        state = self.join()
        self.assertEqual(state["state"], "joined")
        self.assertEqual(state["members"], ["Alice", "Bob", "Pixel"])
        self.assertEqual(state["topic"], "Welcome to SpaghUI")
        self.reply(":Bob!u@host NICK :Bobby", ":Alice!u@host QUIT :bye", ":New!u@host JOIN #spaghui",
                   ":New!u@host PART #spaghui", ":Bob!u@host PRIVMSG Pixel :private",
                   ":Bob!u@host PRIVMSG #another :elsewhere", ":Bobby!u@host PRIVMSG #spaghui :\x02Salut 🌍")
        state = self.wait(lambda s: s["messages"])
        self.assertEqual(state["members"], ["Bobby", "Pixel"])
        self.assertEqual([m["text"] for m in state["messages"]], ["Salut 🌍"])
        self.assertEqual(self.request(after=1)["messages"], [])
        self.request("send", text="Hello!")
        self.assertEqual(self.receive(), "PRIVMSG #spaghui :Hello!")
        self.assertTrue(self.wait(lambda s: len(s["messages"]) == 2)["messages"][-1]["own"])
        self.request("disconnect")
        self.assertEqual(self.receive(), "QUIT :Leaving SpaghUI")
        self.assertEqual(self.request(), {"state": "offline"})

    def test_guest_authentication_never_falls_back_on_failure(self):
        self.request("connect", nick="Pixel", password="test-only")
        self.assertEqual(self.receive(), "CAP REQ :sasl")
        self.receive()
        self.receive()
        self.reply(":irc CAP Pixel ACK :sasl")
        self.assertEqual(self.receive(), "AUTHENTICATE PLAIN")
        self.reply("AUTHENTICATE +")
        self.assertEqual(base64.b64decode(self.receive().split()[1]), b"\0Pixel\0test-only")
        self.reply(":irc 904 Pixel :failed")
        state = self.wait(lambda s: s["state"] == "error")
        self.assertNotIn("test-only", str(state))
        self.assertEqual(self.room.current.password, "")
        self.assertEqual(self.receive(), "")

    def test_registered_nick(self):
        session = irc.Session(self.owner, "Pixel", "test-only")
        commands = []
        for line in (":irc CAP Pixel ACK :sasl", "AUTHENTICATE +", ":irc 903 Pixel :success",
                     ":irc 001 Pixel :Welcome"):
            session.handle(line, commands.append)
        self.assertEqual(commands[-2:], ["CAP END", "JOIN #spaghui"])

    def test_collision_does_not_retry(self):
        self.request("connect", nick="Pixel")
        self.receive()
        self.receive()
        self.reply(":irc 433 * Pixel :Nickname in use")
        self.assertIn("Nickname", self.wait(lambda s: s["state"] == "error")["error"])

    def test_input_guards_and_other_tab(self):
        for nick in ("", "user name", "bad\r\nJOIN", "a" * 17, None):
            with self.assertRaises(ValueError):
                self.request("connect", nick=nick)
        self.join()
        for text in ("hi\nJOIN #other", "hi\0", " /msg NickServ IDENTIFY anything", "🌍" * 101, ""):
            with self.assertRaises(ValueError):
                self.request("send", text=text)
        self.assertEqual(self.request(session="b" * 32), {"state": "offline"})
        self.request("disconnect", session="b" * 32)
        with self.assertRaises(ValueError):
            self.request("connect", nick="Other", session="b" * 32)
        self.request("send", text="🌍" * 100)
        with self.assertRaises(ValueError):
            self.request("send", text="too fast")
        self.reply(":op!u@host KICK #spaghui Pixel :bye")
        self.wait(lambda s: s["state"] == "error")

    def test_transport_loss_then_disconnect_cancels_retry(self):
        self.join()
        self.peer.shutdown(socket.SHUT_RDWR)
        self.wait(lambda s: s["state"] == "reconnecting")
        self.request("disconnect")
        self.assertIsNone(self.room.current)

    def test_rejoin_after_network_loss(self):
        second, peer = socket.socketpair()
        with second, peer, peer.makefile("rb") as lines, patch.object(irc, "RETRY", (0.01,)):
            peer.settimeout(4)
            self.room.dial = iter((self.client, second)).__next__
            self.join()
            self.peer.shutdown(socket.SHUT_RDWR)
            self.assertEqual(lines.readline(), b"NICK Pixel\r\n")
            self.assertTrue(lines.readline().startswith(b"USER spaghui "))
            peer.sendall(b":irc 001 Pixel :welcome\r\n")
            self.assertEqual(lines.readline(), b"JOIN #spaghui\r\n")
            peer.sendall(b":Pixel!abc@host JOIN :#spaghui\r\n")
            state = self.wait(lambda s: s["state"] == "joined")
            self.assertEqual(state["members"], ["Pixel"])
            self.assertIn("Connection lost", state["messages"][-1]["text"])
            self.request("disconnect")
            self.assertEqual(lines.readline(), b"QUIT :Leaving SpaghUI\r\n")

    def test_bounded_history_and_inactivity(self):
        self.join()
        with self.room.current.lock:
            for i in range(225):
                self.room.current.append("nick", str(i))
            self.assertEqual(len(self.room.current.messages), 200)
            self.room.current.seen -= irc.IDLE + 1
        self.assertEqual(self.receive(), "QUIT :Leaving SpaghUI")
        state = self.wait(lambda s: s["state"] == "offline")
        self.assertEqual(state["messages"], [])
        self.assertEqual(state["members"], [])
        self.assertEqual(state["topic"], "")

    def test_verified_tls_to_fixed_host(self):
        with patch.object(irc.socket, "create_connection") as dial, patch.object(irc, "https_context") as context:
            irc.connect_tls()
            dial.assert_called_once_with(("irc.libera.chat", 6697), timeout=12)
            context.return_value.wrap_socket.assert_called_once_with(
                dial.return_value.__enter__.return_value, server_hostname="irc.libera.chat")
        self.room.dial = lambda: (_ for _ in ()).throw(ssl.SSLCertVerificationError())
        self.request("connect", nick="Pixel")
        self.assertIn("TLS", self.wait(lambda s: s["state"] == "error")["error"])
