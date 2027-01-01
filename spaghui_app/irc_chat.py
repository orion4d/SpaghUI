"""Single-room IRC client for SpaghUI. No network activity until an explicit join."""
import base64
from collections import deque
from contextlib import closing
import re
import socket
import ssl
import threading
import time

from spaghui_app.https_client import https_context


HOST = "irc.libera.chat"
CHANNEL = "#spaghui"
NICK = re.compile(r"[A-Za-z_\[\]\\^{}|~\x60][A-Za-z0-9_\[\]\\^{}|~\x60-]{0,15}")
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
MAX_MESSAGE = 400  # Allow space for the IRC prefix when the server relays a line.
IDLE = 180
RETRY = (5, 15, 45)


def connect_tls():
    context = https_context()
    with socket.create_connection((HOST, 6697), timeout=12) as sock:
        return context.wrap_socket(sock, server_hostname=HOST)


def nick_key(nick):
    return nick.lower().translate(str.maketrans("[]\\^", "{}|~"))


def clean(text):
    return CONTROL.sub("", re.sub(r"\x03(?:\d{1,2}(?:,\d{1,2})?)?", "", text))


def parse(line):
    if line.startswith("@"):
        line = line.partition(" ")[2]
    prefix = ""
    if line.startswith(":"):
        prefix, _, line = line[1:].partition(" ")
    head, sep, tail = line.partition(" :")
    fields = head.split()
    if not fields:
        return "", "", []
    return prefix.partition("!")[0], fields[0].upper(), fields[1:] + ([tail] if sep else [])


class Refused(Exception):
    """Stop reconnection and show a local explanation without leaking server data."""


class Session:
    def __init__(self, owner, nick, password):
        self.owner = owner
        self.nick = nick
        self.password = password
        self.state = "connecting"
        self.error = ""
        self.topic = ""
        self.users = {}
        self.messages = deque(maxlen=200)
        self.sequence = 0
        self.pending = None
        self.last_send = -1
        self.seen = time.monotonic()
        self.auth = "request" if password else "done"
        self.stop = threading.Event()
        self.lock = threading.Lock()

    def snapshot(self, after):
        # Caller holds the session lock.
        self.seen = time.monotonic()
        return dict(state=self.state, nick=self.nick, error=self.error, topic=self.topic,
                    members=sorted(self.users.values(), key=str.lower),
                    messages=[m for m in self.messages if m["id"] > after])

    def send(self, text):
        if self.state != "joined":
            raise ValueError("Join #spaghui before sending a message.")
        if not isinstance(text, str) or not text.strip() or CONTROL.search(text) or text.lstrip().startswith("/"):
            raise ValueError("Enter one line of text. IRC commands are disabled.")
        if len(text.encode("utf-8")) > MAX_MESSAGE:
            raise ValueError("Message exceeds 400 UTF-8 bytes.")
        now = time.monotonic()
        if self.pending is not None or now - self.last_send < 1:
            raise ValueError("Please wait a second before sending another message.")
        self.pending = text.strip()
        self.last_send = now

    def append(self, sender, text, *, own=False):
        self.sequence += 1
        self.messages.append(dict(id=self.sequence, nick=sender, text=clean(text), own=own,
                                  time=int(time.time() * 1000)))

    def handle(self, line, write):
        """Process a complete line with the session lock held."""
        sender, cmd, args = parse(line)
        if not args:
            return
        tail = args[-1]
        if cmd == "PING":
            write("PONG :" + tail)
        elif cmd == "CAP" and self.auth == "request":
            if len(args) < 3 or args[1] != "ACK" or "sasl" not in tail.split():
                raise Refused("Libera.Chat did not accept SASL authentication.")
            self.auth = "challenge"
            write("AUTHENTICATE PLAIN")
        elif cmd == "AUTHENTICATE" and self.auth == "challenge" and tail == "+":
            self.auth = "result"
            payload = f"\0{self.nick}\0{self.password}".encode()
            write("AUTHENTICATE " + base64.b64encode(payload).decode("ascii"))
        elif cmd == "903" and self.auth == "result":
            self.auth = "done"
            write("CAP END")
        elif cmd in {"902", "904", "905", "906", "907"}:
            raise Refused("IRC login failed. Check your registered nickname and password.")
        elif cmd in {"432", "433", "436", "437"}:
            raise Refused("Nickname unavailable. Choose another or close your other IRC client.")
        elif cmd in {"403", "405", "471", "473", "474", "475", "476", "477", "489"}:
            raise Refused("Cannot join #spaghui. Check channel restrictions or sign in.")
        elif cmd in {"464", "465", "ERROR"}:
            raise Refused("Libera.Chat closed the connection. You may need a registered account.")
        elif cmd == "001":
            if self.auth != "done":
                raise Refused("Login was not confirmed. No channel was joined.")
            self.nick = args[0]
            write("JOIN " + CHANNEL)
        elif cmd == "404":
            self.append("", "Libera.Chat rejected your message. Check the channel rules.")
        elif cmd in {"332", "TOPIC"} and len(args) >= 2 and args[-2].lower() == CHANNEL:
            self.topic = clean(tail)
        elif cmd == "353" and len(args) >= 3 and args[-2].lower() == CHANNEL:
            for entry in tail.split():
                name = entry.lstrip("~&@%+").partition("!")[0]
                if name:
                    self.users[nick_key(name)] = name
        elif cmd == "JOIN" and args[0].lower() == CHANNEL:
            self.users[nick_key(sender)] = sender
            if nick_key(sender) == nick_key(self.nick):
                self.state = "joined"
                self.error = ""
        elif cmd == "QUIT" or (cmd in {"PART", "KICK"} and args[0].lower() == CHANNEL):
            name = args[1] if cmd == "KICK" and len(args) > 1 else sender
            self.users.pop(nick_key(name), None)
            if nick_key(name) == nick_key(self.nick):
                raise Refused("You left #spaghui or were removed from the channel.")
        elif cmd == "NICK":
            if nick_key(sender) == nick_key(self.nick):
                self.nick = tail
            if self.users.pop(nick_key(sender), None):
                self.users[nick_key(tail)] = tail
        elif cmd == "PRIVMSG" and len(args) == 2 and args[0].lower() == CHANNEL:
            if tail.startswith("\x01ACTION "):
                tail = "* " + tail[8:].rstrip("\x01")
            elif tail.startswith("\x01"):
                return
            self.append(sender, tail)

    def serve(self, sock):
        def write(line):
            if any(c in line for c in "\r\n\0"):
                raise Refused("Invalid IRC line.")
            sock.sendall((line + "\r\n").encode())

        sock.settimeout(0.5)
        self.auth = "request" if self.password else "done"
        if self.password:
            write("CAP REQ :sasl")
        write("NICK " + self.nick)
        write("USER spaghui 0 * :SpaghUI")
        buffer = b""
        started = last_read = time.monotonic()
        pinged = False
        while not self.stop.is_set():
            now = time.monotonic()
            with self.lock:
                if now - self.seen > IDLE:
                    self.stop.set()
                    break
                if self.state != "joined" and now - started > 45:
                    raise Refused("IRC connection timed out. Check access to port 6697.")
                if self.pending:
                    text, self.pending = self.pending, None
                    write(f"PRIVMSG {CHANNEL} :{text}")
                    self.append(self.nick, text, own=True)
            if now - last_read > 150:
                raise TimeoutError
            if now - last_read > 90 and not pinged:
                write("PING :spaghui")
                pinged = True
            try:
                chunk = sock.recv(8192)
            except socket.timeout:
                continue
            if not chunk:
                raise ConnectionError
            last_read, pinged = time.monotonic(), False
            buffer += chunk
            while b"\n" in buffer:
                raw, _, buffer = buffer.partition(b"\n")
                with self.lock:
                    self.handle(raw.rstrip(b"\r").decode("utf-8", "replace"), write)
            if len(buffer) > 8192:
                raise Refused("Unexpected response from Libera.Chat.")
        write("QUIT :Leaving SpaghUI")

    def run(self, dial):
        attempt = 0
        error = "Could not reach Libera.Chat. Check your connection and TLS port 6697."
        try:
            while not self.stop.is_set():
                try:
                    started = time.monotonic()
                    with closing(dial()) as sock:
                        if not self.stop.is_set():
                            self.serve(sock)
                    return
                except Refused as exc:
                    error = str(exc)
                    return
                except ssl.SSLError:
                    error = "TLS verification failed. Check the system clock and certificates."
                    return
                except OSError:
                    with self.lock:
                        if self.state == "joined" and time.monotonic() - started > 60:
                            attempt = 0
                        elif self.state not in {"joined", "reconnecting"}:
                            return
                        if attempt >= len(RETRY):
                            return
                        self.pending = None
                        self.users.clear()
                        self.topic = ""
                        if self.state == "joined":
                            self.append("", "Connection lost. Reconnecting… Check your last message before resending.")
                        self.state = "reconnecting"
                    self.stop.wait(RETRY[attempt])
                    attempt += 1
        finally:
            with self.lock:
                self.password = ""
                self.pending = None
                self.topic = ""
                self.messages.clear()
                self.users.clear()
                self.state = "offline" if self.stop.is_set() else "error"
                self.error = "" if self.stop.is_set() else error


class Chat:
    """One explicit, tab-owned session per local SpaghUI server."""

    def __init__(self, dial=connect_tls):
        self.dial = dial
        self.lock = threading.Lock()
        self.current = None

    def close(self):
        with self.lock:
            if self.current:
                self.current.stop.set()
                self.current = None

    def request(self, data):
        if not isinstance(data, dict):
            raise ValueError("Invalid chat request.")
        owner, action = data.get("session"), data.get("action")
        after = data.get("after", 0)
        if not isinstance(owner, str) or not re.fullmatch(r"[a-f0-9]{32}", owner):
            raise ValueError("Invalid chat session.")
        if type(after) is not int or after < 0:
            raise ValueError("Invalid chat cursor.")
        with self.lock:
            room = self.current
            if action == "connect":
                if room and room.state not in {"offline", "error"}:
                    raise ValueError("Chat is already active. Disconnect in the other tab first.")
                nick, password = data.get("nick"), data.get("password", "")
                if not isinstance(nick, str) or not NICK.fullmatch(nick):
                    raise ValueError("Choose an IRC nickname of 1–16 characters, starting with a letter.")
                if not isinstance(password, str) or CONTROL.search(password) or len(password.encode()) > 256:
                    raise ValueError("Invalid IRC password.")
                room = self.current = Session(owner, nick, password)
                with room.lock:
                    threading.Thread(target=room.run, args=(self.dial,), name="SpaghUI IRC", daemon=True).start()
                    return room.snapshot(0)
            if not room or room.owner != owner:
                if action == "send":
                    raise ValueError("Your chat session has ended.")
                return {"state": "offline"}
            if action == "disconnect":
                room.stop.set()
                self.current = None
                return {"state": "offline"}
            with room.lock:
                if action == "send":
                    room.send(data.get("text"))
                elif action != "poll":
                    raise ValueError("Invalid chat action.")
                return room.snapshot(after)
