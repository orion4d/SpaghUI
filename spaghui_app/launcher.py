"""Lightweight startup and console attachment, before loading node dependencies."""
import argparse
from datetime import datetime
import errno
import os
import json
from pathlib import Path
import sys
import subprocess
import signal
import time
import traceback
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import webbrowser

from .app_paths import PROJECT_ROOT

ERROR_LOG = PROJECT_ROOT / "data/logs/launcher-error.log"
MAX_RESPONSE = 1024 * 1024
DEFAULT_PORT = 8189
AUTO_PORT_COUNT = 32
SERVER_HINT = PROJECT_ROOT / "data/server.json"
CONSOLE_RESTART = 75
CONSOLE_RESTART_NORMAL = 76
CONSOLE_SUPERVISED = "SPAGHUI_CONSOLE_SUPERVISED"


def read_json(url, *, timeout=3):
    with urlopen(url, timeout=timeout) as response:
        raw = response.read(MAX_RESPONSE + 1)
    if len(raw) > MAX_RESPONSE:
        raise ValueError("The local server response exceeds the console limit.")
    return json.loads(raw)


def same_project_server(port):
    try:
        status = read_json(f"http://127.0.0.1:{port}/api/status")
        return (isinstance(status, dict) and status.get("editorProtocol") == 3
                and Path(status.get("projectRoot", "")).resolve() == PROJECT_ROOT.resolve())
    except (OSError, ValueError, TypeError):
        return False


def port_number(raw):
    value = int(raw)
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError("Use a port between 0 and 65535.")
    return value


def saved_server_port():
    try:
        if SERVER_HINT.stat().st_size > 1024:
            return None
        value = json.loads(SERVER_HINT.read_text(encoding="utf-8")).get("port")
        return value if type(value) is int and 0 < value <= 65535 else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def remember_server_port(port):
    temporary = SERVER_HINT.with_name(f".server-{os.getpid()}.tmp")
    try:
        SERVER_HINT.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps({"port": port}) + "\n", encoding="utf-8")
        temporary.replace(SERVER_HINT)
    except OSError as exc:
        print(f"Could not remember the server port: {exc}", file=sys.stderr, flush=True)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def candidate_ports(requested=None):
    if requested is not None:
        return [requested]
    saved = saved_server_port()
    return list(dict.fromkeys(([saved] if saved else []) +
                list(range(DEFAULT_PORT, min(DEFAULT_PORT + AUTO_PORT_COUNT, 65536)))))


def existing_server_port(requested=None):
    # The saved port is only a hint: always verify the owning project via HTTP.
    candidates = [requested] if requested is not None else [saved_server_port(), DEFAULT_PORT]
    for port in dict.fromkeys(candidates):
        if port and same_project_server(port):
            return port
    return None


def bind_server(factory, requested=None):
    """Return a newly bound server or the port of this project's existing server."""
    ports = candidate_ports(requested)
    for port in ports:
        try:
            return factory(("127.0.0.1", port)), None
        except OSError as exc:
            busy = exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) in (10048, 10013)
            if not busy:
                raise
            # A second launch may have started while this process loaded its nodes.
            if port and same_project_server(port):
                return None, port
            if requested is not None:
                raise ValueError(f"Port {port} is already in use by another application or installation. "
                                 "Omit --port for automatic selection, or choose another port.") from exc
    raise ValueError(f"No free SpaghUI port was found. Choose an available port with --port.")


def follow_server_logs(port, *, interval=1):
    print("Console connected to the existing SpaghUI server.", flush=True)
    stop_on_interrupt = os.environ.get(CONSOLE_SUPERVISED) == "1"
    if stop_on_interrupt:
        print("Ctrl+C stops the existing SpaghUI server when idle.", flush=True)
    else:
        print("Ctrl+C detaches this console; the existing server keeps running.", flush=True)
    cursor = 0
    first = True
    disconnected = False
    while True:
        try:
            while True:
                try:
                    payload = read_json(f"http://127.0.0.1:{port}/api/logs?after={cursor}", timeout=10)
                    entries = payload["entries"]
                    next_cursor = payload["cursor"]
                    if (not isinstance(entries, list) or type(next_cursor) is not int or next_cursor < 0
                            or any(not isinstance(entry, dict) or "text" not in entry for entry in entries)):
                        raise ValueError("Invalid console response.")
                    if disconnected:
                        print("Console reconnected; resuming logs.", flush=True)
                        disconnected = False
                    if first:
                        entries = entries[-20:]
                    for entry in entries:
                        print(str(entry["text"]), flush=True)
                    cursor = next_cursor
                    first = False
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    if not disconnected:
                        print(f"Console connection interrupted; retrying automatically. "
                              f"The server may still be busy. ({exc})", flush=True)
                        disconnected = True
                    # Preserve the cursor: a slow response must not close the console or replay logs.
                time.sleep(interval)
        except KeyboardInterrupt:
            if not stop_on_interrupt:
                print("\nConsole detached. The existing server was not stopped.", flush=True)
                return
            print("\nStopping SpaghUI...", flush=True)
            try:
                if not same_project_server(port):
                    raise ValueError("Cannot verify the existing server belongs to this project.")
                stop_server(port)
            except (OSError, ValueError, TypeError) as exc:
                print(f"Could not stop SpaghUI: {exc}\nConsole remains connected; retry Ctrl+C when idle.",
                      file=sys.stderr, flush=True)
            else:
                return



def stop_server(port):
    """Stop only the verified project server, then wait for its libraries to unload."""
    request = Request(f"http://127.0.0.1:{port}/api/updates/stop", data=b"{}", method="POST",
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=10) as response:
            reply = json.loads(response.read(MAX_RESPONSE))
    except HTTPError as exc:
        try:
            message = json.loads(exc.read(MAX_RESPONSE)).get("error", "Server stop refused.")
        except (ValueError, AttributeError):
            message = "This server does not support a clean stop. Close its original terminal first."
        raise ValueError(message) from exc
    pid = reply.get("pid")
    if type(pid) is not int or pid <= 0 or pid == os.getpid():
        raise ValueError("Invalid stop response.")
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if handle:
            try:
                if kernel.WaitForSingleObject(handle, 30000) != 0:
                    raise ValueError("The server has not fully exited. Wait before updating dependencies.")
            finally:
                kernel.CloseHandle(handle)
        elif ctypes.get_last_error() != 87:
            raise ValueError("Cannot verify the server has fully exited. Wait before updating dependencies.")
    else:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(.2)
        else:
            raise ValueError("The server has not fully exited. Wait before updating dependencies.")
    print("SpaghUI server stopped.", flush=True)


def run_server(arguments):
    from .server import main
    return main(arguments)


def supervise_console(arguments):
    """Keep the original terminal attached while replacing the server process."""
    arguments = list(arguments)
    environment = os.environ.copy()
    environment[CONSOLE_SUPERVISED] = "1"
    interrupted = False

    def mark_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    # The server shares this terminal and handles Ctrl+C itself. Do not let
    # subprocess.call kill it while it is handling the same console event.
    previous_handler = signal.signal(signal.SIGINT, mark_interrupt)
    try:
        while not interrupted:
            command = [sys.executable, "-X", "utf8", "-X", "faulthandler", "-u", "-B",
                       str(PROJECT_ROOT / "app.py"), *arguments]
            status = subprocess.call(command, cwd=PROJECT_ROOT, env=environment)
            if interrupted:
                # Never start a replacement when the operator interrupted the console.
                return 0 if status in (0, CONSOLE_RESTART, CONSOLE_RESTART_NORMAL, 130, -signal.SIGINT, 0xC000013A, -1073741510) else status
            if status not in (CONSOLE_RESTART, CONSOLE_RESTART_NORMAL):
                return status
            if status == CONSOLE_RESTART_NORMAL:
                environment.pop("SPAGHUI_SAFE_MODE", None)
                arguments = [arg for arg in arguments if arg != "--safe-mode"]
            # Reuse the port that the previous server actually bound, including --port 0.
            port = saved_server_port()
            if port is not None:
                retained = []
                skip_value = False
                for arg in arguments:
                    if skip_value:
                        skip_value = False
                        continue
                    if arg == "--port":
                        skip_value = True
                    elif not arg.startswith("--port="):
                        retained.append(arg)
                arguments = [*retained, "--port", str(port)]
            if "--no-browser" not in arguments:
                arguments.append("--no-browser")
            print(f"{datetime.now():%H:%M:%S} [INFO] Restarting SpaghUI in the same console…", flush=True)
        return 0
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--mcp" in arguments:
        arguments.remove("--mcp")
        try:
            from .mcp_server import main as run_mcp
        except ModuleNotFoundError as exc:
            if exc.name not in {"mcp", "mcp_types"}:
                raise
            print("The MCP SDK is missing. Run installer_windows.bat to install requirements.txt.", file=sys.stderr)
            return 1
        return run_mcp(arguments)
    if "--supervise-console" in arguments:
        arguments.remove("--supervise-console")
        return supervise_console(arguments)
    # Unknown options (including --help) belong to the server's full parser.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--port", type=port_number)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--console", action="store_true")
    parser.add_argument("--stop-server", action="store_true")
    parser.add_argument("--safe-mode", action="store_true")
    try:
        options, unknown = parser.parse_known_args(arguments)
        running = existing_server_port(options.port) if not unknown else None
        if options.stop_server and not unknown:
            if running is None:
                print("No SpaghUI server is running for this project.", flush=True)
            else:
                stop_server(running)
            return 0
        if running is not None:
            if options.safe_mode:
                print("Stop the running SpaghUI server before launching with --safe-mode.", file=sys.stderr, flush=True)
                return 1
            remember_server_port(running)
            address = f"http://127.0.0.1:{running}"
            print(f"SpaghUI is already running · {address} · Reusing the existing server", flush=True)
            if not options.no_browser:
                webbrowser.open(address)
            if options.console:
                follow_server_logs(running)
            return 0
        # Complete pending pip changes before importing nodes or CUDA DLLs.
        if (PROJECT_ROOT / "data/updates/pending.json").is_file():
            if existing_server_port() is not None:
                raise ValueError("Use Settings > Updates > Restart in the running installation to complete its update.")
            from .updates import complete_pending
            complete_pending(PROJECT_ROOT)
        # Set the emergency flag BEFORE importing server (which loads custom nodes).
        if options.safe_mode:
            os.environ["SPAGHUI_SAFE_MODE"] = "1"
        # The server still handles a simultaneous-launch race at bind time.
        return run_server(arguments)
    except Exception:
        try:
            ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
            ERROR_LOG.write_text(datetime.now().isoformat(timespec="seconds") + "\n" + traceback.format_exc(),
                                 encoding="utf-8")
            print(f"Startup error saved to {ERROR_LOG}", file=sys.stderr, flush=True)
        except OSError:
            pass
        raise
