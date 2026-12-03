"""Small streaming client for the official local Ollama HTTP API."""
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def endpoint(host):
    host = host.strip().rstrip("/")
    parts = urlsplit(host)
    if parts.scheme not in {"http", "https"} or not parts.netloc or parts.username or parts.password:
        raise ValueError("Use an Ollama server URL such as http://127.0.0.1:11434.")
    return host.removesuffix("/api")


def request(host, path, data=None, *, method=None, checkpoint=lambda: None, timeout=600):
    checkpoint()
    body = None if data is None else json.dumps(data, ensure_ascii=False).encode("utf-8")
    query = Request(endpoint(host) + "/api/" + path, data=body,
                    method=method or ("GET" if body is None else "POST"),
                    headers={"Content-Type": "application/json"})
    try:
        with urlopen(query, timeout=timeout) as response:
            if data and data.get("stream"):
                text, last = [], {}
                for line in response:
                    checkpoint()
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    if value.get("error"):
                        raise ValueError(value["error"])
                    text.append(value.get("response", value.get("message", {}).get("content", "")))
                    last = value
                if text and any(text):
                    last = {**last, "response": "".join(text)}
                return last
            raw = response.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError("Ollama returned an oversized response.")
            checkpoint()
            return json.loads(raw) if raw.strip() else {"status": "success"}
    except HTTPError as exc:
        raw = exc.read(65536).decode("utf-8", errors="replace")
        try:
            message = json.loads(raw).get("error", raw)
        except ValueError:
            message = raw
        raise ValueError(f"Ollama: {message or exc.reason}") from exc
    except (URLError, TimeoutError) as exc:
        raise ValueError(f"Ollama is unavailable at {host}. Start Ollama or check the server URL. {exc}") from exc


def model_name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError("Choose an Ollama model.")
    return value.strip()
