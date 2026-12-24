"""Independent Ollama model management and text/vision nodes."""
import base64
import io
import json

from node_extensions import Routes, web
from utility_fields import choice, flag, number, slot, text, utility
from .client import request, model_name

ROUTES = Routes()
HOST = text("host", "Ollama server", "http://127.0.0.1:11434", socket=False, maximum=4096)
MODEL = text("model", "Model", "", maximum=256)
OUTPUT = (("out", "Result", "text"),)


def packed(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def list_models(host, model, *, checkpoint):
    local = request(host, "tags", checkpoint=checkpoint)
    running = request(host, "ps", checkpoint=checkpoint)
    names = [value.get("name", value.get("model", "")) for value in local.get("models", [])]
    selected = model.strip() or (names[0] if names else "")
    return selected, packed(local), packed(running)


def info(host, model, *, checkpoint):
    return packed(request(host, "show", {"model": model_name(model)}, checkpoint=checkpoint))


def load(host, model, keep_alive, *, checkpoint):
    return packed(request(host, "generate", {"model": model_name(model), "prompt": "",
                                           "keep_alive": keep_alive, "stream": False}, checkpoint=checkpoint))


def unload(host, model, *, checkpoint):
    return packed(request(host, "generate", {"model": model_name(model), "prompt": "",
                                           "keep_alive": 0, "stream": False}, checkpoint=checkpoint))


def pull(host, model, *, checkpoint):
    return packed(request(host, "pull", {"model": model_name(model), "stream": True}, checkpoint=checkpoint))


def copy(host, model, destination, *, checkpoint):
    return packed(request(host, "copy", {"source": model_name(model), "destination": model_name(destination)},
                          checkpoint=checkpoint))


def delete(host, model, confirm, *, checkpoint):
    if not confirm:
        raise ValueError("Enable Confirm delete to remove this model from Ollama.")
    return packed(request(host, "delete", {"model": model_name(model)}, method="DELETE", checkpoint=checkpoint))


def generate(host, model, prompt, system, seed, temperature, keep_alive, image, thinking="auto", *, checkpoint):
    message = {"role": "user", "content": prompt}
    if image is not None:
        output = io.BytesIO()
        image.convert("RGB").save(output, format="PNG")
        message["images"] = [base64.b64encode(output.getvalue()).decode("ascii")]
    messages = ([{"role": "system", "content": system}] if system.strip() else []) + [message]
    model = model_name(model)
    payload = {"model": model, "messages": messages,
               "options": {"seed": seed, "temperature": temperature},
               "keep_alive": keep_alive, "stream": True}
    # Qwen3-VL may spend the entire context on thinking before emitting content.
    # Keep the server default for other models, including level-only models.
    family = model.rsplit("/", 1)[-1].partition(":")[0].lower()
    if thinking != "auto" or family == "qwen3-vl":
        payload["think"] = thinking == "on"
    result = request(host, "chat", payload, checkpoint=checkpoint)
    answer = result.get("response") or (result.get("message") or {}).get("content")
    if not isinstance(answer, str) or not answer.strip():
        reason = "Ollama reached its token limit" if result.get("done_reason") == "length" else "Ollama finished"
        raise ValueError(f"{reason} without returning any text. Try Thinking = Off, a smaller image, "
                         "a shorter prompt or a larger Ollama context.")
    return answer, packed(result)


def node(name, operation, inputs, outputs=OUTPUT, description=""):
    # Management actions execute when explicitly targeted, or used by a downstream node.
    return utility(name, "Model management", operation, (HOST, MODEL, *inputs), outputs,
                   category="Ollama", icon="◉", volatile=True, uses_checkpoint=True, description=description)


NODES = {
    "ollama_models": node("Ollama Models", list_models, (),
                         (("model", "Model", "text"), ("installed", "Installed models JSON", "text"),
                          ("running", "Running models JSON", "text"))),
    "ollama_model_info": node("Ollama Model Info", info, ()),
    "ollama_load_model": node("Ollama Load Model", load, (text("keep_alive", "Keep alive", "5m", socket=False),)),
    "ollama_unload_model": node("Ollama Unload Model", unload, ()),
    "ollama_pull_model": node("Ollama Pull Model", pull, (), description="Download a model from Ollama's registry."),
    "ollama_copy_model": node("Ollama Copy Model", copy, (text("destination", "New model name", maximum=256),)),
    "ollama_delete_model": node("Ollama Delete Model", delete,
                              (flag("confirm_delete", "Confirm delete", False, socket=False),)),
    "ollama_generate": node("Ollama Generate", generate, (
        text("prompt", "Prompt", multiline=True), text("system", "System prompt", multiline=True, socket=False),
        number("seed", "Seed", 0, minimum=0, maximum=2**53-1, step=1),
        number("temperature", "Temperature", .7, minimum=0, maximum=2, step=.05),
        text("keep_alive", "Keep alive", "5m", socket=False),
        slot("image", "Image (vision)", "image", optional=True),
        choice("thinking", "Thinking", "auto", (("auto", "Auto"), ("off", "Off"), ("on", "On"))),
    ), (("out", "Text", "text"), ("metadata", "Response JSON", "text"))),
}


@ROUTES.post("/api/ollama-models/list")
async def listing(req):
    body = await req.json()
    return web.json_response(request(body.get("host", "http://127.0.0.1:11434"), "tags", timeout=10))


@ROUTES.post("/api/ollama-models/pull")
async def download_model(req):
    from urllib.parse import urlsplit
    body = await req.json()
    if not isinstance(body, dict) or body.get("confirmed") is not True:
        raise ValueError("Confirm the Ollama download first.")
    host = body.get("host")
    if not isinstance(host, str) or urlsplit(host).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Use Ollama Pull Model for a remote Ollama server.")
    name = model_name(body.get("model"))
    result = request(host, "pull", {"model": name, "stream": True})
    if result.get("status") != "success":
        raise ValueError("Ollama did not confirm the download. Refresh the installed models.")
    return web.json_response({"model": name})
