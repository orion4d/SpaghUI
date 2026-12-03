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


def generate(host, model, prompt, system, seed, temperature, keep_alive, image, *, checkpoint):
    message = {"role": "user", "content": prompt}
    if image is not None:
        output = io.BytesIO()
        image.convert("RGB").save(output, format="PNG")
        message["images"] = [base64.b64encode(output.getvalue()).decode("ascii")]
    messages = ([{"role": "system", "content": system}] if system.strip() else []) + [message]
    result = request(host, "chat", {"model": model_name(model), "messages": messages,
                                   "options": {"seed": seed, "temperature": temperature},
                                   "keep_alive": keep_alive, "stream": True}, checkpoint=checkpoint)
    return result.get("response", result.get("message", {}).get("content", "")), packed(result)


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
    ), (("out", "Text", "text"), ("metadata", "Response JSON", "text"))),
}


@ROUTES.post("/api/ollama-models/list")
async def listing(req):
    body = await req.json()
    return web.json_response(request(body.get("host", "http://127.0.0.1:11434"), "tags", timeout=10))
