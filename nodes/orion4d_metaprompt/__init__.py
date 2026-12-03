"""Autonomous MetaPrompt, MetaPrompt Ollama and Image To Prompt Ollama."""
from node_extensions import adapt_node
from .api import ROUTES
from .metaprompt import PyCodeMax_MetaPrompt, prepare_prompt_queue
from .metaprompt_ollama import PyCodeMax_MetaPromptOllama
from .image_to_prompt_ollama import PyCodeMax_ImageToPromptOllama

NODES = {
    "PyCodeMax_MetaPrompt": adapt_node(PyCodeMax_MetaPrompt, "MetaPrompt", "Orion4D MetaPrompt", volatile=True, prepare_queue=prepare_prompt_queue),
    "PyCodeMax_MetaPromptOllama": adapt_node(PyCodeMax_MetaPromptOllama, "MetaPrompt Ollama", "Orion4D MetaPrompt", volatile=True, prepare_queue=prepare_prompt_queue),
    "PyCodeMax_ImageToPromptOllama": adapt_node(PyCodeMax_ImageToPromptOllama, "Image To Prompt Ollama", "Orion4D MetaPrompt", volatile=True),
}
WEB_MODULES = {
    "PyCodeMax_MetaPrompt": "metaprompt.js",
    "PyCodeMax_MetaPromptOllama": "metaprompt_ollama.js",
    "PyCodeMax_ImageToPromptOllama": "image_to_prompt_ollama.js",
}
