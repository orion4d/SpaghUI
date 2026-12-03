# Ollama nodes for SpaghUI

Self-contained pack. Move this directory outside nodes and restart to disable it.

Includes model listing (installed/running), details, load/unload, registry pull,
copy, delete and text/vision generation. Uses the official Ollama HTTP API;
no extra Python package is required. The default server is http://127.0.0.1:11434.
Select a model in the local dropdown or type a name for a model to download.

Management actions run only when explicitly targeted or needed downstream.
Delete requires the Confirm delete checkbox. Pull reads streamed download status and honors
SpaghUI cancellation between messages. Generate accepts an optional image for
models that support vision. Use Show Text to view text/JSON outputs.

API: https://docs.ollama.com/api/introduction
