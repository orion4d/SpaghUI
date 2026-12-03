"""Autonomous TextMakerPro canvas editor, effects, fonts and saved creations."""
from dataclasses import replace
from node_extensions import adapt_node
from .api import ROUTES
from .textmakerpro import TextMakerPro

definition = adapt_node(TextMakerPro, "TextMakerPro", "Orion4D TextMakerPro")
internal_fields = {"textmaker_file", "textmaker_config", "textmaker_image"}
NODES = {"TextMakerPro": replace(definition, preview_provider=True, fields={
    key: {**spec, "hidden": key in internal_fields} for key, spec in definition.fields.items()
})}
