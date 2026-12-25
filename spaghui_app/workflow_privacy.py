"""Filter private fields in workflow copies and protect originals with unknown schemas."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from workflow_files import LOCK as WORKFLOW_LOCK, folder_path, workflow_name
from workflow_files import read as read_workflow, save_in as save_workflow


UNKNOWN_SCHEMA_MESSAGE = ("Cannot save a workflow with an unavailable node whose field schema is unknown. "
                          "Export a sanitized copy, then reopen the original after enabling the pack.")


@dataclass(frozen=True)
class WorkflowStore:
    """Bind the current workflow directory and node schemas for one operation."""

    root: Path
    descriptions: Mapping
    known_schemas: Mapping
    node_type: Callable
    validate: Callable

    def unavailable_schema_types(self, workflow):
        """Never infer a schema from an imported workflow or display-only placeholder."""
        unknown = set()
        for node in workflow["nodes"]:
            kind = self.node_type(node)
            if kind not in self.descriptions and kind not in self.known_schemas:
                unknown.add(kind)
            if kind == "cluster":
                unknown.update(self.unavailable_schema_types(node["graph"]))
        return unknown

    def public_workflow(self, workflow, seeds=None, prefix=""):
        nodes = []
        for node in workflow["nodes"]:
            kind = self.node_type(node)
            definition = self.descriptions.get(kind)
            if definition is not None:
                # Loaded editors may have additional native state (asset, engine, etc.).
                fields = definition.get("fields", {})
                params = {key: value for key, value in node.get("params", {}).items()
                          if not fields.get(key, {}).get("password")}
            else:
                fields = self.known_schemas.get(kind, {})
                params = {key: value for key, value in node.get("params", {}).items()
                          if fields.get(key) is False}
            node_id = prefix + node["id"]
            if definition is not None and seeds and node_id in seeds:
                params["seed"] = seeds[node_id]
                if kind in {"seed", "random_number"}:
                    params["seed_mode"] = "fixed"
            clean = {**node, "params": params}
            if kind == "cluster":
                clean["graph"] = self.public_workflow(node["graph"], seeds, node_id + "/")
            nodes.append(clean)
        return {**workflow, "nodes": nodes}

    def sanitized_workflow_copy(self, workflow):
        self.validate(workflow)
        return self.public_workflow(workflow)

    def save_public_workflow(self, folder, name, workflow, expected=None):
        if self.unavailable_schema_types(workflow):
            raise ValueError(UNKNOWN_SCHEMA_MESSAGE)
        # Check the on-disk original as well as the submitted graph. Removing a missing
        # node in the browser must not bypass protection of an irreplaceable original.
        with WORKFLOW_LOCK:
            directory = folder_path(self.root, folder)
            try:
                original = read_workflow(directory, workflow_name(name))["workflow"]
            except FileNotFoundError:
                pass
            else:
                self.validate(original)
                if self.unavailable_schema_types(original):
                    raise ValueError(UNKNOWN_SCHEMA_MESSAGE)
            return save_workflow(self.root, folder, name, self.public_workflow(workflow), expected)
