"""Collect previews and publish the files produced by a single workflow run."""
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

import preview_cache
from graph_values import Series
from media_files import commit as commit_exports, exports
from spaghui_app.run_results import result_payload
from studio_log import log


class RunOutputs:
    def __init__(self, run, indexed, workflow, *, destination, all_outputs, preview, image_workflow):
        self.run = run
        self.indexed = indexed
        self.workflow = workflow
        self.destination = destination
        self.all_outputs = all_outputs
        self.preview = preview
        self.image_workflow = image_workflow
        self.results = {}
        self.saved = []
        self.clipboard_value = None
        self.writers = {}
        self.replace = set()
        self.image_names = {}

    @contextmanager
    def staging(self, tmp_dir):
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="run-", dir=tmp_dir) as directory:
            self.directory = Path(directory)
            with exports(self.directory, destination=self.destination if self.all_outputs else None,
                         replace=self.replace, workflow=self.image_workflow, image_names=self.image_names):
                yield

    def _commit(self):
        published = commit_exports(self.directory, self.destination, self.replace, image_names=self.image_names)
        self.saved.extend(published.values())
        return published

    def _remap(self, published, targets):
        """Reflect filenames assigned during publication, including collision suffixes."""
        for target in targets:
            kind, body, _ = self.results[target]
            if kind.startswith("application/json"):
                value = json.loads(body).get("value")
                if isinstance(value, str) and value in published:
                    self.results[target] = result_payload(published[value], True)

    def _batch_preview(self, target, value, lengths):
        if isinstance(value, Series) and value.length == 0:
            preview_cache.clear(preview_cache.namespace(self.workflow), target)
            return preview_cache.BatchPreview(None, 0)
        if lengths[target] > 1 and isinstance(value, Image.Image):
            if target not in self.writers:
                self.writers[target] = preview_cache.BatchWriter(
                    preview_cache.namespace(self.workflow), target, lengths[target])
            return self.writers[target].append(value, self.image_workflow())
        return value

    def receive_item(self, values, index, lengths):
        previews = {}
        for target, value in values.items():
            node = self.indexed[target]
            editor = node["_definition"].editor
            if editor == "preview":
                value = self._batch_preview(target, value, lengths)
            if node["type"] == "copy_to_clipboard":
                if isinstance(value, Series):
                    value = value.item(value.length - 1) if value.length else None
                self.clipboard_value = value
            result = result_payload(value, self.preview, comparison_files=True, workflow=self.image_workflow())
            self.results[target] = result
            if editor in {"preview", "image-compare"}:
                previews[target] = result
            self.run.complete_node(target)
        if self.all_outputs:
            # Each completed image is durable before the next image starts.
            with self.run.condition:
                self.run.checkpoint()
                published = self._commit()
                self.run.publish_files(published.values())
            for file in published.values():
                log.info("Job %s saved · %s", self.run.id[:8], file)
            self._remap(published, values)
        for target, result in previews.items():
            self.run.publish_preview(target, result)

    def publish_display(self, target, value):
        # Display scalar results immediately. A series may still be computing.
        if self.indexed[target]["_definition"].editor == "display" and not isinstance(value, Series):
            self.run.publish_preview(target, result_payload(value, self.preview))

    def finish(self):
        """Save any exports produced after the last batch item and copy the final clipboard value."""
        has_exports = self.all_outputs and any(path.is_file() for path in self.directory.rglob("*"))
        if not has_exports and self.clipboard_value is None:
            self.run.checkpoint()
            return
        self.run.begin_save()
        if self.clipboard_value is not None:
            from nodes.copy_to_clipboard import copy
            copy(self.clipboard_value)
        if has_exports:
            self._remap(self._commit(), self.results)
