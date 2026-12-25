"use strict";

const nodeMime = "application/x-orion4d-node";
let assetDropTarget = null;

function highlightDrop(target, catalogDrop = false) {
  board.classList.toggle("drop-ready", catalogDrop);
  if (target !== assetDropTarget) {
    assetDropTarget?.classList.remove("drop-target");
    target?.classList.add("drop-target");
    assetDropTarget = target;
  }
}

function initializeCanvasDrop() {
  board.addEventListener("dragover", event => {
    const types = event.dataTransfer.types;
    const asset = types.includes("Files") ? event.target.closest('.node[data-editor="asset"]') : null;
    const catalogDrop = types.includes(nodeMime) || types.includes(workflowMime);
    highlightDrop(asset, catalogDrop || !asset && types.includes("Files"));
    if (types.includes("Files") || catalogDrop) {
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
    }
  });

  board.addEventListener("dragleave", event => {
    if (!board.contains(event.relatedTarget)) highlightDrop(null);
  });

  board.addEventListener("drop", event => {
    highlightDrop(null);
    const transfer = event.dataTransfer;
    if (transfer.types.includes(workflowMime)) {
      event.preventDefault();
      const workflow = draggedWorkflow(transfer);
      if (workflow) openSavedWorkflow(workflow.name, workflow.folder, true);
      return;
    }
    if (transfer.types.includes(nodeMime)) {
      event.preventDefault();
      const type = transfer.getData(nodeMime);
      if (Object.hasOwn(definitions, type)) addNode(type, position(event.clientX, event.clientY));
      return;
    }
    if (!transfer.types.includes("Files")) return;
    event.preventDefault();
    if (transfer.files.length !== 1) {
      notice("Drop one file at a time.", true);
      return;
    }
    const file = transfer.files[0];
    if (/\.json$/i.test(file.name) || file.type === "application/json") {
      openWorkflowFile(file, true).catch(error => notice(error.message, true));
      return;
    }
    const target = event.target.closest('.node[data-editor="asset"]');
    if (!target) {
      if (workflowImageFile(file)) openWorkflowImage(file, true).catch(error => notice(error.message, true));
      else notice("Drop the image onto a Load Image node.", true);
      return;
    }
    const node = nodeById(target.dataset.id);
    select(node.id);
    importImage(node, file);
  });

  // Keep a misplaced file drop from replacing the editor with the file.
  document.addEventListener("dragover", event => {
    if (!event.defaultPrevented && event.dataTransfer.types.includes("Files")) {
      event.preventDefault();
      event.dataTransfer.dropEffect = "none";
    }
  });
  document.addEventListener("drop", event => {
    if (event.dataTransfer.types.includes("Files")) event.preventDefault();
  });
}
