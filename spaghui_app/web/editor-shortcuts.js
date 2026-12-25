"use strict";

let spaceDown = false;
let pasteWithLinks = false;

const editing = target => target.closest?.("input, select, textarea, [contenteditable]:not([contenteditable=false])");

function releaseSpace() {
  spaceDown = false;
  board.classList.remove("space-pan");
}

function initializeEditorShortcuts() {
  document.addEventListener("copy", event => {
    if (!activeTab || editing(event.target) || !document.getSelection().isCollapsed) return;
    const frame = groups.find(group => group.id === selectedGroup);
    const picked = nodes.filter(node => selection.has(node.id) || (frame && groupContainsAnchor(frame, node)));
    if (!picked.length && !frame) return;
    function copyNode(node) {
      const copy = { ...node, params: publicNodeParams(node) };
      if (node.type === "cluster") copy.graph = { ...node.graph, nodes: node.graph.nodes.map(copyNode) };
      return copy;
    }
    const copies = picked.map(copyNode);
    event.preventDefault();
    event.clipboardData.setData("text/plain", JSON.stringify({
      format: "orion4d/nodes/1", tab: activeTab.clipboardId, scope: activeTab.path.join("/"),
      nodes: copies, groups: frame ? [frame] : [],
    }));
    notice(picked.length ? `Copied ${picked.length} node(s).` : "Group copied.");
  });

  document.addEventListener("paste", event => {
    if (!activeTab || editing(event.target) || saveDialog.open || drag || wireDrag) return;
    const text = event.clipboardData.getData("text/plain");
    if (!text.startsWith("{") || text.length > 512 * 1024) return;
    let data;
    try { data = JSON.parse(text); } catch { return; }
    if (data?.format !== "orion4d/nodes/1" || !Array.isArray(data.nodes) || !Array.isArray(data.groups)) return;
    event.preventDefault();
    if (nodes.length + data.nodes.length > 100 || groups.length + data.groups.length > 100) {
      notice("A workflow can contain up to 100 nodes and 100 groups.", true);
      return;
    }
    try {
      rememberMissingPorts(data);
      const restored = restoreWorkflow({
        version: 1, nodes: data.nodes.map(node => ({ ...node, inputs: {} })), groups: data.groups,
      }, activeTab.path.length);
      if (!restored.nodes.length && !restored.groups.length) return;
      const before = snapshot();
      const copies = new Map(restored.nodes.map(node => [node.id, node]));
      for (const node of restored.nodes) node.id = crypto.randomUUID();
      const retain = pasteWithLinks && data.tab === activeTab.clipboardId && (data.scope ?? "") === activeTab.path.join("/");
      for (const original of data.nodes) {
        const copy = copies.get(original.id);
        for (const [port, value] of Object.entries(original.inputs ?? {})) {
          if (!value || !nodeDefinition(copy).ports.some(([key]) => key === port)) continue;
          const reference = connection(value);
          const source = copies.get(reference.node) ?? (retain ? nodeById(reference.node) : null);
          if (!compatible(source, reference.port, copy, port)) continue;
          copy.inputs[port] = reference.port === "out" ? source.id : { node: source.id, port: reference.port };
        }
      }
      const items = [...restored.nodes, ...restored.groups];
      const left = Math.min(...items.map(item => item.x));
      const top = Math.min(...items.map(item => item.y));
      const boardRect = board.getBoundingClientRect();
      const screen = boardCursor && board.contains(document.elementFromPoint(boardCursor.x, boardCursor.y))
        ? boardCursor : { x: boardRect.left + boardRect.width * .38, y: boardRect.top + boardRect.height * .28 };
      const anchor = position(screen.x, screen.y);
      for (const item of items) {
        item.x = Math.round(item.x - left + anchor.x + 18);
        item.y = Math.round(item.y - top + anchor.y + 18);
      }
      for (const group of restored.groups) {
        group.id = crypto.randomUUID();
        for (const port of group.ports ?? []) port.node = copies.get(port.node).id;
      }
      nodes.push(...restored.nodes);
      groups.push(...restored.groups);
      recordChange(before);
      selectNodes(restored.nodes.map(node => node.id), null, restored.nodes.length ? null : restored.groups[0].id);
      redraw();
      notice(restored.nodes.length ? `Pasted ${restored.nodes.length} node(s).` : "Group pasted.");
    } catch (error) {
      notice(error.message, true);
    }
  });

  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && workflowMenu) {
      closeWorkflowMenu();
      return;
    }
    if (event.key === "Escape" && imageMenu) {
      closeImageMenu();
      return;
    }
    if (event.key === "Escape" && clusterPortMenu) {
      closeClusterPortMenu();
      return;
    }
    if (event.key === "Escape" && eyedropper) {
      setEyedropper(null);
      notice("Eyedropper turned off.");
      return;
    }
    if (event.key === "Escape" && !nodeMenu.hidden) {
      closeNodeMenu();
      return;
    }
    if (!activeTab || editing(event.target) || saveDialog.open ||
        event.target.closest("#workflows-content, .workflow-menu")) return;
    const key = event.key.toLowerCase();
    if (event.code === "Space" && !event.ctrlKey && !event.altKey) {
      event.preventDefault();
      spaceDown = true;
      board.classList.add("space-pan");
      return;
    }
    if (event.ctrlKey && key === "v") {
      pasteWithLinks = event.shiftKey;
      return;
    }
    if (event.key === "Escape" && (pending || wireDrag)) {
      pending = null;
      wireDrag = null;
      redraw();
      return;
    }
    if (event.key === "Escape" && !drag && activeTab.path.length) {
      const path = activeTab.path;
      openCanvas(path.slice(0, -1), path.at(-1));
      return;
    }
    if (drag || wireDrag) return;
    if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && !event.ctrlKey && !event.altKey &&
        !event.metaKey && !event.shiftKey && selection.size === 1) {
      // ← → browse the images of the selected preview node.
      const [id] = selection;
      const card = nodesLayer.querySelector(`.node[data-id="${CSS.escape(id)}"]`);
      const navigate = card && [...card.querySelectorAll(".asset-panel")].map(panel => batchNavigators.get(panel)).find(Boolean);
      if (navigate) {
        event.preventDefault();
        navigate(event.key === "ArrowLeft" ? -1 : 1);
        return;
      }
    }
    const actions = {
      a: () => selectNodes(nodes.map(node => node.id), selected),
      b: () => toggleNodeMode("bypass"),
      g: groupSelection,
      m: () => toggleNodeMode("mute"),
      y: () => applyHistory(false).catch(error => notice(error.message, true)),
      z: () => applyHistory(true).catch(error => notice(error.message, true)),
    };
    if (event.ctrlKey && !event.altKey && !event.shiftKey && Object.hasOwn(actions, key)) {
      event.preventDefault();
      if (!event.repeat) actions[key]();
    } else if (!event.ctrlKey && !event.altKey && ["Delete", "Backspace"].includes(event.key)) {
      event.preventDefault();
      if (!event.repeat) removeSelected();
    } else if (event.altKey && !event.ctrlKey && (["=", "+", "-"].includes(key) ||
      ["Equal", "Minus", "NumpadAdd", "NumpadSubtract"].includes(event.code))) {
      event.preventDefault();
      const rect = board.getBoundingClientRect();
      const zoomOut = key === "-" || ["Minus", "NumpadSubtract"].includes(event.code);
      zoomBy(zoomOut ? 1 / 1.2 : 1.2, rect.left + rect.width / 2, rect.top + rect.height / 2);
    }
  });

  document.addEventListener("keyup", event => {
    if (event.code === "Space") releaseSpace();
    if (event.key.toLowerCase() === "v" || event.key === "Control") pasteWithLinks = false;
  });
  window.addEventListener("blur", () => {
    releaseSpace();
    pasteWithLinks = false;
  });
}
