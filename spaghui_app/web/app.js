"use strict";

const byId = id => document.getElementById(id);
const board = byId("board");
const world = byId("world");
const nodesLayer = byId("nodes");
const groupsLayer = byId("groups");
const marquee = byId("marquee");
const wires = byId("wires");
const library = byId("left-panel");
const zoomField = byId("zoom");
const nodeMenu = byId("node-menu");
const search = byId("node-search");
const selectedNode = () => nodes.find(node => node.id === selected);
const nodeById = id => nodes.find(node => node.id === id);
const nodeMime = "application/x-orion4d-node";
const tabs = [];
let activeTab = null;
let tabNumber = 0;
let menuPosition;
let menuWire = null;
let definitions = {};
let knownSchemas = {};
let catalog = [];
let nodes = [];
let groups = [];
let selected = null;
let selection = new Set();
let selectedGroup = null;
let cursor = null;
let boardCursor = null;
let drag = null;
let assetDropTarget = null;
let view = { x: 0, y: 0, scale: 1 };
let revision = 0;
let spaceDown = false;
let pasteWithLinks = false;

function element(tag, className, content) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (content !== undefined) item.textContent = content;
  return item;
}

function button(label, action, className) {
  const item = element("button", className, label);
  item.type = "button";
  item.addEventListener("click", action);
  return item;
}

function iconButton(label, path, action, className) {
  const item = button("", action, `node-icon-button ${className}`);
  item.title = label;
  item.setAttribute("aria-label", label);
  const ns = "http://www.w3.org/2000/svg";
  const icon = document.createElementNS(ns, "svg");
  icon.setAttribute("viewBox", "0 0 24 24");
  icon.setAttribute("aria-hidden", "true");
  const stroke = document.createElementNS(ns, "path");
  stroke.setAttribute("d", path);
  icon.append(stroke);
  item.append(icon);
  return item;
}

function eyeButton(active, label, action, className) {
  const outline = "M2 12s3.6-6 10-6 10 6 10 6-3.6 6-10 6S2 12 2 12Z";
  const pupil = " M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6Z";
  const closed = "M3 12c2 2.8 5.2 4 9 4s7-1.2 9-4M6 15l-2 3m5-2 0 3m6-3 0 3m3-4 2 3";
  const control = iconButton(label, active ? outline + pupil : closed, action, `activity-eye ${className}`);
  control.dataset.active = String(active);
  control.setAttribute("aria-pressed", String(!active));
  return control;
}

function notice(text, error = false) {
  const item = byId("message");
  item.textContent = text;
  item.classList.toggle("error", error);
}

async function request(url, options) {
  const result = await fetch(url, options);
  if (!result.ok) throw new Error((await result.json()).error);
  return result;
}

function newNode(type, x, y, id = crypto.randomUUID()) {
  const params = Object.fromEntries(Object.entries(definitions[type].fields).map(([key, field]) => [key, field.default]));
  if (definitions[type].editor === "asset") params.asset = null;
  const node = { id, type, x, y, params, inputs: {} };
  if (type === "cluster") {
    node.graph = { version: 1, nodes: [], groups: [] };
    node.values = {};
  }
  return node;
}

function switchTab(tab) {
  if (tab === activeTab) return;
  setEyedropper(null);
  closeClusterPortMenu();
  if (activeTab) storeCanvas(activeTab);
  activeTab = tab;
  ({ nodes, groups, selected, selection, selectedGroup, view, revision } = tab);
  pending = null;
  wireDrag = null;
  drag = null;
  marquee.hidden = true;
  closeNodeMenu();
  setTransform();
  redraw();
  updateViewer(tab);
  updatePalette();
  updateTransport();
  renderTabs();
}

function addTab(label = `Workflow ${++tabNumber}`, restored = { version: 1, nodes: [], groups: [] }) {
  restored.cacheId ??= crypto.randomUUID().replaceAll("-", "");
  const tab = { label, root: restored, canvas: restored, path: [], views: new Map(),
    nodes: restored.nodes, groups: restored.groups, selected: null, selection: new Set(),
    selectedGroup: null, revision: 0, undo: [], redo: [], clipboardId: crypto.randomUUID(),
    view: { x: 0, y: 0, scale: 1 }, previews: new Map(), lastSeeds: new Map(), timings: [],
    snapshot: JSON.stringify(restored) };
  tabs.push(tab);
  switchTab(tab);
  if (restored.nodes.length || restored.groups.length) fit();
  restoreCachedPreviews(tab);
  return tab;
}

function closeTab(tab) {
  const index = tabs.indexOf(tab);
  if (index === -1) return;
  if (JSON.stringify(workflow(tab)) !== tab.snapshot &&
      !window.confirm(`Close “${tab.label}” and discard unsaved changes?`)) return;
  if (tab.viewer?.url) URL.revokeObjectURL(tab.viewer.url);
  for (const preview of tab.previews.values()) releasePreview(preview);
  tab.previews.clear();
  tabs.splice(index, 1);
  if (tab !== activeTab) {
    renderTabs();
    return;
  }
  activeTab = null;
  if (tabs.length) switchTab(tabs[Math.min(index, tabs.length - 1)]);
  else addTab();
}

function renderTabs() {
  const list = byId("workflow-tabs");
  list.replaceChildren();
  for (const tab of tabs) {
    const item = button(tab.label, () => switchTab(tab), "workflow-tab");
    item.setAttribute("role", "tab");
    item.setAttribute("aria-selected", String(tab === activeTab));
    item.title = tab.protectedOriginal || hasUnknownSchema(workflow(tab))
      ? `${tab.label} · ${unknownSchemaMessage}` : tab.label;
    const close = button("×", () => closeTab(tab), "tab-close");
    close.setAttribute("aria-label", `Close ${tab.label}`);
    close.title = close.getAttribute("aria-label");
    const entry = element("div", "tab-entry");
    entry.classList.toggle("active", tab === activeTab);
    entry.addEventListener("auxclick", event => {
      if (event.button === 1) { event.preventDefault(); closeTab(tab); }
    });
    entry.append(item, close);
    list.append(entry);
  }
  list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

function setBoxPosition(element, x, y) {
  element.style.left = `${x}px`;
  element.style.top = `${y}px`;
}

function renderGroups() {
  groupsLayer.replaceChildren();
  prepareGroupBoundaries();
  for (const group of groups) {
    const frame = element("section", group.id === selectedGroup ? "node-group selected" : "node-group");
    frame.dataset.id = group.id;
    frame.classList.toggle("bypassed", Boolean(group.bypassed));
    frame.setAttribute("aria-label", group.title);
    setBoxPosition(frame, group.x, group.y);
    frame.style.width = `${group.width}px`;
    frame.style.height = `${group.height}px`;
    const title = button(group.title, () => selectNodes([], null, group.id), "group-title");
    title.title = "Double-click to rename the group";
    title.addEventListener("dblclick", event => {
      event.stopPropagation();
      beginGroupRename(group, title);
    });
    title.addEventListener("keydown", event => {
      if (event.key === "F2") beginGroupRename(group, title);
    });
    title.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      selectNodes([], null, group.id);
      const frames = groups.filter(other => other === group || contains(group, other));
      const items = [
        ...frames.map(other => [other, groupsLayer.querySelector(`[data-id="${CSS.escape(other.id)}"]`)]),
        ...nodes.filter(node => !clusterPorts.has(node.type) && groupContainsAnchor(group, node))
          .map(node => [node, nodeCard(node.id)]),
      ];
      startDrag(event, { kind: "move", items, waitForMovement: true });
    });
    const bypass = eyeButton(!group.bypassed, group.bypassed ? "Enable group" : "Disable group",
      () => toggleGroupBypass(group), "group-bypass");
    const header = element("div", "group-header");
    header.append(title, bypass);
    const resize = button("", () => selectNodes([], null, group.id), "group-resize");
    resize.setAttribute("aria-label", "Resize group");
    resize.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      selectNodes([], null, group.id);
      startDrag(event, { kind: "group-resize", item: group, card: frame, width: group.width, height: group.height });
    });
    frame.append(header, resize);
    renderGroupBoundaries(group, frame);
    groupsLayer.append(frame);
  }
}

function clearNodeResult(id, preserveCached = false) {
  const key = qualifyNode(id);
  const belongs = name => name === key || name?.startsWith(key + "/");
  for (const [name, preview] of activeTab.previews) {
    if (!belongs(name) || (preserveCached && preview.cached)) continue;
    releasePreview(preview);
    activeTab.previews.delete(name);
  }
  if (belongs(activeTab.viewer?.node)) {
    if (activeTab.viewer.url) URL.revokeObjectURL(activeTab.viewer.url);
    activeTab.viewer = null;
  }
}

// Right-click menu of a node. When the node is part of the selection, the actions apply to the whole selection.
function openNodeContextMenu(event, node, caption) {
  if (event.defaultPrevented || editing(event.target) || event.target.closest("canvas")) return;
  if (!selection.has(node.id)) select(node.id);
  const targets = nodes.filter(item => selection.has(item.id) && !clusterPorts.has(item.type));
  if (!targets.length) return;
  const several = targets.length > 1;
  const def = nodeDefinition(node);
  const menu = element("div", "cluster-port-menu node-context-menu");
  menu.setAttribute("role", "group");
  menu.setAttribute("aria-label", several ? `${targets.length} selected nodes` : `Actions for ${def.name}`);
  const item = (label, action, shortcut = "", disabled = false) => {
    const entry = button(label, () => { closeClusterPortMenu(); action(); });
    if (shortcut) entry.append(element("span", "menu-shortcut", shortcut));
    entry.disabled = disabled;
    return entry;
  };
  const separator = () => element("hr", "menu-separator");
  const edit = change => {
    const before = snapshot();
    change();
    recordChange(before);
    redraw();
  };
  const ids = new Set(targets.map(target => target.id));
  const linked = targets.some(target => Object.keys(target.inputs).length) ||
    nodes.some(other => Object.values(other.inputs).some(from => ids.has(connection(from).node)));
  const sized = targets.some(target => target.width || target.height || target.previewHeight);
  const collapsed = targets.every(target => target.collapsed);
  const missing = targets.some(missingNode);
  const clone = keepInputs => duplicateSelection({
    items: targets.map(target => [target]), dx: 30, dy: 30, primary: node.id, keepInputs,
  });
  if (!several && node.type === "cluster") {
    menu.append(
      item("Open cluster", () => openCanvas([...activeTab.path, node.id])),
      item("Dissolve cluster", () => dissolveCluster(node)),
      separator(),
    );
  }
  if (!several) {
    if (Object.keys(def.outputTypes).length) {
      menu.append(item("Run to this node", () => render(node.id), "", missing || nodeMode(node) === "mute"));
    }
    menu.append(item("Rename", () => beginNodeRename(node, caption), "F2"));
  }
  menu.append(
    item("Clone", () => clone(false), "Alt+drag"),
    item("Clone with inputs", () => clone(true), "", !targets.some(target => Object.keys(target.inputs).length)),
    item("Copy", () => document.execCommand("copy"), "Ctrl+C"),
    separator(),
    item(targets.every(target => target.mode === "bypass") ? "Enable" : "Bypass", () => toggleNodeMode("bypass"), "Ctrl+B", missing),
    item(targets.every(target => target.mode === "mute") ? "Unmute" : "Mute", () => toggleNodeMode("mute"), "Ctrl+M", missing),
    item(collapsed ? "Expand" : "Collapse", () => edit(() => {
      for (const target of targets) {
        if (collapsed) delete target.collapsed;
        else target.collapsed = true;
      }
    })),
    item("Reset size", () => edit(() => {
      for (const target of targets) {
        delete target.width;
        delete target.height;
        delete target.previewHeight;
      }
    }), "", !sized),
    item("Disconnect all links", () => {
      edit(() => {
        for (const target of targets) target.inputs = {};
        for (const other of nodes) {
          for (const [port, from] of Object.entries(other.inputs)) if (ids.has(connection(from).node)) delete other.inputs[port];
        }
      });
      invalidateDownstream([...ids]);
      updateViewer(activeTab);
    }, "", !linked),
    separator(),
    item("Group", groupSelection, "Ctrl+G"),
    item("Create cluster", encapsulateSelection),
    separator(),
    item(several ? `Delete ${targets.length} nodes` : "Delete", removeSelected, "Del"),
  );
  showClusterMenu(event, menu);
}

function changeNodeModes(targets, mode) {
  const before = snapshot();
  for (const node of targets) {
    if (mode) node.mode = mode;
    else delete node.mode;
  }
  invalidateDownstream(targets.map(node => node.id));
  recordChange(before);
  redraw();
  updateViewer(activeTab);
}

function invalidateDownstream(ids) {
  const affected = new Set(ids);
  for (const id of affected) {
    clearNodeResult(id, true);
    for (const node of nodes) {
      if (Object.values(node.inputs).some(from => connection(from).node === id)) affected.add(node.id);
    }
  }
}

function showGroupProperties(panel, group) {
  panel.append(element("strong", "", group.title));
  const actions = element("div", "prop-actions");
  if (selectedForCluster().members.length) actions.append(button("Create cluster", encapsulateSelection));
  actions.append(button("Delete group", removeSelected));
  panel.append(actions);
}

function canExportImage(node, port) {
  const mode = nodeMode(node);
  if (!port || mode === "mute") return false;
  const def = nodeDefinition(node);
  const kind = outputType(node, port);
  const last = activeTab.viewer;
  const image = kind === "image" || (kind === "any" && last?.image && last.node === qualifyNode(node.id) &&
    last.port === port && last.revision === revision);
  if (!image) return false;
  if (mode === "bypass") {
    return def.ports.some(([key]) => {
      const from = connection(node.inputs[key]);
      const source = from && nodeById(from.node);
      return source && nodeMode(source) !== "mute" && ["image", "any"].includes(outputType(source, from.port));
    });
  }
  if (node.type === "cluster") return Boolean(node.graph.nodes.find(item => item.id === port)?.inputs.value);
  if (def.editor === "asset" && !node.params.asset) return false;
  return def.ports.every(([key]) => (def.optionalPorts ?? []).includes(key) ||
    (node.inputs[key] && nodeMode(nodeById(connection(node.inputs[key]).node)) !== "mute"));
}

function showProperties() {
  const panel = byId("properties");
  const node = selectedNode();
  panel.replaceChildren();
  const group = groups.find(item => item.id === selectedGroup);
  if (group) {
    showGroupProperties(panel, group);
    return;
  }
  if (selection.size > 1) {
    panel.append(element("strong", "", `${selection.size} selected nodes`));
    const actions = element("div", "prop-actions");
    actions.append(button("Group", groupSelection));
    if (selectedForCluster().members.length) actions.append(button("Create cluster", encapsulateSelection));
    actions.append(button("Delete", removeSelected));
    panel.append(actions);
    return;
  }
  if (!node) {
    panel.append(element("p", "hint", "Select a node to see its settings."));
    return;
  }
  const def = nodeDefinition(node);
  panel.append(element("strong", "", def.name));
  if (def.missing) {
    panel.append(element("p", "manager-missing-hint", def.description));
    panel.append(button("Delete", removeSelected));
    return;
  }
  if (def.editor === "asset") {
    panel.append(element("p", "hint", summary(node)));
    panel.append(button("Import Image", () => pickImage(node)));
  }
  if (def.editor === "directory" || def.editor === "image-batch") {
    const browse = button("Choose directory…", () => browseDirectory(node));
    browse.disabled = def.editor === "image-batch" && Boolean(node.inputs.directory);
    panel.append(browse);
  }
  if (def.editor === "anaglyph-presets") panel.append(anaglyphPresetPanel(node));
  if (node.type.startsWith("color_fx_") || def.editor === "curves-pro") panel.append(colorPresetPanel(node));
  if (def.models) renderModelControls(panel, node, def);
  const actions = element("div", "prop-actions");
  if (node.type === "cluster") {
    actions.append(button("Open cluster", () => openCanvas([...activeTab.path, node.id])),
      button("Dissolve cluster", () => dissolveCluster(node)));
  } else if (!clusterPorts.has(node.type)) actions.append(button("Create cluster", encapsulateSelection));
  const outputs = outputPorts(def);
  let currentPort = () => outputs[0]?.[0] ?? Object.keys(def.outputTypes ?? {})[0];
  const exportPng = button("Export PNG", () => render(node.id, true, currentPort()), "export-image");
  const updateExport = () => {
    exportPng.hidden = !canExportImage(node, currentPort());
    exportPng.disabled = def.editor === "preview" && !activeTab.previews.get(qualifyNode(node.id))?.url;
  };
  if (outputs.length > 1) {
    const field = element("label", "field", "Output");
    const menu = element("select");
    for (const [key, label] of outputs) {
      const option = element("option", "", label);
      option.value = key;
      menu.append(option);
    }
    field.append(menu);
    panel.append(field);
    const last = activeTab.viewer;
    if (last?.node === qualifyNode(node.id) && outputs.some(([key]) => key === last.port)) menu.value = last.port;
    currentPort = () => menu.value;
    menu.addEventListener("change", updateExport);
    actions.append(button("Preview", () => render(node.id, false, menu.value)));
  } else if (def.editor !== "note" && currentPort()) {
    actions.append(button("Preview this node", () => render(node.id)));
  }
  updateExport();
  actions.append(exportPng, button("Delete", removeSelected));
  panel.append(actions);
  showClusterFieldChoices(panel, node);
}

function workflow(tab = activeTab) {
  if (tab === activeTab) Object.assign(tab.canvas, { nodes, groups });
  return tab.root;
}

initializeWorkflowSaveDialog();

initializeCanvasDrag();

initializeCanvasZoom();

const editing = target => target.closest?.("input, select, textarea, [contenteditable]:not([contenteditable=false])");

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

function releaseSpace() {
  spaceDown = false;
  board.classList.remove("space-pan");
}

document.addEventListener("keyup", event => {
  if (event.code === "Space") releaseSpace();
  if (event.key.toLowerCase() === "v" || event.key === "Control") pasteWithLinks = false;
});
window.addEventListener("blur", () => {
  releaseSpace();
  pasteWithLinks = false;
});

function highlightDrop(target, catalogDrop = false) {
  board.classList.toggle("drop-ready", catalogDrop);
  if (target !== assetDropTarget) {
    assetDropTarget?.classList.remove("drop-target");
    target?.classList.add("drop-target");
    assetDropTarget = target;
  }
}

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

function addNode(type, at, draft = null, port = null) {
  if (!nodeAvailable(type)) return;
  if (nodes.length >= 100) {
    notice("A workflow can contain up to 100 nodes.", true);
    return;
  }
  const before = snapshot();
  const node = newNode(type, snapCoordinate(at.x), snapCoordinate(at.y));
  if (definitions[type].models) node.params.engine = modelInfo(type).files[0] ?? "";
  nodes.push(node);
  if (draft) {
    const linked = draft.from ? link(draft.from, node, port)
      : link({ node: node.id, port }, nodeById(draft.to.node), draft.to.port);
    if (!linked) {
      nodes.pop();
      return;
    }
  }
  recordChange(before);
  select(node.id);
  redraw();
  notice(draft ? `${definitions[type].name} added and connected.` : `${definitions[type].name} added to the workflow.`);
}

initializePanelControls();
byId("workflow-search").addEventListener("input", renderSavedWorkflows);
byId("refresh-workflows").onclick = () => refreshSavedWorkflows();
byId("workflow-folder-add").onclick = () => manageSavedWorkflow("create-folder");
byId("workflow-folder-up").onclick = () => {
  const folder = parentWorkflowFolder();
  if (folder !== null) refreshSavedWorkflows(folder);
};
allowWorkflowMove(byId("workflow-folder-up"), parentWorkflowFolder);
board.addEventListener("dblclick", event => {
  if (!spaceDown && !event.ctrlKey && !event.target.closest(".node, .cluster-rail, .group-header, .group-resize, .group-boundary")) {
    openNodeMenu(event.clientX, event.clientY);
  }
});
board.addEventListener("contextmenu", event => {
  if (event.defaultPrevented || event.target.closest(".node, .cluster-rail, .group-header, .group-resize, .group-boundary")) return;
  event.preventDefault();
  openNodeMenu(event.clientX, event.clientY);
});
byId("add-node").onclick = event => {
  const buttonBounds = event.currentTarget.getBoundingClientRect();
  const rect = board.getBoundingClientRect();
  openNodeMenu(buttonBounds.left, buttonBounds.bottom + 5,
    position(rect.left + rect.width * .36, rect.top + rect.height * .27));
};
search.addEventListener("input", updateNodeMenu);
search.addEventListener("keydown", event => {
  if (event.key === "Enter") byId("node-matches").querySelector("button")?.click();
});
document.addEventListener("pointerdown", event => {
  if (imageMenu && !imageMenu.contains(event.target)) closeImageMenu();
  if (workflowMenu && !workflowMenu.contains(event.target)) closeWorkflowMenu();
  if (!nodeMenu.hidden && !nodeMenu.contains(event.target) && !event.target.closest("#add-node")) closeNodeMenu();
});
byId("library-search").addEventListener("input", updatePalette);

byId("fit").onclick = fit;
byId("cluster-in").onclick = () => addClusterPort("cluster_input");
byId("cluster-out").onclick = () => addClusterPort("cluster_output");
byId("new-workflow").onclick = () => addTab();
initializeRunControls();
byId("save").onclick = openSaveDialog;
byId("export-workflow-json").onclick = () => exportWorkflow(false);
byId("export-workflow-png").onclick = () => exportWorkflow(true);
byId("open").onclick = () => byId("open-file").click();
byId("open-file").onchange = async event => {
  try {
    await openWorkflowFile(event.target.files[0]);
  } catch (error) {
    notice(error.message, true);
  } finally {
    event.target.value = "";
  }
};
async function initialize() {
  // Apply the stored layout before showing the workspace or awaiting the catalog.
  // Panel-specific requests still run at their original initialization stage.
  try { initializePanelLayout(false); }
  finally { document.querySelector("main").style.removeProperty("visibility"); }
  definitions = await (await request("/api/nodes")).json();
  try { knownSchemas = await (await request("/api/node-schemas")).json(); }
  catch { knownSchemas = {}; } // Fail closed on older servers or unavailable cache.
  const firstCategory = "Input and Output";
  const utilityGroups = ["Workflow", "Clipboard", "Values", "Math", "Conversions", "Text", "Colors",
    "Random", "Directories"];
  const groupOrder = (first, second) => first.category === "Utilities"
    ? utilityGroups.indexOf(first.group) - utilityGroups.indexOf(second.group)
    : (first.group ?? "").localeCompare(second.group ?? "", "en");
  catalog = Object.entries(definitions).sort(([, first], [, second]) =>
    Number(second.category === firstCategory) - Number(first.category === firstCategory) ||
    first.category.localeCompare(second.category, "en") ||
    groupOrder(first, second) || first.name.localeCompare(second.name, "en"));
  await loadNodeWeb();
  await mcpModes.install();
  initializePanelRail();
  initializeAlignment();
  initializeSettings();
  window.SpaghUIUpdates?.initialize({ saveSession: saveUpdateSession });
  initializeNodeSearch();
  updatePalette();
  refreshDockPanel();
  initializeSessionPersistence();
  initializeMcpMenu();
  for (const id of ["open", "save", "export-workflow", "run", "library-search", "new-workflow", "add-node"]) {
    byId(id).disabled = false;
  }
  refreshBackend().then(() => {
    // Restored graphs can be drawn before the initial folder scan completes.
    if (nodes.some(node => node.type === "load_upscale_model")) redraw();
    else if (definitions[selectedNode()?.type]?.models) showProperties();
  }).catch(error => console.warn("Could not load model settings.", error));
  byId("queue-toggle").disabled = false;
  const refreshQueue = () => pollQueue().catch(error => notice(error.message, true));
  refreshQueue();
  setInterval(refreshQueue, 450);
  startSystemMonitor();
}

initialize().catch(error => notice(error.message, true));
