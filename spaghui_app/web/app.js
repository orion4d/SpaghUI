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
const imagePicker = byId("image-file");
const nodeMenu = byId("node-menu");
const search = byId("node-search");
const saveDialog = byId("save-dialog");
const workflowName = byId("workflow-name");
const selectedNode = () => nodes.find(node => node.id === selected);
const nodeById = id => nodes.find(node => node.id === id);
const outputPorts = def => def.outputs ?? (def.terminal ? [] : [["out", "Image"]]);
const connection = value => typeof value === "string" ? { node: value, port: "out" } : value;
// Bounds of a node resized by hand. Large previews and custom editors (video players,
// timelines) need far more than a typical node, so the maxima leave room for them.
const NODE_LIMITS = { minWidth: 240, maxWidth: 4000, minHeight: 64, maxHeight: 4000,
  minPreviewHeight: 100, maxPreviewHeight: 3000 };
const samePort = (first, second) => first?.node === second?.node && first?.port === second?.port;
const nodeMime = "application/x-orion4d-node";
const workflowMime = "application/x-orion4d-workflow";
const assetUploads = new WeakMap();
const fileUploads = new WeakMap();
const thumbnails = new WeakMap();
let checkpointLists = new WeakMap();
window.addEventListener("spaghui:model-paths-changed", () => {
  checkpointLists = new WeakMap();
  refreshBackend().catch(error => notice(error.message, true)).finally(() => {
    if (activeTab) redraw();
  });
});
const nodeWeb = new Map();
const nodeWebDisposers = new WeakMap();
const tabs = [];
let activeTab = null;
let saveTab = null;
let saveConflict = null;
let tabNumber = 0;
let menuPosition;
let menuWire = null;
let definitions = {};
let knownSchemas = {};
// Display-only schemas for unavailable types. Never add these to the real catalog.
const missingDefinitions = new Map();
const missingNode = node => Boolean(node && !Object.hasOwn(definitions, node.type));
const missingMessage = "Node missing. Install or enable its pack and restart SpaghUI.";
const unknownSchemaMessage = "Unknown node schema: original workflow protected. Export a sanitized copy, then close this tab and reopen the original after enabling the pack.";
function missingDefinition(node) {
  let def = missingDefinitions.get(node.type);
  if (!def) {
    def = { name: node.type, category: "Unavailable", description: missingMessage + (Object.hasOwn(knownSchemas, node.type)
        ? " Known non-sensitive parameters are retained." : " " + unknownSchemaMessage),
      missing: true, fields: Object.create(null), ports: [], outputs: [],
      portTypes: Object.create(null), outputTypes: Object.create(null), optionalPorts: [] };
    missingDefinitions.set(node.type, def);
  }
  return def;
}
function rememberMissingPorts(data) {
  // Old workflows do not carry a schema; recover only information actually saved.
  const valid = value => value && typeof value === "object" && !Array.isArray(value);
  const byId = new Map(data.nodes.filter(valid).map(node => [node.id, node]));
  const add = (node, key, out) => {
    if (!missingNode(node) || typeof node.type !== "string" || typeof key !== "string" || !key) return;
    const def = missingDefinition(node);
    const ports = out ? def.outputs : def.ports;
    if (!ports.some(([port]) => port === key)) ports.push([key, key]);
    (out ? def.outputTypes : def.portTypes)[key] = "any";
  };
  for (const node of byId.values()) {
    if (missingNode(node) && typeof node.type === "string") {
      const def = missingDefinition(node);
      // Preserve cluster exposure aliases without inventing editable settings.
      for (const key of Array.isArray(node.exposedFields) ? node.exposedFields : []) {
        if (typeof key !== "string" || Object.hasOwn(def.fields, key)) continue;
        def.fields[key] = { label: key, kind: "text", default: "", hidden: true };
      }
    }
    for (const [key, value] of Object.entries(valid(node.inputs) ? node.inputs : {})) {
      add(node, key, false);
      const source = connection(value);
      add(byId.get(source?.node), source?.port, true);
    }
  }
  for (const group of Array.isArray(data.groups) ? data.groups : []) {
    for (const port of Array.isArray(group?.ports) ? group.ports : []) {
      if (port && ["in", "out"].includes(port.direction)) add(byId.get(port.node), port.port, port.direction === "out");
    }
  }
}
let catalog = [];
let nodes = [];
let groups = [];
let selected = null;
let selection = new Set();
let selectedGroup = null;
let pending = null;
let cursor = null;
let boardCursor = null;
let drag = null;
let wireDrag = null;
let assetDropTarget = null;
let imagePickerNode = null;
let imageMenu = null;
let workflowMenu = null;
let eyedropper = null;
let view = { x: 0, y: 0, scale: 1 };
let backend = { rust: false, models: {} };
let activeRun = null;
const queuedJobs = new Map();
let previousQueue;
let latestQueue;
let completedOnly = false;
let revision = 0;
let spaceDown = false;
let pasteWithLinks = false;
let zoomEdited = false;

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

function initializeMcpMenu() {
  const button = byId("mcp-toggle");
  const indicator = byId("mcp-toolbar-state");
  const menu = byId("mcp-settings");
  const toggle = byId("mcp-enabled");
  const copy = byId("mcp-copy-config");
  const configField = byId("mcp-client-config");
  const status = byId("mcp-status");
  let settings = null;
  let pending = false;

  function message(text, error = false) {
    status.textContent = text;
    status.classList.toggle("error", error);
  }

  async function sync(enabled) {
    if (pending) return;
    pending = true;
    toggle.disabled = copy.disabled = true;
    message("");
    try {
      const options = typeof enabled === "boolean" ? {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ enabled }),
      } : { cache: "no-store" };
      settings = await (await request("/api/mcp", options)).json();
      if (typeof enabled === "boolean") {
        message(settings.enabled ? "MCP access enabled." : "MCP access disabled. Queued and running jobs continue.");
      }
    } catch (error) {
      message(error.message === "Resource not found." ? "Restart SpaghUI to load MCP settings." : error.message, true);
    } finally {
      pending = false;
      toggle.disabled = copy.disabled = !settings;
      toggle.checked = settings?.enabled === true;
      indicator.textContent = settings ? (settings.enabled ? "On" : "Off") : "–";
      button.dataset.enabled = String(toggle.checked);
      mcpLive.sync(toggle.checked, sync);
      if (settings) configField.value = JSON.stringify(settings.clientConfig, null, 2);
    }
  }

  function place() {
    const bounds = button.getBoundingClientRect();
    menu.style.left = Math.max(8, Math.min(bounds.left, window.innerWidth - 318)) + "px";
    menu.style.top = bounds.bottom + 6 + "px";
  }

  menu.addEventListener("beforetoggle", event => {
    if (event.newState === "open") {
      place();
      sync();
    }
  });
  window.addEventListener("resize", () => { if (menu.matches(":popover-open")) place(); });
  window.addEventListener("focus", () => sync());
  window.addEventListener("pageshow", event => { if (event.persisted) sync(); });
  toggle.addEventListener("change", () => {
    if (!toggle.checked) mcpLive.sync(false);
    sync(toggle.checked);
  });
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(configField.value);
      configField.hidden = true;
      message("Client configuration copied.");
    } catch {
      configField.hidden = false;
      configField.focus();
      configField.select();
      message("Copy the selected client configuration.");
    }
  });
  sync();
}

function updateBackend(status) {
  if (!status.models) throw new Error("Restart the SpaghUI server.");
  if (Object.keys(backend.models).some(kind => backend.models[kind].directory !== status.models[kind]?.directory)) {
    revision++;
  }
  backend = status;

}

function modelInfo(kind) {
  return backend.models[kind] ?? { directory: "", files: [], error: null };
}

async function refreshBackend() {
  updateBackend(await (await request("/api/status")).json());
}

async function modelsRequest(route, payload) {
  const response = await request("/api/models/" + route, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
  });
  return response.json();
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

const GRID_SIZE = 18;
function snapCoordinate(value) {
  return byId("setting-snap-grid")?.checked ? Math.round(value / GRID_SIZE) * GRID_SIZE : Math.round(value);
}

function setTransform() {
  const spacing = GRID_SIZE * view.scale;
  board.style.backgroundSize = `${spacing}px ${spacing}px`;
  board.style.backgroundPosition = `${view.x - spacing / 2}px ${view.y - spacing / 2}px`;
  world.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.scale})`;
  if (!zoomEdited) zoomField.value = `${Number((view.scale * 100).toFixed(1))}%`;
}

function fit() {
  const rails = [...nodesLayer.querySelectorAll(".cluster-rail")].map(rail => ({
    x: rail.offsetLeft, y: rail.offsetTop, width: rail.offsetWidth, height: rail.offsetHeight,
  }));
  for (const rail of groupsLayer.querySelectorAll(".group-boundary")) {
    const rect = rail.getBoundingClientRect();
    rails.push({ ...position(rect.left, rect.top), width: rect.width / view.scale, height: rect.height / view.scale });
  }
  const boxes = [...nodes.filter(node => !clusterPorts.has(node.type)).map(nodeBounds), ...groups, ...rails];
  if (!boxes.length) {
    view = { x: 0, y: 0, scale: 1 };
  } else {
    const left = Math.min(...boxes.map(rect => rect.x));
    const top = Math.min(...boxes.map(rect => rect.y));
    const width = Math.max(...boxes.map(rect => rect.x + rect.width)) - left;
    const height = Math.max(...boxes.map(rect => rect.y + rect.height)) - top;
    const scale = Math.max(.2, Math.min(1, (board.clientWidth - 40) / width, (board.clientHeight - 40) / height));
    view = { x: (board.clientWidth - width * scale) / 2 - left * scale,
      y: (board.clientHeight - height * scale) * .36 - top * scale, scale };
  }
  setTransform();
}

function position(clientX, clientY) {
  const rect = board.getBoundingClientRect();
  return { x: (clientX - rect.left - view.x) / view.scale, y: (clientY - rect.top - view.y) / view.scale };
}

function select(id) {
  selectNodes(id ? [id] : [], id);
}

function selectNodes(ids, primary = null, group = null) {
  selection = new Set(ids);
  selected = selection.has(primary) ? primary : (selection.values().next().value ?? null);
  selectedGroup = group;
  for (const card of nodesLayer.querySelectorAll("[data-id]")) card.classList.toggle("selected", selection.has(card.dataset.id));
  for (const frame of groupsLayer.children) frame.classList.toggle("selected", frame.dataset.id === group);
  updateAlignment();
  showProperties();
}

function snapshot(tab = activeTab) {
  const current = tab === activeTab;
  return { graph: JSON.stringify(workflow(tab)), selection: [...(current ? selection : tab.selection)],
    selected: current ? selected : tab.selected, group: current ? selectedGroup : tab.selectedGroup, path: [...tab.path] };
}

// Opt-in for ordered indexed inputs. Named group/index captures describe
// independent lists; an optional companion capture identifies members that
// travel with the primary input at the same index (e.g. a soundtrack).
function compactDynamicInputs(graph, previous) {
  const oldNodes = new Map((previous?.nodes ?? []).map(node => [node.id, node]));
  const same = (left, right) => JSON.stringify(left) === JSON.stringify(right);
  for (const node of graph.nodes ?? []) {
    const old = oldNodes.get(node.id);
    if (node.graph) compactDynamicInputs(node.graph, old?.graph);
    const def = Object.hasOwn(definitions, node.type) ? definitions[node.type] : null;
    if (!def?.compactDynamicPorts || !def.dynamicPortPattern || !node.inputs) continue;
    const pattern = new RegExp(def.dynamicPortPattern);
    const families = new Map();
    for (const [key] of def.ports) {
      const match = key.match(pattern);
      if (!match) continue;
      const group = match.groups?.group ?? "";
      const index = Number(match.groups?.index ?? match[1]);
      const member = match.groups?.companion ?? "";
      if (!families.has(group)) families.set(group, []);
      families.get(group).push({ key, index, member });
    }
    const before = old?.type === node.type ? old.inputs ?? {} : {};
    for (const family of families.values()) {
      const rows = new Map();
      for (const { key, index, member } of family) {
        if (!rows.has(index)) rows.set(index, new Map());
        rows.get(index).set(member, key);
      }
      const slots = [...rows.entries()].sort(([a], [b]) => a - b).map(([, row]) => row);
      const members = [...slots[0].keys()];
      const keys = family.map(({ key }) => key);
      // Do not infer pairs from duplicate indices or move incompatible,
      // fixed, incomplete, field-backed or explicitly exposed sockets.
      if (!members.includes("") || family.length !== slots.length * members.length ||
          [...rows.keys()].some(index => !Number.isSafeInteger(index) || index < 1 || index > slots.length) ||
          slots.some(row => row.size !== members.length || members.some(member => !row.has(member)))) continue;
      if (keys.some(key => !def.optionalPorts.includes(key) || Object.hasOwn(def.fields, key)) ||
          slots.some(row => members.some(member => {
            const key = row.get(member), first = slots[0].get(member);
            return def.portTypes[key] !== def.portTypes[first] ||
              !same(def.acceptedPortTypes?.[key] ?? [], def.acceptedPortTypes?.[first] ?? []);
          }))) continue;
      if ((graph.groups ?? []).some(group => (group.ports ?? []).some(port =>
        port.direction === "in" && port.node === node.id && keys.includes(port.port)))) continue;
      if (keys.every(key => same(before[key], node.inputs[key]))) continue;

      const values = slots.map(row => new Map(members.filter(member => Object.hasOwn(node.inputs, row.get(member)))
        .map(member => [member, node.inputs[row.get(member)]])));
      if (members.length > 1) {
        const removed = slots.map((row, i) => i).filter(i =>
          Object.hasOwn(before, slots[i].get("")) && !values[i].has(""));
        // If a primary cable moved to another slot of this list, transfer
        // its companions too. Only an unambiguous move may do so.
        for (const i of removed) {
          const primary = before[slots[i].get("")];
          const destinations = slots.map((row, j) => j).filter(j =>
            values[j].has("") && same(values[j].get(""), primary) && !same(before[slots[j].get("")], primary));
          const moved = destinations.length === 1 && removed.filter(k => same(before[slots[k].get("")], primary)).length === 1;
          for (const member of members) {
            if (!member) continue;
            const key = slots[i].get(member);
            // Preserve a separately edited companion; only detach the
            // companion belonging to the removed primary input.
            if (values[i].has(member) && !same(values[i].get(member), before[key])) continue;
            if (moved) {
              const j = destinations[0], target = slots[j].get(member);
              if (same(values[j].get(member), before[target])) {
                if (values[i].has(member)) values[j].set(member, values[i].get(member));
                else values[j].delete(member);
              }
            }
            values[i].delete(member);
          }
        }
      }
      // A companion may be wired before its primary: preserve that row
      // rather than silently attaching it to a different primary.
      const occupied = values.filter(row => row.size);
      const compacted = new Map();
      occupied.forEach((row, i) => {
        for (const [member, value] of row) compacted.set(slots[i].get(member), value);
      });
      for (const key of keys) {
        if (compacted.has(key)) node.inputs[key] = compacted.get(key);
        else delete node.inputs[key];
      }
    }
  }
}

function recordChange(before, tab = activeTab) {
  const graph = workflow(tab);
  if (before.graph === JSON.stringify(graph)) return;
  if (Object.values(definitions).some(def => def.compactDynamicPorts)) {
    compactDynamicInputs(graph, JSON.parse(before.graph));
  }
  if (before.graph === JSON.stringify(graph)) return;
  tab.undo.push(before);
  if (tab.undo.length > 50) tab.undo.shift();
  tab.redo.length = 0;
  if (tab === activeTab) revision++;
  else tab.revision++;
}

async function applyHistory(undo, guard = () => {}) {
  if (drag || wireDrag) return;
  const tab = activeTab;
  const from = undo ? tab.undo : tab.redo;
  const state = from.at(-1);
  if (!state) return;
  const inverse = snapshot();
  if (state.fl2va?.length) {
    const start = revision;
    const check = () => {
      guard();
      if (tab !== activeTab || start !== revision || drag || wireDrag || state !== from.at(-1) ||
          inverse.graph !== JSON.stringify(workflow(tab)) ||
          [...queuedJobs.values()].some(job => job.tab === tab)) {
        throw new Error("The workflow changed or is busy. Inspect the tab before retrying.");
      }
    };
    inverse.fl2va = await mcpExtender.applyValidations(state.fl2va, check);
  }
  setEyedropper(null);
  closeClusterPortMenu();
  (undo ? tab.redo : tab.undo).push(inverse);
  from.pop();
  activeTab.views.set(activeTab.path.join("/"), view);
  activeTab.root = JSON.parse(state.graph);
  activeTab.path = state.path;
  activeTab.canvas = graphAt(activeTab.root, state.path);
  ({ nodes, groups } = activeTab.canvas);
  view = activeTab.views.get(state.path.join("/")) ?? { x: 0, y: 0, scale: 1 };
  setTransform();
  selection = new Set(state.selection);
  selected = state.selected;
  selectedGroup = state.group;
  pending = null;
  closeNodeMenu();
  revision++;
  for (const preview of activeTab.previews.values()) releasePreview(preview);
  activeTab.previews.clear();
  if (activeTab.viewer?.url) URL.revokeObjectURL(activeTab.viewer.url);
  activeTab.viewer = null;
  activeTab.timings = [];
  redraw();
  updatePalette();
  updateViewer(activeTab);
  restoreCachedPreviews(activeTab);
}

function nodeCard(id) {
  return nodesLayer.querySelector(`[data-id="${CSS.escape(id)}"]`);
}

function nodeBounds(node) {
  const card = nodeCard(node.id);
  return { x: node.x, y: node.y, width: card.offsetWidth, height: card.offsetHeight };
}

const alignmentOptions = [
  ["Align left edges", "M4 3v18M7 6h11v4H7zM7 14h7v4H7z", "x", 0],
  ["Center horizontally", "M12 3v18M5 6h14v4H5zM8 14h8v4H8z", "x", .5],
  ["Align right edges", "M20 3v18M6 6h11v4H6zM10 14h7v4h-7z", "x", 1],
  ["Align top edges", "M3 4h18M6 7h4v11H6zM14 7h4v7h-4z", "y", 0],
  ["Center vertically", "M3 12h18M6 5h4v14H6zM14 8h4v8h-4z", "y", .5],
  ["Align bottom edges", "M3 20h18M6 6h4v11H6zM14 10h4v7h-4z", "y", 1],
];

function alignmentNodes() {
  return nodes.filter(node => selection.has(node.id) && !clusterPorts.has(node.type));
}

function updateAlignment() {
  const enabled = alignmentNodes().length >= 2;
  for (const control of byId("alignment").children) control.disabled = !enabled;
}

function alignNodes(axis, position) {
  const picked = alignmentNodes();
  if (picked.length < 2 || drag || wireDrag) return;
  const bounds = picked.map(nodeBounds);
  const dimension = axis === "x" ? "width" : "height";
  const start = Math.min(...bounds.map(box => box[axis]));
  const end = Math.max(...bounds.map(box => box[axis] + box[dimension]));
  const anchor = start + position * (end - start);
  const before = snapshot();
  for (const [index, node] of picked.entries()) {
    node[axis] = anchor - position * bounds[index][dimension];
  }
  recordChange(before);
  redraw();
}

function contains(outer, inner) {
  return inner.x >= outer.x && inner.y >= outer.y && inner.x + inner.width <= outer.x + outer.width &&
    inner.y + inner.height <= outer.y + outer.height;
}

function portType(definition, key, out) {
  return (out ? definition.outputTypes : definition.portTypes)?.[key] ?? "image";
}

function outputType(node, key) {
  const definition = nodeDefinition(node);
  if (definition.editor === "primitive") {
    return definition.fields[node.params.mode]?.kind ?? "any";
  }
  return portType(definition, key, true);
}

function inputTypes(node, key) {
  const definition = nodeDefinition(node);
  return definition.acceptedPortTypes?.[key] ?? [portType(definition, key, false)];
}

function compatible(source, output, destination, input) {
  if (!source || !destination) return false;
  const def = nodeDefinition(source);
  const accepted = inputTypes(destination, input);
  const provided = outputType(source, output);
  return outputPorts(def).some(([key]) => key === output) &&
    nodeDefinition(destination).ports.some(([key]) => key === input) &&
    (provided === "any" || accepted.includes("any") || accepted.includes(provided));
}

function primitiveMode(node, port) {
  const definition = nodeDefinition(node);
  const field = definition.fields[port];
  const kind = field?.kind ?? portType(definition, port, false);
  if (kind === "number" && Number(field?.step) === 1) return "integer";
  if (["number", "text", "boolean", "color"].includes(kind)) return kind;
  return kind === "any" ? "number" : null;
}

function link(from, node, port) {
  const source = nodeById(from.node);
  if (missingNode(source) || missingNode(node)) {
    notice(missingMessage, true);
    return false;
  }
  if (!compatible(source, from.port, node, port)) {
    notice("These ports accept different types.", true);
    return false;
  }
  if (createsCycle(from, node, port)) {
    notice("This connection would create a cycle.", true);
    return false;
  }
  if (definitions[source.type].editor === "primitive" && source.params.mode === "auto") {
    const mode = primitiveMode(node, port);
    if (!mode) {
      notice("Primitive requires a number, text, boolean, or color input.", true);
      return false;
    }
    const value = node.params[port] ?? definitions[node.type].fields[port]?.default;
    source.params.mode = mode;
    if (value != null) source.params[mode] = value;
  }
  node.inputs[port] = from.port === "out" ? from.node : { node: from.node, port: from.port };
  notice("Connection created.");
  return true;
}

function connect(node, port, isOutput, group) {
  if (isOutput) {
    const from = { node: node.id, port, group };
    pending = samePort(pending, from) ? null : from;
  } else if (pending) {
    const before = snapshot();
    if (!link(pending, node, port)) return;
    recordChange(before);
    pending = null;
  } else {
    notice("Select an output port first. Right-click to disconnect.");
    return;
  }
  redraw();
}

function renderPin(node, key, name, out, boundary = null) {
  const def = nodeDefinition(node);
  const group = boundary?.group.id;
  const ref = { node: node.id, port: key, group };
  const active = boundary ? Boolean(boundary.wires.length) : out ? nodes.some(other => Object.values(other.inputs).some(value =>
    samePort(connection(value), ref))) : node.inputs[key];
  const pin = button("", () => connect(node, key, out, group), `port${active ? " connected" : ""}`);
  pin.dataset.node = node.id;
  pin.dataset.port = key;
  pin.dataset.direction = out ? "out" : "in";
  pin.dataset.type = out ? outputType(node, key) : portType(def, key, false);
  const optional = def.fields[key]?.optional ?? (def.optionalPorts ?? []).includes(key);
  pin.classList.toggle("optional", !out && optional);
  pin.setAttribute("aria-label", `${out ? "Output" : "Input"} ${name} · ${boundary?.group.title ?? def.name}`);
  const accepts = def.acceptedPortTypes?.[key];
  const labels = { image: "image", text: "text", number: "number", color: "color", boolean: "boolean" };
  const compatibleLabels = accepts?.map(type => labels[type] ?? type).join(" / ");
  pin.title = out ? (active ? "Drag to an input" : "Drag to an input or the canvas")
    : `Connect input${compatibleLabels ? ` (${compatibleLabels})` : ""} · ${active
      ? "drag the cable or right-click to disconnect" : "drag to an output or the canvas"}`;
  if (out) {
    if (samePort(pending, ref)) pin.classList.add("pending");
    pin.addEventListener("pointerdown", event => {
      if (event.button !== 0) return;
      wireDrag = { pointerId: event.pointerId, from: ref, search: !active,
        x: event.clientX, y: event.clientY, moved: false };
      pin.setPointerCapture(event.pointerId);
    });
  } else {
    if (!boundary && !active && !clusterPorts.has(node.type) && primitiveMode(node, key) && inputTypes(node, key).some(type => type !== "any")) {
      pin.title += " · double-clic pour ajouter une Primitive";
      pin.addEventListener("dblclick", () => {
        if (node.inputs[key]) return;
        if (nodes.length >= 100) {
          notice("A workflow can contain up to 100 nodes.", true);
          return;
        }
        const before = snapshot();
        const source = newNode("primitive", snapCoordinate(node.x - 285), snapCoordinate(node.y));
        nodes.push(source);
        if (!link({ node: source.id, port: "out" }, node, key)) {
          nodes.pop();
          return;
        }
        recordChange(before);
        select(source.id);
        redraw();
      });
    }
    pin.addEventListener("pointerdown", event => {
      if (event.button !== 0 || pending) return;
      const endpoints = active ? { from: connection(node.inputs[key]), origin: { node, key } }
        : { to: ref, search: true };
      wireDrag = { pointerId: event.pointerId, ...endpoints, x: event.clientX, y: event.clientY, moved: false };
      pin.setPointerCapture(event.pointerId);
    });
    pin.addEventListener("contextmenu", event => {
      event.preventDefault();
      if (!node.inputs[key] || (boundary && !boundary.wires.length)) return;
      const before = snapshot();
      delete node.inputs[key];
      recordChange(before);
      redraw();
    });
  }
  return pin;
}

function previewButton(node, key, name) {
  const preview = button("P", () => { select(node.id); render(node.id, false, key); }, "port-preview");
  const label = name ? `Preview ${name} · ${nodeDefinition(node).name}` : "Preview this node";
  preview.setAttribute("aria-label", label);
  preview.title = label;
  preview.disabled = missingNode(node) || nodeMode(node) === "mute";
  return preview;
}

function nodeActivation(node) {
  const active = !nodeMode(node);
  const inGroup = nodeInBypassedGroup(node);
  const label = inGroup ? "Controlled by the group" : active ? "Disable node" : "Enable node";
  const control = eyeButton(active, label, () => changeNodeModes([node], active ? "bypass" : null), "node-activation");
  control.disabled = inGroup || missingNode(node);
  return control;
}

function renderPort(node, key, name, out = false) {
  const row = element("div", `port-row ${out ? "out" : "in"}`);
  row.append(renderPin(node, key, name, out), element("span", "", name));
  if (out) row.append(previewButton(node, key, name));
  return row;
}

function summary(node) {
  const def = definitions[node.type];
  if (def.editor === "asset") {
    if (node.params.asset === null) return "No image";
    return node.params.asset && node.params.asset !== "demo" ? node.params.label ?? "Imported image" : "Sample image";
  }
  if (def.models) return node.params.engine || `Select ${def.models.label}`;
  return "";
}

function pickImage(node) {
  importImage(node, null);
}

async function browseDirectory(node) {
  const tab = activeTab;
  try {
    const response = await request("/api/directory/pick", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: node.params.path, kind: node.type })
    });
    const { path } = await response.json();
    if (!path || !tabHasNode(tab, node)) return;
    const before = snapshot(tab);
    node.params.path = path;
    recordChange(before, tab);
    if (tab === activeTab) redraw();
  } catch (error) {
    notice(error.message, true);
  }
}

const imageBatchCounts = new WeakMap();

function imageBatchCountKey(node) {
  return JSON.stringify([node.params.path, node.params.include_subfolders,
    node.inputs.directory ? revision : null]);
}

function updateImageBatchCount(node, actions) {
  if (!actions) return;
  const state = imageBatchCounts.get(node);
  const current = state?.key === imageBatchCountKey(node) ? state : null;
  actions.querySelector(".image-batch-count-button").disabled = Boolean(current?.busy);
  actions.querySelector("output").textContent = current?.busy ? "Counting…"
    : current?.count === undefined ? "" : `${current.count} ${current.count === 1 ? "image" : "images"}`;
}

function renderImageBatchFolderActions(node) {
  const actions = element("div", "image-batch-folder-actions");
  const browse = button("Browse…", () => browseDirectory(node));
  browse.disabled = Boolean(node.inputs.directory);
  const count = iconButton("Count images", "M10 3 6 21m12-18-4 18M4 9h17M2 15h17", async () => {
    const tab = activeTab;
    const state = { key: imageBatchCountKey(node), busy: true };
    imageBatchCounts.set(node, state);
    updateImageBatchCount(node, actions);
    try {
      const response = await request("/api/image-batch/count", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workflow: workflow(), target: qualifyNode(node.id) }),
      });
      state.count = (await response.json()).count;
    } catch (error) {
      if (tab === activeTab && imageBatchCounts.get(node) === state && state.key === imageBatchCountKey(node)) {
        notice(error.message, true);
      }
    } finally {
      state.busy = false;
      if (tab === activeTab && nodeById(node.id) === node) {
        updateImageBatchCount(node, nodeCard(node.id)?.querySelector(".image-batch-folder-actions"));
      }
    }
  }, "image-batch-count-button");
  actions.append(browse, element("output"), count);
  updateImageBatchCount(node, actions);
  return actions;
}

// Commit a confirmed Model Manager selection as a single native undo step.
function applyWorkflowModel(root, bindings, value) {
  if (!activeTab || workflow() !== root || !Array.isArray(bindings) || !bindings.length ||
      typeof value !== "string" || !value) return false;
  const byId = new Map([...graphNodes(root)].map(entry => [entry.id, entry.node]));
  const changes = new Map();
  for (const {node: id, type, field, row, before} of bindings) {
    const node = byId.get(id);
    if (!node || node.type !== type || node.mode === "mute" || node.mode === "bypass" ||
        node.inputs?.[field] || !node.params || (!Object.hasOwn(node.params, field) && !Object.hasOwn(nodeDefinition(node).fields || {}, field))) return false;
    const edits = changes.get(id) || new Map();
    if (row === null) {
      if ((node.params[field] ?? "") !== before) return false;
      edits.set(field, value);
    } else {
      if (type !== "model_only_lora_stack" || field !== "stack" || !Number.isInteger(row)) return false;
      const stack = JSON.parse(edits.get(field) ?? node.params[field] ?? "[]");
      const rows = Array.isArray(stack) ? stack : stack.rows;
      if (!Array.isArray(rows) || stack.stack_enabled === false) return false;
      if (!rows.length && row === 0 && before === "") rows.push({name: "", enabled: true, strength: 1});
      const entry = rows[row];
      if (!entry || entry.enabled === false || (entry.name ?? "") !== before) return false;
      if (entry.name !== value) delete entry.trigger_text;
      entry.name = value;
      edits.set(field, JSON.stringify(stack));
    }
    changes.set(id, edits);
  }
  // Validate every target before changing any of them, including repeated LoRA rows.
  const before = snapshot();
  const affected = new Set();
  for (const [id, edits] of changes) {
    const node = byId.get(id);
    for (const [field, next] of edits) node.params[field] = next;
    checkpointLists.delete(node);
    const parts = id.split("/");
    if (activeTab.path.every((part, i) => parts[i] === part) && parts.length > activeTab.path.length)
      affected.add(parts[activeTab.path.length]);
  }
  recordChange(before);
  invalidateDownstream([...affected]);
  redraw();
  updateViewer(activeTab);
  return true;
}

function getModelsFor(node) {
  const target = [...graphNodes(workflow())].find(entry => entry.node === node);
  if (!target) return;
  window.dispatchEvent(new CustomEvent("spaghui:get-models",
    {detail: {id: target.id, title: nodeDefinition(node).name}}));
}

function renderCheckpointPicker(node, host = node, caption = nodeDefinition(node).fields.path.label) {
  const tab = activeTab;
  const path = node.params.path ?? "";
  const kind = outputType(node, "out");
  const label = element("label", "checkpoint-picker");
  label.append(element("span", "", caption));
  const menu = element("select");
  menu.title = path;
  const fileName = path.split(/[\\/]/).pop();
  menu.append(element("option", "", fileName || `Choose ${caption.split(" · ").at(-1)}…`));
  menu.disabled = true;
  label.append(menu);
  const payload = { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind, path }) };
  const setPath = filename => {
    if (!tabHasNode(tab, node)) return;
    const before = snapshot(tab);
    node.params.path = filename;
    if (tab === activeTab && nodeById(host.id) === host) invalidateDownstream([host.id]);
    recordChange(before, tab);
    if (tab === activeTab) {
      redraw();
      updateViewer(tab);
    }
  };
  const browse = button("Browse…", async () => {
    try {
      const result = await (await request("/api/checkpoints/pick", payload)).json();
      if (result.path) setPath(result.path);
    } catch (error) { notice(error.message, true); }
  });
  label.append(browse);
  let listing = checkpointLists.get(node);
  if (listing?.path !== path) {
    const result = request("/api/checkpoints", payload).then(response => response.json());
    checkpointLists.set(node, listing = { path, result });
    result.catch(() => { if (checkpointLists.get(node)?.result === result) checkpointLists.delete(node); });
  }
  listing.result.then(({ directory, files, projectDefault, selected = fileName }) => {
    const entries = [...new Set(["", ...(selected ? [selected] : []), ...files])];
    menu.replaceChildren(...entries.map(name => {
      const option = element("option", "", name || (projectDefault ? `Choose ${caption.split(" · ").at(-1)}…` : "Use project models folder"));
      option.value = name;
      return option;
    }));
    menu.value = selected;
    menu.title = projectDefault ? directory : path;
    const get = new Option("Get models…", "");
    if (nodeDefinition(node).modelLoader) menu.append(get);
    menu.disabled = !files.length && !selected && !get.parentNode;
    menu.addEventListener("change", () => {
      if (menu.selectedOptions[0] === get) {
        menu.value = selected;
        getModelsFor(node);
        return;
      }
      const selected = menu.value;
      setPath(selected && !projectDefault ? `${directory}/${selected}` : selected);
    });
  }).catch(error => { menu.title = error.message; });
  return label;
}

function loraInfo(name) {
  return request("/api/loras/info?" + new URLSearchParams({ name })).then(response => response.json());
}

async function chooseLora(current) {
  const dialog = element("dialog", "lora-picker");
  dialog.setAttribute("aria-label", "Choose a LoRA");
  const search = element("input");
  search.type = "search";
  search.placeholder = "Search models/loras…";
  search.setAttribute("aria-label", "Search LoRAs");
  const matches = element("div", "lora-matches");
  const controls = element("div", "dialog-actions");
  const result = new Promise(resolve => {
    const choose = name => { resolve(name); dialog.close(); };
    const browse = button("Browse…", async () => {
      browse.disabled = true;
      try {
        const response = await request("/api/loras/pick", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path: current }),
        });
        const { path } = await response.json();
        if (path && dialog.open) choose(path);
      } catch (error) { notice(error.message, true); }
      finally { browse.disabled = false; }
    });
    controls.append(browse, button("Cancel", () => dialog.close()));
    dialog.addEventListener("close", () => { dialog.remove(); resolve(null); }, { once: true });
    dialog.append(element("h2", "", "Choose a LoRA"), search, matches, controls);
    document.body.append(dialog);
    dialog.showModal();
    search.focus();
    matches.textContent = "Loading LoRAs…";
    request("/api/loras").then(response => response.json()).then(({ files }) => {
      const filter = () => {
        const query = search.value.trim().toLowerCase();
        const found = files.filter(name => name.toLowerCase().includes(query)).slice(0, 100);
        matches.replaceChildren(...found.map(name => button(name, () => choose(name))));
        if (!found.length) matches.append(element("p", "hint", "No matching LoRAs in models/loras."));
        return found;
      };
      search.addEventListener("input", filter);
      search.addEventListener("keydown", event => {
        if (event.key === "Enter") {
          const [first] = filter();
          if (first) choose(first);
        }
      });
      filter();
    }).catch(error => { matches.textContent = error.message; });
  });
  return result;
}

function renderLoraStack(node) {
  const tab = activeTab;
  const panel = element("div", "lora-stack");
  let raw;
  try { raw = JSON.parse(node.params.stack); }
  catch { raw = null; }
  const state = { stack_enabled: raw?.stack_enabled !== false,
    rows: (Array.isArray(raw) ? raw : Array.isArray(raw?.rows) ? raw.rows : [])
      .filter(row => row && typeof row === "object" && !Array.isArray(row)) };
  const details = new Map();
  const readInfo = name => {
    if (!details.has(name)) details.set(name, loraInfo(name));
    return details.get(name);
  };
  const commit = (refresh = true) => {
    if (!tabHasNode(tab, node)) return;
    const before = snapshot(tab);
    node.params.stack = JSON.stringify(state);
    if (tab === activeTab) invalidateDownstream([node.id]);
    recordChange(before, tab);
    if (refresh && tab === activeTab) redraw();
  };
  const copy = button("Copy triggers", async () => {
    try {
      const seen = new Set();
      const active = state.rows.filter(row => row.enabled !== false && row.name);
      const triggers = await Promise.all(active.map(async row =>
        typeof row.trigger_text === "string" ? row.trigger_text : (await readInfo(row.name)).trigger));
      const unique = triggers.flatMap(trigger => trigger.split(/\r?\n/))
        .filter(line => !line.trimStart().startsWith("#"))
        .flatMap(line => line.split(",")).map(word => word.trim().replace(/\s+/g, " "))
        .filter(word => {
          const key = word.toLowerCase();
          if (!key || seen.has(key)) return false;
          seen.add(key);
          return true;
        });
      if (!unique.length) { notice("The stack has no trigger words."); return; }
      await navigator.clipboard.writeText(unique.join(", "));
      notice("LoRA triggers copied.");
    } catch (error) { notice(error.message, true); }
  });
  copy.disabled = !state.stack_enabled || !state.rows.some(row => row.enabled !== false && row.name);
  const bypass = element("label", "lora-bypass");
  const bypassCheckbox = element("input");
  bypassCheckbox.type = "checkbox";
  bypassCheckbox.checked = !state.stack_enabled;
  bypassCheckbox.addEventListener("change", () => { state.stack_enabled = !bypassCheckbox.checked; commit(); });
  bypass.append(bypassCheckbox, element("span", "", "Bypass stack"));
  const controls = element("div", "lora-controls");
  controls.append(bypass, copy, button("+ Add LoRA", () => {
    state.rows.push({ name: "", enabled: true, strength: 1 });
    commit();
  }));
  panel.append(controls);
  for (const [index, row] of state.rows.entries()) {
    const section = element("div", "lora-row");
    const header = element("div", "lora-row-header");
    const enabled = element("input");
    enabled.type = "checkbox";
    enabled.checked = row.enabled !== false;
    enabled.setAttribute("aria-label", `Enable LoRA ${index + 1}`);
    enabled.addEventListener("change", () => { row.enabled = enabled.checked; commit(); });
    const name = typeof row.name === "string" ? row.name : "";
    const selectFile = button(name.split(/[\\/]/).pop() || "Choose a LoRA…", async () => {
      const before = node.params.stack;
      const next = await chooseLora(name);
      if (!next || next === name || node.params.stack !== before) return;
      row.name = next;
      delete row.trigger_text;
      commit();
    }, "lora-file");
    selectFile.title = name;
    const move = (caption, label, offset) => {
      const destination = index + offset;
      const action = button(caption, () => {
        state.rows.splice(index, 1);
        state.rows.splice(destination, 0, row);
        commit();
      });
      action.setAttribute("aria-label", label);
      action.title = label;
      action.disabled = destination < 0 || destination >= state.rows.length;
      return action;
    };
    const remove = button("×", () => { state.rows.splice(index, 1); commit(); });
    remove.setAttribute("aria-label", "Remove LoRA");
    remove.title = "Remove LoRA";
    header.append(enabled, selectFile, move("↑", "Move LoRA up", -1), move("↓", "Move LoRA down", 1), remove);
    const strength = element("div", "lora-strength");
    const range = element("input");
    const number = element("input");
    range.type = "range";
    number.type = "number";
    const value = Number.isFinite(row.strength) ? Math.max(-1, Math.min(2, row.strength)) : 1;
    for (const input of [range, number]) {
      input.min = "-1";
      input.max = "2";
      input.step = "0.01";
      input.value = value;
      input.setAttribute("aria-label", input === range ? "LoRA strength slider" : "LoRA strength");
      const update = next => {
        range.value = number.value = next;
        row.strength = next;
        commit(false);
      };
      input.addEventListener("change", () => update(input.value && Number.isFinite(input.valueAsNumber)
        ? Math.max(-1, Math.min(2, input.valueAsNumber)) : value));
      input.addEventListener("dblclick", () => update(1));
    }
    range.addEventListener("input", () => { number.value = range.value; });
    number.addEventListener("input", () => { range.value = number.value; });
    strength.append(element("span", "", "Strength"), range, number);
    const trigger = element("div", "lora-trigger");
    const words = element("input");
    words.type = "text";
    words.placeholder = "Trigger words";
    words.setAttribute("aria-label", "Trigger words");
    words.value = row.trigger_text ?? "";
    words.disabled = !name;
    const source = element("small", "hint", typeof row.trigger_text === "string" ? "Manual" : "");
    const reset = button("Reset", () => { delete row.trigger_text; commit(); });
    reset.title = "Restore automatic triggers";
    reset.disabled = typeof row.trigger_text !== "string";
    words.addEventListener("change", () => {
      row.trigger_text = words.value;
      source.textContent = "Manual";
      reset.disabled = false;
      commit(false);
    });
    trigger.append(words, source, reset);
    section.append(header, strength, trigger);
    panel.append(section);
    if (name) readInfo(name).then(info => {
      if (typeof row.trigger_text !== "string") {
        words.value = info.trigger;
        source.textContent = info.source;
      }
      if (info.preview && section.isConnected) {
        const url = "/api/loras/preview?" + new URLSearchParams({ name });
        const image = element("img", "lora-thumbnail");
        image.src = url;
        image.alt = "LoRA preview";
        section.insertBefore(image, strength);
        drawWires();
      }
    }).catch(error => { selectFile.title = error.message; });
  }
  return panel;
}

async function importImage(node, file, tab = activeTab) {
  if (!file && assetUploads.has(node)) return;
  const token = {};
  assetUploads.set(node, token);
  const isCurrent = () => tabHasNode(tab, node) &&
    assetUploads.get(node) === token;
  if (file) notice(`Importing ${file.name}…`);
  try {
    const response = await request(file ? "/api/assets" : "/api/assets/pick", file ? {
      method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file
    } : { method: "POST" });
    const { asset, label = file?.name, directory } = await response.json();
    if (!asset || !isCurrent()) return;
    const before = snapshot(tab);
    Object.assign(node.params, { asset, label });
    if (directory) node.params.directory = directory;
    else delete node.params.directory;
    recordChange(before, tab);
    if (tab === activeTab) redraw();
    notice(`Imported ${label}.`);
  } catch (error) {
    if (isCurrent()) notice(error.message, true);
  } finally {
    if (assetUploads.get(node) === token) assetUploads.delete(node);
  }
}

imagePicker.addEventListener("change", () => {
  const file = imagePicker.files[0];
  if (file && imagePickerNode) importImage(imagePickerNode.node, file, imagePickerNode.tab);
  imagePicker.value = "";
  imagePickerNode = null;
});

function closeImageMenu() {
  imageMenu?.remove();
  imageMenu = null;
}

function openMaskPro(source, editor) {
  if (nodeById(source.id) !== source) return;
  if (!editor) {
    if (nodes.length >= 100) {
      notice("A workflow can contain up to 100 nodes.", true);
      return;
    }
    const before = snapshot();
    const bounds = nodeBounds(source);
    const x = snapCoordinate(bounds.x + bounds.width + 54);
    let y = snapCoordinate(bounds.y);
    // Keep the new card beside the source, below any nodes already in its way.
    const occupied = nodes.filter(item => !clusterPorts.has(item.type)).map(nodeBounds)
      .filter(box => box.x < x + 330 && box.x + box.width > x - 20)
      .sort((a, b) => a.y - b.y);
    for (const box of occupied) {
      if (box.y < y + 540 && box.y + box.height > y - 20) y = snapCoordinate(box.y + box.height + 36);
    }
    editor = newNode("orion4d_maskpro", x, y);
    editor.width = 310;
    editor.params.preview_mode = "rgba";
    editor.inputs = { image: source.id, mask: { node: source.id, port: "out_mask" } };
    nodes.push(editor);
    recordChange(before);
    redraw();
  } else if (editor.collapsed) {
    const before = snapshot();
    delete editor.collapsed;
    recordChange(before);
    redraw();
  }
  select(editor.id);
  // Keep the click synchronous so the browser allows the editor popup.
  const edit = nodeCard(editor.id)?.querySelector('[data-action="edit-mask"]');
  if (edit) edit.click();
  else notice("The MaskPro editor is unavailable.", true);
}

function openImageMenu(event, url, source) {
  event.preventDefault();
  closeImageMenu();
  closeNodeMenu();
  const menu = element("div", "node-menu image-menu");
  const copy = button("Copy Image", async () => {
    try {
      try {
        if (!navigator.clipboard?.write || !window.ClipboardItem) throw new Error();
        const png = request(url).then(response => response.blob());
        await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
      } catch {
        const asset = url === "/demo.png" ? "demo" : url.split("/")[3];
        await request(`/api/assets/${asset}/clipboard`, { method: "POST" });
      }
      notice("Image copied.");
    } catch (error) {
      notice(`Could not copy image · ${error.message}`, true);
    }
  });
  const open = element("a", "", "Open");
  open.href = url;
  open.target = "_blank";
  open.rel = "noopener";
  menu.append(copy, open);
  if (source.type === "source" && nodeWeb.has("orion4d_maskpro")) {
    const linked = nodes.filter(node => {
      const input = connection(node.inputs.image);
      return node.type === "orion4d_maskpro" && input?.node === source.id && input.port === "out";
    });
    if (linked.length <= 1) {
      menu.append(button("Open in MaskPro", () => openMaskPro(source, linked[0])));
    } else {
      linked.forEach((node, i) => menu.append(button(`Open in MaskPro ${i + 1}${node.title ? " · " + node.title : ""}`,
        () => openMaskPro(source, node))));
    }
  }
  menu.addEventListener("click", () => setTimeout(closeImageMenu, 0));
  document.body.append(menu);
  imageMenu = menu;
  setBoxPosition(menu, Math.min(event.clientX, innerWidth - menu.offsetWidth - 6),
    Math.min(event.clientY, innerHeight - menu.offsetHeight - 6));
  copy.focus();
}

function renderAsset(node) {
  const asset = node.params.asset;
  const imported = Boolean(asset && asset !== "demo");
  const src = imported ? `/api/assets/${encodeURIComponent(asset)}/preview` : "/demo.png";
  const label = summary(node);
  const panel = element("div", "asset-panel");
  const open = button("", () => { select(node.id); pickImage(node); }, "asset-preview");
  open.setAttribute("aria-label", `Import Image · ${label}`);
  open.title = "Drop an image or click to browse";
  let img = thumbnails.get(node);
  if (!img) {
    img = element("img");
    img.draggable = false;
    img.addEventListener("error", () => img.classList.add("unavailable"));
    img.addEventListener("load", () => img.classList.remove("unavailable"));
    thumbnails.set(node, img);
  }
  img.alt = label;
  open.append(element("span", "asset-fallback", asset === null ? "Drop an image" : "Preview unavailable"));
  if (asset !== null) {
    if (img.getAttribute("src") !== src) img.src = src;
    open.append(img);
    open.addEventListener("contextmenu", event => {
      if (img.naturalWidth) openImageMenu(event, imported ? `/api/assets/${encodeURIComponent(asset)}/image` : src, node);
    });
  }
  const filename = element("div", "asset-filename", label);
  filename.title = label;
  panel.append(open, filename, button("Upload from browser", () => {
    imagePickerNode = { node, tab: activeTab };
    imagePicker.click();
  }, "asset-hint browser-image-picker"));
  return panel;
}

function renderInlinePreview(node) {
  const panel = element("div", "asset-panel");
  const tab = activeTab;
  const id = qualifyNode(node.id);
  const preview = tab.previews.get(id);
  const state = previewViews.get(node) ?? { zoom: 1, x: .5, y: .5 };
  previewViews.set(node, state);
  if (preview?.batch) {
    renderPreviewBatch(panel, tab, id, preview.batch, state);
    return panel;
  }
  if (preview?.url) {
    // The full-size image keeps the same address from one run to the next: the browser would
    // reuse the first one it loaded. The preview's own blob id makes the address unique.
    const original = preview.cached
      ? `${previewURL(tab, id, "image")}?v=${encodeURIComponent(preview.url.slice(preview.url.lastIndexOf("/") + 1))}`
      : null;
    const { frame, zoom } = zoomablePreview(preview.url, original, "Rendered image", state);
    const controls = element("div", "preview-controls");
    controls.append(zoom);
    if (preview.size) controls.append(element("div", "asset-filename", preview.size));
    panel.append(frame, controls);
  } else {
    const frame = element("div", "asset-preview inline-preview");
    frame.append(element("span", "asset-fallback",
      preview?.empty ? "The image batch is empty." : "Run the workflow to show the image."));
    panel.append(frame);
  }
  return panel;
}

function renderAudioPlayer(node, imported = false) {
  const panel = element("div", "asset-panel");
  const preview = imported
    ? { url: node.params.file ? `/api/audio/${encodeURIComponent(node.params.file)}/preview` : "" }
    : activeTab.previews.get(qualifyNode(node.id));
  if (!preview?.url) {
    if (!imported && node.inputs.audio) panel.append(button("Load preview", () => render(node.id)));
    else panel.append(element("span", "asset-hint", imported ? "Choose an audio file." : "Connect an audio output."));
    return panel;
  }
  const audio = element("audio", "node-audio");
  audio.controls = true;
  audio.preload = "metadata";
  audio.setAttribute("aria-label", imported ? "Play the imported audio" : "Play the audio result");
  const status = element("span", "asset-hint", preview.size ?? "");
  status.setAttribute("role", "status");
  status.hidden = !preview.size;
  audio.addEventListener("error", async () => {
    status.hidden = false;
    status.textContent = "Could not play this audio.";
    if (imported) {
      try { await request(preview.url, { headers: { Range: "bytes=0-0" } }); }
      catch (error) { status.textContent = error.message; }
    }
  }, { once: true });
  audio.src = preview.url;
  panel.append(audio, status);
  return panel;
}

function renderPreviewBatch(panel, tab, id, batch, state) {
  const pageSize = 9;
  let frame;
  const display = element("div", "batch-display");
  const controls = element("div", "batch-controls");
  const counter = element("span", "batch-counter");
  counter.setAttribute("aria-live", "polite");
  const go = direction => {
    const step = batch.grid ? pageSize : 1;
    const first = Math.floor(batch.index / step) * step;
    batch.index = Math.max(0, Math.min(batch.length - 1, first + direction * step));
    draw();
  };
  const previous = button("‹", () => go(-1));
  const next = button("›", () => go(1));
  const mode = button("", () => { batch.grid = !batch.grid; draw(); });
  controls.append(previous, counter, next, mode);
  panel.append(display, controls);
  batchNavigators.set(panel, direction => go(direction));
  display.addEventListener("dblclick", event => {
    if (event.target.closest(".preview-controls")) return;
    openPreviewFullscreen(previewURL(tab, id, "image", { ...batch }), `Image ${batch.index + 1} of ${batch.length}`,
      direction => {
        const index = Math.max(0, Math.min(batch.length - 1, batch.index + direction));
        if (index === batch.index) return null;
        batch.index = index;
        batch.grid = false;
        draw();
        return previewURL(tab, id, "image", { ...batch });
      });
  });
  panel.addEventListener("keydown", event => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    event.stopPropagation();
    if (event.key === "ArrowLeft" && !previous.disabled) go(-1);
    if (event.key === "ArrowRight" && !next.disabled) go(1);
  });

  function draw() {
    const first = Math.floor(batch.index / pageSize) * pageSize;
    const end = Math.min(first + pageSize, batch.length);
    if (frame) viewportResize.unobserve(frame);
    if (batch.grid) {
      frame = element("div", "asset-preview inline-preview");
      const grid = element("div", "batch-tiles");
      for (let index = first; index < end; index++) {
        const thumb = button("", () => {
          batch.index = index;
          batch.grid = false;
          draw();
          mode.focus();
        });
        thumb.setAttribute("aria-label", `View image ${index + 1} of ${batch.length}`);
        thumb.setAttribute("aria-current", String(index === batch.index));
        const image = element("img");
        image.src = previewURL(tab, id, "tile", { ...batch, index });
        image.alt = "";
        thumb.append(image);
        grid.append(thumb);
      }
      frame.append(grid);
      display.replaceChildren(frame);
      counter.textContent = `${first + 1}–${end} / ${batch.total ?? batch.length}`;
    } else {
      const item = { ...batch };
      const view = zoomablePreview(previewURL(tab, id, "thumbnail", item), previewURL(tab, id, "image", item),
        `Image ${item.index + 1} of ${item.length}`, state);
      frame = view.frame;
      const zoomRow = element("div", "preview-controls");
      zoomRow.append(view.zoom);
      display.replaceChildren(frame, zoomRow);
      counter.textContent = `${batch.index + 1} / ${batch.total ?? batch.length}`;
    }
    previous.disabled = batch.grid ? first === 0 : batch.index === 0;
    next.disabled = batch.grid ? end === batch.length : batch.index === batch.length - 1;
    previous.setAttribute("aria-label", batch.grid ? "Previous page" : "Previous image");
    next.setAttribute("aria-label", batch.grid ? "Next page" : "Next image");
    mode.textContent = batch.grid ? "Single" : "Grid";
    mode.setAttribute("aria-label", batch.grid ? "View selected image" : "Show thumbnail grid");
  }
  draw();
}

const previewViews = new WeakMap();
const batchNavigators = new WeakMap();

// Full-screen view of a preview image. ← → change image in a batch; Esc or double-click closes.
function openPreviewFullscreen(url, alt, navigate) {
  const overlay = element("div", "preview-fullscreen");
  const image = element("img");
  image.alt = alt;
  image.draggable = false;
  image.src = url;
  overlay.append(image);
  overlay.tabIndex = -1;
  overlay.title = "Double-click or press Esc to close";
  const close = () => {
    if (document.fullscreenElement === overlay) document.exitFullscreen().catch(() => {});
    overlay.remove();
  };
  overlay.addEventListener("dblclick", close);
  overlay.addEventListener("fullscreenchange", () => { if (document.fullscreenElement !== overlay) overlay.remove(); });
  overlay.addEventListener("keydown", event => {
    event.stopPropagation();
    if (event.key === "Escape") {
      event.preventDefault();
      close();
    } else if (navigate && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      event.preventDefault();
      const next = navigate(event.key === "ArrowLeft" ? -1 : 1);
      if (next) image.src = next;
    }
  });
  document.body.append(overlay);
  overlay.focus();
  overlay.requestFullscreen?.().catch(() => {});
}
const comparerViews = new WeakMap();
const viewportLayouts = new WeakMap();
const viewportResize = new ResizeObserver(entries => {
  for (const { target } of entries) viewportLayouts.get(target)?.();
});

function wheelZoomFactor(event, pageHeight) {
  const unit = event.deltaMode === 1 ? 32 : event.deltaMode === 2 ? pageHeight : 1;
  const amount = -.0009 * event.deltaY * unit;
  return Math.exp(Math.max(-.105, Math.min(.105, amount)));
}

function imageViewport(frame, state, getImages, { label, align, loadOriginal } = {}) {
  frame.classList.add("image-viewport");
  frame.title = "Scroll to zoom. Use the Hand tool or hold Shift and drag to pan.";
  const controls = element("div", "image-zoom");
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", label);
  const minus = button("−", () => zoomAt(1 / 1.25));
  const plus = button("＋", () => zoomAt(1.25));
  minus.title = minus.ariaLabel = "Zoom out";
  plus.title = plus.ariaLabel = "Zoom in";
  const level = element("span", "image-zoom-scale", "100%");
  level.title = "Zoom relative to fit";
  const fit = button("Fit", () => {
    Object.assign(state, { zoom: 1, x: .5, y: .5 });
    layout();
  });
  fit.title = "Reset zoom and center the view";
  const hand = iconButton("Hand tool", "M18 11V7a1.5 1.5 0 0 0-3 0v4m0-4V5a1.5 1.5 0 0 0-3 0v6m0-6V4a1.5 1.5 0 0 0-3 0v9l-2-2a1.8 1.8 0 0 0-2.6 2.5l4.3 5.2A6 6 0 0 0 13.3 21H15a6 6 0 0 0 6-6v-4a1.5 1.5 0 0 0-3 0", () => {
    state.hand = !state.hand;
    layout();
  }, "image-hand");
  hand.title = "Hand tool · Drag to pan the image";
  controls.append(minus, level, plus, fit, hand);

  function geometry() {
    const images = getImages();
    const viewportWidth = frame.clientWidth;
    const viewportHeight = frame.clientHeight;
    if (images.some(image => !image.naturalWidth) || !viewportWidth || !viewportHeight) return null;
    let width = Math.max(...images.map(image => image.naturalWidth));
    let height = Math.max(...images.map(image => image.naturalHeight));
    const aligned = align?.();
    if (aligned) {
      const reference = images.reduce((largest, image) => image.naturalWidth * image.naturalHeight >
        largest.naturalWidth * largest.naturalHeight ? image : largest);
      ({ naturalWidth: width, naturalHeight: height } = reference);
    }
    const fitted = Math.min(viewportWidth / width, viewportHeight / height);
    return { images, aligned, width, height, viewportWidth, viewportHeight, fitted, maxZoom: Math.max(8, 2 / fitted) };
  }

  function layout() {
    const bounds = geometry();
    frame.classList.toggle("has-image-geometry", Boolean(bounds));
    hand.setAttribute("aria-pressed", String(Boolean(state.hand)));
    hand.disabled = !bounds;
    if (!bounds) {
      frame.classList.remove("hand-pan");
      minus.disabled = plus.disabled = fit.disabled = true;
      return;
    }
    const { images, aligned, width, height, viewportWidth, viewportHeight, fitted, maxZoom } = bounds;
    state.zoom = Math.min(state.zoom, maxZoom);
    minus.disabled = fit.disabled = state.zoom === 1;
    plus.disabled = state.zoom >= maxZoom;
    const scale = fitted * state.zoom;
    const marginX = Math.min(.5, viewportWidth / (2 * width * scale));
    const marginY = Math.min(.5, viewportHeight / (2 * height * scale));
    frame.classList.toggle("hand-pan", Boolean(state.hand) && (marginX < .5 || marginY < .5));
    state.x = Math.max(marginX, Math.min(1 - marginX, state.x));
    state.y = Math.max(marginY, Math.min(1 - marginY, state.y));
    for (const image of images) {
      const fitScale = aligned ? Math.min(width / image.naturalWidth, height / image.naturalHeight) : 1;
      const w = image.naturalWidth * scale * fitScale;
      const h = image.naturalHeight * scale * fitScale;
      Object.assign(image.style, { width: w + "px", height: h + "px",
        left: (viewportWidth - w) / 2 + (.5 - state.x) * width * scale + "px",
        top: (viewportHeight - h) / 2 + (.5 - state.y) * height * scale + "px" });
    }
    level.textContent = Math.round(state.zoom * 100) + "%";
    if (state.zoom > 1) loadOriginal?.();
  }

  function zoomAt(factor, x = .5, y = .5) {
    const bounds = geometry();
    if (!bounds) return;
    const next = Math.max(1, Math.min(bounds.maxZoom, state.zoom * factor));
    const delta = (1 / state.zoom - 1 / next) / bounds.fitted;
    state.x += (x - .5) * bounds.viewportWidth * delta / bounds.width;
    state.y += (y - .5) * bounds.viewportHeight * delta / bounds.height;
    state.zoom = next;
    layout();
  }

  frame.addEventListener("wheel", event => {
    event.preventDefault();
    event.stopPropagation();
    const rect = frame.getBoundingClientRect();
    zoomAt(wheelZoomFactor(event, rect.height),
      (event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height);
  }, { passive: false });

  let pan = null;
  frame.addEventListener("pointerdown", event => {
    const wantsPan = event.button === 1 || (event.button === 0 && (state.hand || event.shiftKey));
    if (pan || !wantsPan || state.zoom <= 1 || spaceDown || eyedropper || event.altKey || event.ctrlKey) return;
    const bounds = geometry();
    if (!bounds) return;
    event.preventDefault();
    event.stopPropagation();
    const rect = frame.getBoundingClientRect();
    const scale = bounds.fitted * state.zoom;
    pan = { id: event.pointerId, left: event.clientX, top: event.clientY, x: state.x, y: state.y,
      perX: bounds.viewportWidth / (rect.width * bounds.width * scale),
      perY: bounds.viewportHeight / (rect.height * bounds.height * scale) };
    frame.setPointerCapture(event.pointerId);
    frame.classList.add("panning");
  }, true);
  frame.addEventListener("pointermove", event => {
    if (event.pointerId !== pan?.id) return;
    state.x = pan.x - (event.clientX - pan.left) * pan.perX;
    state.y = pan.y - (event.clientY - pan.top) * pan.perY;
    layout();
  });
  frame.addEventListener("lostpointercapture", () => { pan = null; frame.classList.remove("panning"); });
  viewportLayouts.set(frame, layout);
  viewportResize.observe(frame);
  layout();
  return { controls, layout };
}

function zoomablePreview(source, original, alt, state) {
  const frame = element("div", "asset-preview inline-preview");
  let image = element("img");
  image.alt = alt;
  image.draggable = false;
  frame.append(image);
  const fullscreen = original ?? source;
  frame.addEventListener("dblclick", () => {
    if (!frame.closest(".batch-display")) openPreviewFullscreen(fullscreen, alt);
  });

  const viewport = imageViewport(frame, state, () => [image], {
    label: "Preview zoom",
    loadOriginal() {
      if (!original) return;
      const full = element("img");
      full.alt = alt;
      full.draggable = false;
      full.addEventListener("load", () => {
        if (!frame.isConnected) return;
        image.replaceWith(full);
        image = full;
        viewport.layout();
      }, { once: true });
      full.src = original;
      original = null;
    },
  });
  image.addEventListener("load", viewport.layout);
  image.src = source;
  return { frame, zoom: viewport.controls };
}

function comparisonImageUrl(image) {
  return typeof image === "string" ? `data:image/png;base64,${image}` : URL.createObjectURL(image);
}

function releasePreview(preview) {
  if (preview?.url) URL.revokeObjectURL(preview.url);
  for (const url of preview?.comparison ?? []) {
    if (url.startsWith("blob:")) URL.revokeObjectURL(url);
  }
}

function renderImageComparison(node) {
  const result = activeTab.previews.get(qualifyNode(node.id))?.comparison;
  const panel = element("div", "asset-panel");
  const frame = element("div", "asset-preview comparer-stage");
  panel.append(frame);
  if (!result) {
    if (node.inputs.image_a && node.inputs.image_b) {
      const run = button("Run comparison", () => render(node.id));
      run.disabled = Boolean(nodeMode(node));
      frame.append(run);
    } else {
      frame.append(element("span", "asset-fallback", "Connect Image A and Image B."));
    }
    return panel;
  }
  const state = comparerViews.get(node) ?? { split: 50, mode: "slide", swap: false, showB: false,
    zoom: 1, x: .5, y: .5 };
  comparerViews.set(node, state);
  const layers = [];
  const images = [];
  for (const index of result.keys()) {
    const layer = element("div", "comparer-layer");
    const image = element("img");
    image.alt = index ? "Image B" : "Image A";
    image.draggable = false;
    images.push(image);
    layers.push(layer);
    layer.append(image);
    frame.append(layer);
  }
  const slider = element("input", "comparer-slider");
  slider.type = "range";
  slider.max = "100";
  slider.value = state.split;
  slider.setAttribute("aria-label", "Divider between images A and B");
  const divider = element("span", "comparer-divider");
  const toggle = button("", () => {
    state.showB = !state.showB;
    update();
  }, "comparer-toggle");
  const mode = button("", () => {
    state.mode = state.mode === "slide" ? "toggle" : "slide";
    update();
  });
  const swap = button("Swap A and B", () => {
    state.swap = !state.swap;
    update();
  });
  const controls = element("div", "comparer-controls");
  const status = element("span", "asset-hint");
  const viewport = imageViewport(frame, state, () => images, {
    label: "Comparison zoom", align: () => node.alignImages === true,
  });
  const align = button("Match size", () => {
    const before = snapshot();
    if (node.alignImages) delete node.alignImages;
    else node.alignImages = true;
    align.setAttribute("aria-pressed", String(node.alignImages === true));
    viewport.layout();
    recordChange(before);
  });
  align.title = "Align the images to a common size while preserving their aspect ratios";
  align.setAttribute("aria-pressed", String(node.alignImages === true));
  controls.append(mode, swap, align, viewport.controls, status);
  for (const [index, image] of images.entries()) {
    image.addEventListener("load", viewport.layout);
    image.src = result[index];
  }

  function update() {
    const wipe = state.mode === "slide";
    const showing = state.showB !== state.swap;
    frame.style.setProperty("--split", `${wipe ? state.split : state.showB ? 0 : 100}%`);
    slider.hidden = divider.hidden = !wipe;
    toggle.hidden = wipe;
    mode.textContent = wipe ? "Slider" : "Toggle";
    mode.setAttribute("aria-label", wipe ? "Switch to toggle mode" : "Switch to slider mode");
    toggle.setAttribute("aria-label", showing ? "Show image A" : "Show image B");
    for (const [index, layer] of layers.entries()) {
      layer.classList.toggle("comparer-a", Boolean(index) === state.swap);
      layer.classList.toggle("comparer-b", Boolean(index) !== state.swap);
    }
    status.textContent = wipe ? (state.swap ? "B / A" : "A / B") : (showing ? "Image B" : "Image A");
  }
  slider.addEventListener("input", () => {
    state.split = Number(slider.value);
    update();
  });
  update();
  frame.append(divider, slider, toggle);
  panel.append(controls);
  return panel;
}

function renderPreviewExport(node) {
  const action = iconButton("Export this preview as PNG", "M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
    () => render(node.id, true, "out"), "node-export");
  action.disabled = !activeTab.previews.get(qualifyNode(node.id))?.url;
  return action;
}

function previewURL(tab, id, variant, item) {
  const path = `/api/previews/${tab.root.cacheId}/${id}/${variant}`;
  return item ? `${path}?${new URLSearchParams({ index: item.index,
    ...(item.revision ? { revision: item.revision } : {}) })}` : path;
}

function batchFrom(response) {
  const length = Number(response.headers.get("X-Series-Length"));
  const revision = response.headers.get("X-Preview-Revision");
  const total = Number(response.headers.get("X-Series-Total")) || length;
  const index = Number(response.headers.get("X-Preview-Index")) || 0;
  if (revision && Number.isSafeInteger(length) && length > 0 && total > 1) {
    return { length, total, revision, index, grid: true };
  }
}

async function readCachedPreview(tab, id, { save = false, view = false, latest = false, port = "out" } = {}) {
  const cacheId = tab.root.cacheId;
  const isMask = port === "out_mask";
  const variant = save ? (isMask ? "mask" : "image") : (isMask ? "mask-thumbnail" : "thumbnail");
  const previous = tab.previews.get(id);
  const item = latest ? { index: -1 } : !isMask && (save || view) && previous?.batch ? { ...previous.batch } : null;
  const response = await request(previewURL(tab, id, variant, item));
  const image = await response.blob();
  if (!tabs.includes(tab) || tab.root.cacheId !== cacheId) return;
  if (save) {
    const name = item ? `spaghui-preview-${item.index + 1}.png`
      : isMask ? "spaghui-mask.png" : "spaghui-preview.png";
    download(image, name);
    notice("Cached PNG exported.");
    return;
  }
  if (tab.previews.get(id) !== previous) return;
  const dimensions = response.headers.get("X-Image-Size")?.replace("x", "×");
  const batch = batchFrom(response);
  if (batch && latest) batch.grid = false;
  const size = batch ? `${dimensions} · ${batch.index + 1} / ${batch.total}` : dimensions;
  if (!isMask && (!batch || batch.revision !== previous?.batch?.revision ||
      batch.length !== previous?.batch?.length || latest)) {
    releasePreview(previous);
    tab.previews.set(id, { url: URL.createObjectURL(image), size, batch, cached: true });
  }
  if (view) {
    if (tab.viewer?.url) URL.revokeObjectURL(tab.viewer.url);
    tab.viewer = { node: id, port, url: URL.createObjectURL(image), size, image: true };
  }
}

async function restoreCachedPreviews(tab, targets = null) {
  const cacheId = tab.root.cacheId;
  const restore = async () => {
    if (!tabs.includes(tab) || tab.root.cacheId !== cacheId) return;
    const entries = [...graphNodes(tab.root)].filter(({ id, node }) =>
      definitions[node.type]?.editor === "preview" && (!targets || targets.get(id) === node.type));
    if (!entries.length) return;
    await Promise.allSettled(entries.map(({ id }) => readCachedPreview(tab, id)));
    if (tab === activeTab && tab.previews.size) redraw();
  };
  const refresh = (tab.previewRefresh ?? Promise.resolve()).then(restore, restore);
  tab.previewRefresh = refresh;
  try {
    await refresh;
  } finally {
    if (tab.previewRefresh === refresh) delete tab.previewRefresh;
  }
}

function renderPreviewCacheActions(node) {
  const controls = element("div", "node-local-actions");
  const cacheAction = async paste => {
    const tab = activeTab;
    const id = qualifyNode(node.id);
    try {
      if (paste) {
        const items = await navigator.clipboard.read();
        const item = items.find(entry => entry.types.some(type => type.startsWith("image/")));
        if (!item) throw new Error("The clipboard does not contain an image.");
        const body = await item.getType(item.types.find(type => type.startsWith("image/")));
        await request(previewURL(tab, id, "paste"), { method: "POST", body,
          headers: { "Content-Type": "application/octet-stream" } });
        await readCachedPreview(tab, id);
      } else {
        await request(previewURL(tab, id, "clear"), { method: "POST" });
        const old = tab.previews.get(id);
        if (old?.url) URL.revokeObjectURL(old.url);
        tab.previews.delete(id);
        if (tab.viewer?.node === id) {
          if (tab.viewer.url) URL.revokeObjectURL(tab.viewer.url);
          tab.viewer = null;
        }
      }
      if (tab === activeTab) { redraw(); updateViewer(tab); }
      notice(paste ? "Image pasted into the preview cache." : "Preview cache cleared.");
    } catch (error) { notice(error.message, true); }
  };
  controls.append(button("Paste image", () => cacheAction(true)), button("Clear cache", () => cacheAction(false)));
  return controls;
}

function seedActions(node) {
  const controls = element("div", "node-local-actions");
  const setSeed = value => {
    const before = snapshot();
    Object.assign(node.params, { seed: value, seed_mode: "fixed" });
    invalidateDownstream([node.id]);
    recordChange(before);
    redraw();
  };
  const random = button("Randomize once", () => {
    const [low, high] = crypto.getRandomValues(new Uint32Array(2));
    setSeed((high & 0x1fffff) * 2 ** 32 + low);
  });
  const last = activeTab.lastSeeds.get(qualifyNode(node.id));
  const reuse = button("Use last queued seed", () => setSeed(last));
  reuse.disabled = last === undefined;
  if (last !== undefined) reuse.title = String(last);
  controls.append(random, reuse);
  return controls;
}

function displayValue(value) {
  return typeof value === "string" ? value : JSON.stringify(value, null, 2);
}

function renderInlineDisplay(node) {
  const result = activeTab.previews.get(qualifyNode(node.id));
  const panel = element("div", "asset-panel");
  const field = element("textarea", "inline-display");
  field.readOnly = true;
  field.rows = 4;
  field.setAttribute("aria-label", "Node result");
  field.placeholder = result ? "Empty value" : "Run the workflow to show the result.";
  if (result) field.value = displayValue(result.value);
  panel.append(field);
  if (result?.size) panel.append(element("div", "asset-filename", result.size));
  return panel;
}

function colorHex(value) {
  if (typeof value === "string") return value;
  if (!Array.isArray(value?.values)) return "";
  const channels = value.kind === "grayscale" ? Array(3).fill(value.values[0]) : value.values;
  return "#" + channels.map(channel => Math.round(Math.min(1, Math.max(0, channel)) * 255)
    .toString(16).padStart(2, "0")).join("");
}

function hexFromRgb(channels) {
  return "#" + channels.map(value => value.toString(16).padStart(2, "0")).join("").toUpperCase();
}

function rgbFromHex(value) {
  return [1, 3, 5].map(index => parseInt(value.slice(index, index + 2), 16));
}

function hsvFromHex(value) {
  const [red, green, blue] = rgbFromHex(value).map(channel => channel / 255);
  const v = Math.max(red, green, blue);
  const chroma = v - Math.min(red, green, blue);
  if (chroma === 0) return { h: 0, s: 0, v };
  let sector = (green - blue) / chroma;
  if (v === green) sector = 2 + (blue - red) / chroma;
  else if (v === blue) sector = 4 + (red - green) / chroma;
  return { h: (sector * 60 + 360) % 360, s: chroma / v, v };
}

function hexFromHsv({ h, s, v }) {
  const sector = h / 60;
  const low = v * (1 - s);
  const middle = v * (1 - s * Math.abs(sector % 2 - 1));
  const rgb = [[v, middle, low], [middle, v, low], [low, v, middle],
    [low, middle, v], [middle, low, v], [v, low, middle]][Math.floor(sector)];
  return hexFromRgb(rgb.map(channel => Math.round(channel * 255)));
}

function updateColor(node, hex) {
  if (node.params.hex === hex) return;
  const before = snapshot();
  node.params.hex = hex;
  recordChange(before);
}

function setEyedropper(node) {
  eyedropper = node ? { node, tab: activeTab, busy: false } : null;
  document.body.classList.toggle("picking-color", Boolean(node));
  for (const control of nodesLayer.querySelectorAll(".color-eyedropper")) {
    control.setAttribute("aria-pressed", String(control.closest(".node").dataset.id === node?.id));
  }
}

function imagePoint(image, clientX, clientY) {
  if (!image || image.hidden || !image.naturalWidth) return null;
  const rect = image.getBoundingClientRect();
  const scale = Math.min(rect.width / image.naturalWidth, rect.height / image.naturalHeight);
  const width = image.naturalWidth * scale;
  const height = image.naturalHeight * scale;
  const x = (clientX - rect.left - (rect.width - width) / 2) / width;
  const y = (clientY - rect.top - (rect.height - height) / 2) / height;
  return x >= 0 && x < 1 && y >= 0 && y < 1 ? { x, y } : null;
}

async function pickDisplayedColor(event) {
  const pick = eyedropper;
  if (!pick || event.button !== 0) return;
  const frame = event.target.closest(".asset-preview, .preview-frame");
  if (!frame) return;
  event.preventDefault();
  event.stopPropagation();
  if (pick.busy) return;
  const image = frame.querySelector("img");
  const point = imagePoint(image, event.clientX, event.clientY);
  if (!point) {
    notice("Click a pixel in the displayed image.", true);
    return;
  }

  pick.busy = true;
  try {
    const card = frame.closest('.node[data-editor="asset"]');
    const asset = card && nodeById(card.dataset.id)?.params.asset;
    let rgb;
    if (asset && asset !== "demo") {
      const query = new URLSearchParams(point);
      const response = await request(`/api/assets/${encodeURIComponent(asset)}/sample?${query}`);
      ({ rgb } = await response.json());
    } else {
      const canvas = element("canvas");
      canvas.width = canvas.height = 1;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      const x = Math.floor(point.x * image.naturalWidth);
      const y = Math.floor(point.y * image.naturalHeight);
      context.drawImage(image, x, y, 1, 1, 0, 0, 1, 1);
      rgb = Array.from(context.getImageData(0, 0, 1, 1).data.slice(0, 3));
    }
    if (eyedropper !== pick || activeTab !== pick.tab || nodeById(pick.node.id) !== pick.node) return;
    const hex = hexFromRgb(rgb);
    setEyedropper(null);
    updateColor(pick.node, hex);
    renderGraph();
    nodeCard(pick.node.id)?.querySelector(".color-eyedropper")?.focus({ preventScroll: true });
    notice(`Sampled color ${hex}.`);
  } catch (error) {
    if (eyedropper === pick) notice(error.message, true);
  } finally {
    pick.busy = false;
  }
}

document.addEventListener("click", pickDisplayedColor, { capture: true });

function renderColorPicker(node) {
  const storedHex = () => /^#[\da-f]{6}$/i.test(node.params.hex) ? node.params.hex.toUpperCase()
    : definitions[node.type].fields.hex.default;
  const panel = element("div", "color-picker");
  const wheel = element("button", "color-wheel");
  wheel.type = "button";
  wheel.setAttribute("aria-label", "Color wheel. Use left and right for hue, and up and down for saturation.");
  const marker = element("span", "color-marker");
  wheel.append(marker);

  const light = element("label", "color-brightness", "Brightness");
  const range = element("input");
  Object.assign(range, { type: "range", min: "0", max: "100", step: "0.1" });
  light.append(range);

  const line = element("label", "color-hex");
  const swatch = element("span", "color-swatch");
  swatch.setAttribute("aria-hidden", "true");
  const field = element("input");
  Object.assign(field, { type: "text", maxLength: 7, spellcheck: false, autocomplete: "off" });
  field.setAttribute("aria-label", "Hex color");
  line.append(swatch, field);
  const eyedropperButton = iconButton("Sample a color from an image",
    "m16 3 5 5-5 5-2-2-7 7-4 1 1-4 7-7-2-2 2-2m3 7 2 2",
    () => {
      const cancel = eyedropper?.node === node;
      select(node.id);
      setEyedropper(cancel ? null : node);
      notice(cancel ? "Eyedropper turned off." : "Click in a displayed image. Press Escape to cancel.");
    }, "color-eyedropper");
  eyedropperButton.setAttribute("aria-pressed", String(eyedropper?.node === node));
  const controls = element("div", "color-picker-controls");
  controls.append(line, eyedropperButton);
  const values = element("output", "color-rgb");
  panel.append(wheel, light, controls, values);

  let state = hsvFromHex(storedHex());
  let pointer = null;
  function sync(hex = hexFromHsv(state)) {
    const angle = state.h * Math.PI / 180;
    marker.style.left = `${50 + 50 * Math.sin(angle) * state.s}%`;
    marker.style.top = `${50 - 50 * Math.cos(angle) * state.s}%`;
    wheel.style.setProperty("--color-shade", String(1 - state.v));
    range.value = Math.round(state.v * 1000) / 10;
    swatch.style.backgroundColor = hex;
    field.value = hex;
    const [red, green, blue] = rgbFromHex(hex);
    values.textContent = `R ${red} · G ${green} · B ${blue}`;
  }

  function aim(event) {
    const rect = wheel.getBoundingClientRect();
    const x = 2 * (event.clientX - rect.left) / rect.width - 1;
    const y = 2 * (event.clientY - rect.top) / rect.height - 1;
    if (x || y) state.h = (Math.atan2(x, -y) * 180 / Math.PI + 360) % 360;
    state.s = Math.min(1, Math.hypot(x, y));
    sync();
  }
  wheel.addEventListener("pointerdown", event => {
    if (event.button !== 0 || pointer !== null) return;
    select(node.id);
    pointer = event.pointerId;
    wheel.setPointerCapture(pointer);
    aim(event);
  });
  wheel.addEventListener("pointermove", event => {
    if (event.pointerId === pointer) aim(event);
  });
  wheel.addEventListener("pointerup", event => {
    if (event.pointerId !== pointer) return;
    aim(event);
    pointer = null;
    updateColor(node, field.value);
  });
  wheel.addEventListener("lostpointercapture", () => {
    if (pointer === null) return;
    pointer = null;
    state = hsvFromHex(storedHex());
    sync(storedHex());
  });
  wheel.addEventListener("keydown", event => {
    const shifts = { ArrowLeft: [-3, 0], ArrowRight: [3, 0], ArrowUp: [0, .03], ArrowDown: [0, -.03] };
    const offset = shifts[event.key];
    if (!offset) return;
    event.preventDefault();
    state.h = (state.h + offset[0] + 360) % 360;
    state.s = Math.max(0, Math.min(1, state.s + offset[1]));
    sync();
    updateColor(node, field.value);
  });
  range.addEventListener("input", () => {
    state.v = Number(range.value) / 100;
    sync();
  });
  range.addEventListener("change", () => updateColor(node, field.value));
  field.addEventListener("keydown", event => {
    if (event.key === "Enter") field.blur();
  });
  field.addEventListener("change", () => {
    const value = field.value.trim();
    if (!/^#?[\da-f]{6}$/i.test(value)) {
      sync(storedHex());
      notice("Enter a color in #RRGGBB format.", true);
      return;
    }
    const hex = "#" + value.replace(/^#/, "").toUpperCase();
    state = hsvFromHex(hex);
    sync(hex);
    updateColor(node, hex);
  });
  sync(storedHex());
  return panel;
}

function renderNotePreview(panel, node, text = node.params.note) {
  panel.replaceChildren();
  panel.hidden = node.params.markdown !== true || typeof text !== "string" || !text;
  if (panel.hidden) return;
  let list = null;
  for (const line of text.split("\n")) {
    const heading = /^(#{1,4})\s+(.+)/.exec(line);
    const item = /^[-*]\s+(.+)/.exec(line);
    let row;
    if (item) {
      if (!list) {
        list = element("ul");
        panel.append(list);
      }
      row = element("li");
      list.append(row);
    } else {
      list = null;
      if (!line.trim()) continue;
      row = element(heading ? "h" + Math.min(6, 2 + heading[1].length) : "p");
      panel.append(row);
    }
    const content = heading?.[2] ?? item?.[1] ?? line;
    for (const part of content.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        row.append(element("strong", "", part.slice(2, -2)));
      } else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        row.append(element("code", "", part.slice(1, -1)));
      } else row.append(document.createTextNode(part));
    }
  }
}

function visibleNodeFields(node, def) {
  if (customFieldEditors.has(def.editor)) return [];
  const hidden = new Set(nodeWeb.get(node.type)?.hiddenFields ?? []);
  let fields = Object.entries(def.fields).filter(([key, spec]) => !spec.hidden && !hidden.has(key));
  if (def.editor === "primitive") {
    fields = fields.filter(([key]) => key === "mode" || key === node.params.mode);
  }
  if (def.editor === "math-expression") {
    const variables = new Set(String(node.params.expression).match(/\b[a-z]\b/g));
    fields = fields.filter(([key]) => key.length > 1 || "abc".includes(key) || variables.has(key) ||
      node.params[key] != null || node.inputs[key]);
  }
  return fields;
}

function renderFields(host, body) {
  const hostDef = nodeDefinition(host);
  if (hostDef.missing) return;
  if (hostDef.editor === "dynamic-splitter") {
    body.append(renderSplitterControls(host));
    return;
  }
  if (hostDef.editor === "lora-stack") {
    body.append(renderLoraStack(host));
    return;
  }
  const fields = visibleNodeFields(host, hostDef)
    .filter(([key]) => hostDef.editor !== "checkpoint" || key !== "path")
    .map(([key, spec]) => ({ target: host, key, spec, label: spec.label }));
  if (host.type === "cluster") fields.push(...[...exposedClusterFields(host)].filter(field => !missingNode(field.target)));
  if (!fields.length) return;
  const labels = new Map();
  for (const { label } of fields) labels.set(label, (labels.get(label) ?? 0) + 1);
  const controls = element("div", "node-fields");
  for (const { target: node, key, spec, label: caption, alias, graph, checkpoint } of fields) {
    const def = node === host ? hostDef : nodeDefinition(node);
    const params = node.type === "cluster" ? node.values : node.params;
    const label = alias && !checkpoint && labels.get(caption) > 1 ? def.name + " · " + caption : caption;
    const { kind = "number", default: fallback, minimum, maximum, step, options } = spec;
    const row = element("div", "node-field");
    const imageBatch = def.editor === "image-batch";
    const batchFolder = imageBatch && key === "path" && !alias;
    if (batchFolder) row.classList.add("image-batch-folder");
    if (alias) {
      row.classList.add("exposed-field");
      row.dataset.field = alias;
    }
    if (alias || (host.type !== "cluster" && canExposeField(node, key, spec))) {
      fieldExposureMenu(row, host, alias ?? key, label);
    }
    if (checkpoint) {
      row.append(renderCheckpointPicker(node, host, label));
      controls.append(row);
      continue;
    }
    const field = element(kind === "file" ? "div" : "label", "field-control");
    field.append(element("span", "", label));
    const value = () => Object.hasOwn(params, key) ? params[key] : fallback;
    if (kind === "file") {
      const tab = activeTab;
      const audio = def.editor === "load-audio";
      const picker = element("input");
      picker.type = "file";
      picker.accept = spec.accept ?? "";
      picker.hidden = true;
      const types = picker.accept.toLowerCase().split(",").map(type => type.trim());
      const video = !audio && types.every(type =>
        ["video/*", ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"].includes(type));
      const restricted = video && !types.includes("video/*");
      const nativeUrl = audio ? "/api/audio/pick" : video ? "/api/video/pick" : null;
      const caption = node.params[`${key}_label`] || (nativeUrl ? "Browse…" : "Choose…");
      const open = button(caption, () => nativeUrl ? importFile() : picker.click(), "file-select");
      open.title = caption;
      open.setAttribute("aria-label", `${label} · ${caption}`);
      const upload = nativeUrl && iconButton("Upload from browser", "M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5",
        () => picker.click(), "media-upload");
      function setBusy(busy) {
        open.disabled = busy || Boolean(node.inputs[key]);
        if (upload) upload.disabled = open.disabled;
      }
      async function importFile(file) {
        if (node.inputs[key] || !tabHasNode(tab, node)) return;
        const pending = fileUploads.get(node) ?? new Map();
        fileUploads.set(node, pending);
        if (pending.has(key)) return;
        const controls = new Map([[open, setBusy]]);
        pending.set(key, controls);
        const current = () => tabHasNode(tab, node) && !node.inputs[key];
        setBusy(true);
        try {
          if (restricted && file && !types.some(ext => file.name.toLowerCase().endsWith(ext))) {
            throw new Error(`Choose a video file with one of these extensions: ${types.join(", ")}.`);
          }
          const headers = restricted ? {"X-Video-Extensions": types.join(",")} : {};
          const response = file ? await request(audio ? "/api/audio" : "/api/files", {
            method: "POST", headers: {
              "Content-Type": "application/octet-stream", "X-File-Name": encodeURIComponent(file.name)
            }, body: file
          }) : await request(nativeUrl, {method: "POST", headers});
          const { key: uploaded, label = file?.name } = await response.json();
          if (!uploaded || !current()) return;
          const before = snapshot(tab);
          node.params[key] = uploaded;
          node.params[`${key}_label`] = label;
          if ((alias || audio) && tab === activeTab && nodeById(host.id) === host) invalidateDownstream([host.id]);
          recordChange(before, tab);
          if (tab === activeTab) {
            redraw();
            if (alias || audio) updateViewer(tab);
          }
        } catch (error) {
          if (current()) notice(error.message, true);
        } finally {
          pending.delete(key);
          for (const refresh of controls.values()) refresh(false);
        }
      }
      // A graph redraw recreates buttons while the native dialog may still be open.
      const inFlight = fileUploads.get(node)?.get(key);
      if (inFlight) {
        for (const button of inFlight.keys()) if (!button.isConnected) inFlight.delete(button);
        inFlight.set(open, setBusy);
      }
      setBusy(Boolean(inFlight));
      picker.addEventListener("change", () => {
        const file = picker.files[0];
        picker.value = "";
        if (file) importFile(file);
      });
      if (upload) {
        field.classList.add("media-file");
        const actions = element("div", "media-file-actions");
        actions.append(open, upload);
        field.append(actions, picker);
      } else {
        field.append(open, picker);
      }
      if (!alias && def.ports.some(([port]) => key === port)) row.append(renderPin(node, key, label, false));
      row.append(field);
      controls.append(row);
      continue;
    }
    let input;
    let read;
    let reset;
    if (kind === "select") {
      input = element("select");
      for (const [, title] of options) input.append(element("option", "", title));
      reset = () => { input.selectedIndex = options.findIndex(([option]) => Object.is(option, value())); };
      read = () => options[input.selectedIndex][0];
    } else if (kind === "boolean") {
      input = element("input");
      input.type = "checkbox";
      reset = () => { input.checked = Boolean(value()); };
      read = () => input.checked;
    } else if (kind === "number") {
      input = element("input");
      const optional = spec.optional ?? (def.optionalPorts ?? []).includes(key);
      Object.assign(input, { type: "number", min: minimum ?? "", max: maximum ?? "", step: step ?? "any",
        required: !optional });
      reset = () => { input.value = value() ?? ""; };
      read = () => input.value === "" ? null : input.valueAsNumber;
    } else {
      input = element(!spec.password &&
        (spec.multiline || (kind === "text" && String(value()).includes("\n"))) ? "textarea" : "input");
      if (spec.password) { input.type = "password"; input.autocomplete = "new-password"; }
      if (input.tagName === "TEXTAREA") {
        const largeEditor = ["text", "note"].includes(def.editor);
        input.rows = largeEditor ? 6 : 2;
        if (largeEditor) row.classList.add("large-editor");
      }
      if (Number.isInteger(spec.minimumLength)) input.minLength = spec.minimumLength;
      if (Number.isInteger(spec.maximumLength)) input.maxLength = spec.maximumLength;
      if (spec.minimumLength > 0 && !spec.optional) input.required = true;
      if (kind === "color") {
        input.pattern = "#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?";
        input.required = true;
        input.title = "Color in #RRGGBB or #RRGGBBAA format";
      }
      reset = () => { input.value = (kind === "color" ? colorHex(value()) : value()) ?? ""; };
      read = () => input.value;
    }
    reset();
    input.dataset.param = alias ?? key;
    const inactiveRatio = def.editor === "resolution-calc" && (
      (key === "aspect_ratio" && params.custom_ratio) || (key === "custom_aspect_ratio" && !params.custom_ratio));
    input.disabled = Boolean(node.inputs[key] || inactiveRatio ||
      imageBatch && (key === "image_number" && params.selection !== "single" || key === "path" && node.inputs.directory) ||
      node.type === "random_number" && key === "seed_mode" && node.inputs.seed);
    if (batchFolder) {
      input.spellcheck = false;
      input.title = node.inputs.directory ? "Controlled by the Directory input." : input.value;
    }
    if (alias && node.inputs[key]) input.title = "Controlled by a connection inside the cluster.";
    input.addEventListener("focus", () => select(host.id));
    if (!alias && def.editor === "note" && key === "note") {
      input.addEventListener("input", () => {
        renderNotePreview(body.querySelector(".note-preview"), node, input.value);
        drawWires();
      });
    }
    input.addEventListener("change", () => {
      if (!input.reportValidity()) {
        reset();
        return;
      }
      const before = snapshot();
      const previous = params[key];
      const updated = read();
      if (node.type === "cluster" && updated === null) delete params[key];
      else params[key] = updated;
      if (def.editor === "primitive" && key === "mode") {
        const invalid = (graph?.nodes ?? nodes).some(other => Object.entries(other.inputs).some(([port, reference]) => {
          const from = connection(reference);
          return from.node === node.id && (node.params.mode === "auto" || !compatible(node, from.port, other, port));
        }));
        if (invalid) {
          node.params[key] = previous;
          reset();
          notice("Disconnect incompatible inputs first.", true);
          return;
        }
      }
      if (alias) {
        invalidateDownstream([host.id]);
        updateViewer(activeTab);
      }
      recordChange(before);
      if (imageBatch && (key === "path" || key === "include_subfolders")) {
        if (batchFolder) input.title = input.value;
        updateImageBatchCount(node, nodeCard(host.id)?.querySelector(".image-batch-folder-actions"));
      }
      if ((def.editor === "primitive" && key === "mode") || (def.editor === "math-expression" && key === "expression")
          || (def.editor === "curves-pro" && key === "all_curves_json") ||
          (def.editor === "resolution-calc" && key === "custom_ratio") || (imageBatch && key === "selection")) {
        renderGraph();
      }
      if (!alias && def.editor === "note") {
        renderNotePreview(body.querySelector(".note-preview"), node);
        drawWires();
      }
    });
    if (!alias && def.ports.some(([port]) => key === port)) row.append(renderPin(node, key, label, false));
    field.append(input);
    row.append(field);
    if (batchFolder) row.append(renderImageBatchFolderActions(node));
    controls.append(row);
  }
  body.append(controls);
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

async function loadNodeWeb() {
  await Promise.all(catalog.filter(([, def]) => def.web).map(async ([kind, def]) => {
    try {
      const module = await import(def.web);
      if (typeof module.render !== "function") throw new TypeError("Expected an exported render function.");
      nodeWeb.set(kind, module);
    } catch (error) {
      console.warn(`Could not load the web editor for ${kind}.`, error);
    }
  }));
}

function renderNodeWeb(node, def) {
  const extension = nodeWeb.get(node.type);
  if (!extension) return null;
  const panel = element("div", "node-extension");
  const params = Object.fromEntries(Object.entries(def.fields).map(([key, spec]) => [key,
    Object.hasOwn(node.params, key) ? node.params[key] : spec.default]));
  const tab = activeTab;
  const qualified = qualifyNode(node.id);
  function commit(changes) {
    if (!tabHasNode(tab, node)) return false;
    const pending = {};
    for (const [key, value] of Object.entries(changes)) {
      if (!Object.hasOwn(def.fields, key)) throw new TypeError(`Unknown node field: ${key}`);
      if (Object.hasOwn(node.inputs, key)) continue;
      const serialized = JSON.stringify(value);
      if (serialized === undefined) throw new TypeError("Expected a JSON value.");
      const current = Object.hasOwn(node.params, key) ? node.params[key] : def.fields[key].default;
      if (JSON.stringify(current) !== serialized) pending[key] = JSON.parse(serialized);
    }
    if (!Object.keys(pending).length) return true;
    // A popup may outlive a redraw or canvas change. Commit to its owning graph.
    const before = snapshot(tab);
    Object.assign(node.params, pending);
    recordChange(before, tab);
    if (activeTab === tab && qualified === qualifyNode(node.id)) {
      invalidateDownstream([node.id]);
    } else {
      for (const [id, preview] of tab.previews) {
        if (preview?.url?.startsWith("blob:")) URL.revokeObjectURL(preview.url);
        tab.previews.delete(id);
      }
    }
    if (activeTab === tab) {
      redraw();
      updateViewer(tab);
    }
    return true;
  }
  const disposers = [];
  function inputSource(owner, path, port, seen = new Set()) {
    return sourceReference(owner.inputs?.[port], path, seen);
  }
  function sourceReference(reference, path, seen) {
    if (!reference) return null;
    const link = connection(reference);
    const graph = graphAt(tab.root, path);
    const source = graph?.nodes.find(item => item.id === link.node);
    if (!source) return null;
    const id = qualifyNode(source.id, path);
    const key = id + "/" + link.port;
    if (seen.has(key)) return null;
    const next = new Set([...seen, key]);
    if (source.type === "cluster") {
      const exit = source.graph?.nodes.find(item => item.id === link.port && item.type === "cluster_output");
      return exit ? inputSource(exit, [...path, source.id], "value", next) : null;
    }
    if (source.type === "cluster_input" && path.length) {
      const parentPath = path.slice(0, -1);
      const parent = graphAt(tab.root, parentPath)?.nodes.find(item => item.id === path.at(-1));
      return parent ? inputSource(parent, parentPath, source.id, next) : null;
    }
    const fields = definitions[source.type]?.fields ?? {};
    const values = Object.fromEntries(Object.entries(fields).map(([name, spec]) =>
      [name, Object.hasOwn(source.params, name) ? source.params[name] : spec.default]));
    return { id, type: source.type, port: link.port, params: structuredClone({ ...values, ...source.params }),
      getInputSource: name => inputSource(source, path, name, next) };
  }
  const getInputSource = port => inputSource(node, qualified.split("/").slice(0, -1), port);
  // Graph API: read the whole workflow of the owning tab, nested clusters included, and
  // change node or group modes as undoable steps. Lets a node drive other nodes.
  function getGraphSnapshot() {
    if (!tabs.includes(tab)) return null;
    const root = workflow(tab);
    const snapshotNodes = [];
    const snapshotGroups = [];
    const visit = (graph, path) => {
      const frames = graph.groups ?? [];
      for (const group of frames) {
        snapshotGroups.push({
          id: qualifyNode(group.id, path), path: [...path], title: group.title ?? "",
          bypassed: group.bypassed === true, x: group.x, y: group.y, width: group.width, height: group.height,
          nodes: graph.nodes.filter(item => !clusterPorts.has(item.type) && groupContainsAnchor(group, item))
            .map(item => qualifyNode(item.id, path)),
        });
      }
      for (const item of graph.nodes) {
        const definition = nodeDefinition(item) ?? {};
        snapshotNodes.push({
          id: qualifyNode(item.id, path), path: [...path], type: item.type,
          title: (item.type === "cluster" ? item.params?.title : item.title) ?? null,
          name: definitions[item.type]?.name ?? item.type,
          mode: item.mode ?? null, effectiveMode: nodeMode(item, frames),
          x: item.x, y: item.y,
          ports: (definition.ports ?? []).map(([key, label]) => ({ key, label, type: definition.portTypes?.[key] ?? null })),
          outputs: (definition.outputs ?? []).map(([key, label]) => ({ key, label, type: definition.outputTypes?.[key] ?? null })),
          inputs: Object.fromEntries(Object.entries(item.inputs ?? {}).map(([port, reference]) => {
            const link = connection(reference);
            return [port, { node: qualifyNode(link.node, path), port: link.port }];
          })),
        });
        if (item.type === "cluster" && item.graph) visit(item.graph, [...path, item.id]);
      }
    };
    visit(root, []);
    return structuredClone({ cacheId: root.cacheId, revision: tab === activeTab ? revision : tab.revision,
      nodes: snapshotNodes, groups: snapshotGroups });
  }
  function afterGraphEdit(ids) {
    // Results of the edited nodes are stale; the active canvas also drops downstream previews.
    const local = activeTab === tab ? new Set(ids.filter(id => id.split("/").slice(0, -1).join("/") === tab.path.join("/"))
      .map(id => id.split("/").at(-1))) : new Set();
    if (local.size) invalidateDownstream([...local]);
    for (const [name, preview] of tab.previews) {
      if (!ids.some(id => name === id || name.startsWith(id + "/"))) continue;
      if (preview?.url?.startsWith("blob:")) URL.revokeObjectURL(preview.url);
      tab.previews.delete(name);
    }
    // Never redraw from inside the caller's own render.
    queueMicrotask(() => {
      if (activeTab !== tab) return;
      redraw();
      updateViewer(tab);
    });
  }
  function editGraph(operation) {
    if (!tabs.includes(tab) || !operation || typeof operation !== "object") return false;
    const root = workflow(tab);
    if (operation.action === "mode") {
      const mode = operation.mode ?? null;
      if (mode !== null && mode !== "bypass" && mode !== "mute") {
        throw new TypeError('Node mode must be null, "bypass" or "mute".');
      }
      const ids = (Array.isArray(operation.targets) ? operation.targets : [operation.target]).map(String);
      const found = new Map();
      for (const item of graphNodes(root)) if (ids.includes(item.id)) found.set(item.id, item.node);
      if (!ids.length || found.size !== new Set(ids).size ||
          [...found.values()].some(item => clusterPorts.has(item.type))) return false;
      const changed = [...found].filter(([, item]) => (item.mode ?? null) !== mode);
      if (!changed.length) return true;
      const before = snapshot(tab);
      for (const [, item] of changed) {
        if (mode) item.mode = mode;
        else delete item.mode;
      }
      recordChange(before, tab);
      afterGraphEdit(changed.map(([id]) => id));
      return true;
    }
    if (operation.action === "groupBypass") {
      const parts = String(operation.group ?? "").split("/");
      const path = parts.slice(0, -1);
      const graph = graphAt(root, path);
      const group = graph?.groups?.find(item => item.id === parts.at(-1));
      if (!group) return false;
      const bypassed = operation.bypassed === true;
      if ((group.bypassed === true) === bypassed) return true;
      const before = snapshot(tab);
      if (bypassed) group.bypassed = true;
      else delete group.bypassed;
      recordChange(before, tab);
      afterGraphEdit(graph.nodes.filter(item => groupContainsAnchor(group, item)).map(item => qualifyNode(item.id, path)));
      return true;
    }
    return false;
  }
  const editorURL = `/api/node-editors/${tab.root.cacheId}/${qualified}/state`;
  async function getEditorState({ resolveInputs = false } = {}) {
    const response = await fetch(editorURL, { cache: "no-store" });
    let state = response.ok ? await response.json() : { inputs: {}, images: {}, ui: {} };
    if (resolveInputs) {
      try {
        const resolved = await request("/api/node-editor-inputs/resolve", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ workflow: workflow(tab), target: qualified }),
        });
        state = await resolved.json();
      } catch (error) {
        if (!Object.keys(state.inputs ?? {}).length) throw error;
        state.cachedInputs = true;
      }
    }
    // A freshly connected Load Image is available without executing the graph.
    for (const key of Object.keys(node.inputs ?? {})) {
      const source = getInputSource(key);
      if (source?.type === "source" && ["out", "out_mask"].includes(source.port) && source.params.asset) {
        const variant = source.port === "out_mask" ? "mask" : "image";
        state.inputs[key] = { url: `/api/assets/${source.params.asset}/${variant}` };
      } else {
        const preview = source?.port === "out" && tab.previews.get(source.id);
        if (preview?.url && !state.inputs[key]) state.inputs[key] = { url: preview.url };
      }
    }
    return state;
  }
  try {
    extension.render(panel, {
      params: structuredClone(params),
      type: node.type,
      nodeId: qualified,
      cacheId: tab.root.cacheId,
      webURL: def.web,
      getInputSource,
      getParams: () => Object.fromEntries(Object.entries(def.fields).map(([key, spec]) =>
        [key, Object.hasOwn(node.params, key) ? structuredClone(node.params[key]) : structuredClone(spec.default)])),
      getRevision: () => tab === activeTab ? revision : tab.revision,
      async resolveParams(fields) {
        if (!tabHasNode(tab, node)) throw new Error("The node is no longer in this workflow.");
        if (!fields.some(key => Object.hasOwn(node.inputs, key))) {
          return Object.fromEntries(fields.map(key => [key, node.params[key] ?? def.fields[key].default]));
        }
        const response = await request("/api/node-parameters/resolve", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ workflow: workflow(tab), target: qualified, fields }),
        });
        return response.json();
      },
      onDispose: callback => disposers.push(callback),
      isConnected: key => Object.hasOwn(node.inputs, key),
      getEditorState,
      runWorkflow: () => {
        if (tab !== activeTab || !tabHasNode(tab, node)) return false;
        render();
        return true;
      },
      setParams: commit,
      setParam: (key, value) => commit({ [key]: value }),
      getGraphSnapshot,
      editGraph,
    });
    nodeWebDisposers.set(panel, disposers);
  } catch (error) {
    for (const dispose of disposers) dispose();
    console.warn(`Could not render the web editor for ${node.type}.`, error);
    return null;
  }
  return { panel, replaceFields: extension.replaceFields === true };
}

function renderGraph() {
  viewportResize.disconnect();
  renderGroups();
  for (const panel of nodesLayer.querySelectorAll(".node-extension")) {
    for (const dispose of nodeWebDisposers.get(panel) ?? []) dispose();
    nodeWebDisposers.delete(panel);
  }
  nodesLayer.replaceChildren();
  for (const node of nodes) {
    if (clusterPorts.has(node.type)) continue;
    const def = nodeDefinition(node);
    const mode = nodeMode(node);
    const card = element("article", selection.has(node.id) ? "node selected" : "node");
    card.dataset.id = node.id;
    card.dataset.category = def.category;
    if (mode) card.dataset.mode = mode;
    if (def.editor) card.dataset.editor = def.editor;
    if (def.missing) card.dataset.missing = "true";
    setBoxPosition(card, node.x, node.y);
    card.classList.toggle("collapsed", Boolean(node.collapsed));
    if (!node.collapsed) setNodeSize(card, node);
    const title = element("div", "node-title");
    const fold = button(node.collapsed ? "›" : "⌄", () => {
      const before = snapshot();
      node.collapsed = !node.collapsed;
      recordChange(before);
      renderGraph();
      nodesLayer.querySelector(`[data-id="${CSS.escape(node.id)}"] .node-fold`)?.focus();
    }, "node-fold");
    fold.setAttribute("aria-label", node.collapsed ? "Expand node" : "Collapse node");
    fold.setAttribute("aria-expanded", String(!node.collapsed));
    const caption = element("span", "node-caption", def.missing ? `${def.name} · Node missing` : def.name);
    title.append(fold, nodeActivation(node), caption);
    if (def.modelLoader) {
      const local = node.type === "tensorrt";
      title.append(iconButton(local ? "Choose TensorRT engine folder" : "Get models…",
        local ? "M3 6h7l2 2h9v12H3Z" : "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5", () => {
          if (local) {
            select(node.id);
            setPropertiesOpen(true, false);
            notice("Choose a local TensorRT engine built for your hardware in Properties.");
          } else {
            getModelsFor(node);
          }
        }, "node-cluster-open node-get-models"));
    }
    if (def.editor === "preview") title.append(renderPreviewExport(node));
    caption.title = "Double-click to rename the node";
    caption.tabIndex = 0;
    title.addEventListener("dblclick", event => {
      if (event.target.closest("button, input")) return;
      event.stopPropagation();
      beginNodeRename(node, caption);
    });
    caption.addEventListener("keydown", event => {
      if (event.key === "F2") beginNodeRename(node, caption);
    });
    if (node.type === "cluster") {
      const open = () => openCanvas([...activeTab.path, node.id]);
      title.append(iconButton("Open cluster", "M3 8V5h18v14H3v-3m0-4h10m-4-4 4 4-4 4", open, "node-cluster-open"));
      card.addEventListener("dblclick", event => {
        if (!event.target.closest("button, input, select, textarea")) open();
      });
    }
    title.title = def.description || def.name;
    const moveNode = event => {
      if (event.button !== 0 || event.target.closest("button, input, select, textarea, a, canvas")) return;
      if (selection.has(node.id)) selectNodes(selection, node.id);
      else select(node.id);
      const items = nodes.filter(other => selection.has(other.id) && !clusterPorts.has(other.type))
        .map(other => [other, nodeCard(other.id)]);
      const kind = event.altKey ? "duplicate" : "move";
      startDrag(event, { kind, items, primary: node.id, waitForMovement: true });
    };
    title.addEventListener("pointerdown", moveNode);
    card.addEventListener("pointerdown", event => {
      if (event.altKey && !title.contains(event.target)) moveNode(event);
    });
    card.addEventListener("contextmenu", event => openNodeContextMenu(event, node, caption));
    if (node.collapsed) {
      card.append(title);
      nodesLayer.append(card);
      continue;
    }
    const body = element("div", "node-body");
    if (def.missing) body.append(element("p", "manager-missing-hint", def.description));
    const extension = renderNodeWeb(node, def);
    for (const [key, name] of def.ports) {
      if (def.missing || extension?.replaceFields || !Object.hasOwn(def.fields, key)) body.append(renderPort(node, key, name));
    }
    if (def.editor === "checkpoint") {
      const picker = renderCheckpointPicker(node);
      fieldExposureMenu(picker, node, "path", def.fields.path.label);
      body.append(picker);
    }
    if (def.editor === "color-picker") body.append(renderColorPicker(node));
    else if (!extension?.replaceFields) renderFields(node, body);
    if (extension) body.append(extension.panel);
    if (def.editor === "note") {
      const notePreview = element("div", "note-preview");
      renderNotePreview(notePreview, node);
      body.append(notePreview);
    }
    if (def.editor === "asset") body.append(renderAsset(node));
    if (def.editor === "preview") body.append(renderInlinePreview(node));
    if (def.editor === "load-audio") body.append(renderAudioPlayer(node, true));
    if (def.editor === "listen-audio") body.append(renderAudioPlayer(node));
    if (node.type === "auto_cached_preview") body.append(renderPreviewCacheActions(node));
    if (def.editor === "seed") body.append(seedActions(node));
    if (def.editor === "image-compare") body.append(renderImageComparison(node));
    if (def.editor === "curves-pro") body.append(renderCurvesEditor(node));
    if (def.editor === "display") body.append(renderInlineDisplay(node));
    if (def.editor === "directory") {
      const actions = element("div", "node-local-actions");
      actions.append(button("Browse…", () => browseDirectory(node)));
      body.append(actions);
    }
    if (node.type === "load_upscale_model") {
      const controls = element("div", "upscale-loader");
      renderModelControls(controls, node, def);
      body.append(controls);
    } else if (def.models) body.append(element("div", "node-summary", summary(node)));
    const outputs = outputPorts(def);
    const port = Object.keys(def.outputTypes)[0];
    if (outputs.length) {
      const group = element("div", "node-outputs");
      for (const [key, name] of outputs) group.append(renderPort(node, key, name, true));
      body.append(group);
    } else if (port) {
      const group = element("div", "node-outputs");
      const actions = element("div", "node-footer-actions");
      actions.append(previewButton(node, port));
      group.append(actions);
      body.append(group);
    }
    card.addEventListener("click", event => {
      if (!event.altKey && !event.ctrlKey && !event.target.closest(".node-title, button, input, select, textarea")) select(node.id);
    });
    card.append(title, body);
    card.append(renderResizeHandle(node, card));
    nodesLayer.append(card);
  }
  renderClusterRails();
  updateAlignment();
  drawWires();
}

function pinCenter(pin) {
  if (!pin) return null;
  const rect = pin.getBoundingClientRect();
  return position(rect.left + rect.width / 2, rect.top + rect.height / 2);
}

function pinPosition(id, key, direction, group) {
  if (group) {
    const slot = getGroupBoundary(group, direction, id, key);
    if (slot?.pin) return pinCenter(slot.pin);
  }
  const card = nodesLayer.querySelector(`[data-id="${CSS.escape(id)}"]`);
  const pin = card?.querySelector(`[data-port="${CSS.escape(key)}"][data-direction="${direction}"]`);
  if (!pin && card?.classList.contains("collapsed")) {
    const rect = card.getBoundingClientRect();
    return position(direction === "out" ? rect.right : rect.left, rect.top + rect.height / 2);
  }
  return pinCenter(pin);
}

function drawWires() {
  wires.replaceChildren();
  const segments = new Set();
  const add = (from, to, type, isPending = false) => {
    if (!from || !to) return;
    if (!isPending) {
      const segment = JSON.stringify([from, to, type]);
      if (segments.has(segment)) return;
      segments.add(segment);
    }
    const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
    const offset = Math.max(30, Math.abs(to.x - from.x) * .48);
    line.setAttribute("d", `M ${from.x} ${from.y} C ${from.x + offset} ${from.y}, ${to.x - offset} ${to.y}, ${to.x} ${to.y}`);
    line.dataset.type = type;
    if (isPending) line.classList.add("pending");
    wires.append(line);
  };
  for (const node of nodes) {
    for (const [port, from] of Object.entries(node.inputs)) {
      if (wireDrag?.moved && wireDrag.origin?.node === node && wireDrag.origin.key === port) continue;
      const source = connection(from);
      if (!nodeById(source?.node)) continue;
      const route = groupWireRoutes.get(groupPortKey("in", node.id, port)) ?? [];
      const points = [pinPosition(source.node, source.port, "out"),
        ...route.map(slot => pinCenter(slot.pin)), pinPosition(node.id, port, "in")];
      const type = outputType(nodeById(source.node), source.port);
      for (let index = 1; index < points.length; index++) add(points[index - 1], points[index], type);
    }
  }
  for (const slots of groupBoundaries.values()) {
    for (const slot of slots.values()) {
      if (slot.wires.length) continue;
      const { node, port, direction } = slot;
      const inside = pinPosition(node.id, port, direction);
      const edge = pinCenter(slot.pin);
      if (direction === "in") add(edge, inside, portType(nodeDefinition(node), port, false));
      else add(inside, edge, outputType(node, port));
    }
  }
  const draft = wireDrag?.moved ? wireDrag : menuWire;
  const from = draft?.from ?? (!draft ? pending : null);
  const to = draft?.to;
  const point = menuWire?.point ?? cursor;
  if (from && point) add(pinPosition(from.node, from.port, "out", from.group), point,
    outputType(nodeById(from.node), from.port), true);
  if (to && point) add(point, pinPosition(to.node, to.port, "in", to.group),
    portType(nodeDefinition(nodeById(to.node)), to.port, false), true);
}

function redraw() {
  renderGraph();
  renderClusterPath();
  showProperties();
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

function removeSelected() {
  if (!selection.size && !selectedGroup) return;
  if (selection.has(eyedropper?.node.id)) setEyedropper(null);
  const before = snapshot();
  removeExternalPorts(nodes.filter(node => selection.has(node.id)));
  for (const id of selection) clearNodeResult(id);
  nodes = nodes.filter(node => !selection.has(node.id));
  for (const group of groups) {
    if (!group.ports) continue;
    group.ports = group.ports.filter(port => !selection.has(port.node));
    if (!group.ports.length) delete group.ports;
  }
  pruneExposedFields();
  for (const node of nodes) {
    for (const [port, from] of Object.entries(node.inputs)) if (selection.has(connection(from).node)) delete node.inputs[port];
  }
  if (selection.has(pending?.node)) pending = null;
  groups = groups.filter(group => group.id !== selectedGroup);
  recordChange(before);
  select(null);
  redraw();
  updateViewer(activeTab);
}

function groupSelection() {
  const selectedCards = nodes.filter(node => selection.has(node.id) && !clusterPorts.has(node.type));
  if (!selectedCards.length) return;
  if (groups.length >= 100) {
    notice("A workflow can contain up to 100 groups.", true);
    return;
  }
  const before = snapshot();
  const boxes = selectedCards.map(nodeBounds);
  const x = Math.min(...boxes.map(box => box.x)) - 24;
  const y = Math.min(...boxes.map(box => box.y)) - 49;
  const width = Math.max(...boxes.map(box => box.x + box.width)) - x + 24;
  const height = Math.max(...boxes.map(box => box.y + box.height)) - y + 24;
  const group = { id: crypto.randomUUID(), title: "Group", x, y, width, height };
  groups.unshift(group);
  recordChange(before);
  selectNodes([], null, group.id);
  redraw();
}

function toggleNodeMode(mode) {
  const frame = groups.find(group => group.id === selectedGroup);
  if (mode === "bypass" && frame) {
    toggleGroupBypass(frame);
    return;
  }
  const targets = nodes.filter(node => selection.has(node.id) && !clusterPorts.has(node.type));
  if (!targets.length) return;
  changeNodeModes(targets, targets.every(node => node.mode === mode) ? null : mode);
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

function renderModelControls(panel, node, def) {
  const kind = node.type;
  const info = modelInfo(kind);
  const { label, extensions } = def.models;
  const folderField = element("label", "field", "Model directory");
  const folderPath = element("input");
  Object.assign(folderPath, {
    type: "text", value: info.directory, spellcheck: false, title: info.directory
  });
  folderField.append(folderPath);
  folderField.title = "Shared by all nodes of this type";
  const folderActions = element("div", "folder-actions");
  const saveFolder = async path => {
    updateBackend(await modelsRequest("directory", { kind, path }));
    const current = modelInfo(kind);
    notice(current.error ?? "Model directory saved.", Boolean(current.error));
  };
  const runFolderAction = async action => {
    folderPath.disabled = true;
    const controls = [...folderActions.children];
    for (const control of controls) control.disabled = true;
    try {
      await action();
      if (kind === "load_upscale_model") redraw();
      else if (selected === node.id) showProperties();
    } catch (error) {
      notice(error.message, true);
    } finally {
      folderPath.disabled = false;
      for (const control of controls) control.disabled = false;
    }
  };
  const apply = button("Apply", () => runFolderAction(() => saveFolder(folderPath.value)));
  folderPath.addEventListener("keydown", event => {
    if (event.key === "Enter") apply.click();
  });
  folderActions.append(button("Browse…", () => runFolderAction(async () => {
    const { path } = await modelsRequest("pick", { kind });
    if (path !== null) await saveFolder(path);
  })), apply, button("Default", () => runFolderAction(() => saveFolder(null))));
  panel.append(folderField, folderActions);
  if (info.error || !info.files.length) {
    const hint = `No compatible files (${extensions.join(", ")}) in this directory.`;
    panel.append(element("p", "hint", info.error ?? hint));
  }

  const field = element("label", "field", label);
  const menu = element("select");
  const options = [...new Set(["", node.params.engine || "", ...info.files])];
  for (const name of options) {
    const text = name && !info.files.includes(name) ? name + " (missing)" : name;
    const option = element("option", "", text || `Select ${label}`);
    option.value = name;
    menu.append(option);
  }
  menu.value = node.params.engine || "";
  menu.addEventListener("change", () => {
    const before = snapshot();
    node.params.engine = menu.value;
    recordChange(before);
    redraw();
  });
  field.append(menu);
  panel.append(field, button("Refresh list", async () => {
    try {
      await refreshBackend();
      if (kind === "load_upscale_model") redraw();
      else if (selected === node.id) showProperties();
      const error = modelInfo(kind).error;
      if (error) notice(error, true);
    } catch (error) {
      notice(error.message, true);
    }
  }));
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

// Upgrade the experimental inline ImageSR paths in browser sessions and saved graphs.
function splitImageSRLoaders(data) {
  const legacy = data.nodes.filter(n => n?.type === "kandinsky_imagesr" &&
    ["model", "vae"].some(k => !n.inputs?.[k] && typeof n.params?.[k] === "string"));
  if (!legacy.length) return data;
  const graph = structuredClone(data);
  const old = graph.nodes.slice();
  let bottom = Math.max(0, ...old.map(n => (n?.y || 0) + (n?.height || 420)));
  for (const n of old) {
    if (n?.type !== "kandinsky_imagesr" || !n.params) continue;
    n.inputs ??= {};
    for (const key of ["model", "vae"]) {
      if (!n.inputs[key] && typeof n.params[key] === "string") {
        if (graph.nodes.length >= 100) throw new Error("Make room for the two ImageSR loaders in this workflow.");
        const id = crypto.randomUUID();
        graph.nodes.push({ id, type: key === "model" ? "load_diffusion_model" : "load_vae",
          x: Math.max(0, n.x - 510), y: bottom + 40, width: 455,
          params: {path: n.params[key], memory_mode: "resident"}, inputs: {} });
        bottom += 310;
        n.inputs[key] = id;
      }
      delete n.params[key];
    }
  }
  return graph;
}

function restoreWorkflow(data, depth = 0) {
  if (data?.version !== 1 || !Array.isArray(data.nodes) || data.nodes.length > 100 || depth > maxClusterDepth) {
    throw new Error("Invalid workflow format.");
  }
  data = splitImageSRLoaders(data);
  rememberMissingPorts(data);
  const ids = new Set();
  const record = value => value !== null && typeof value === "object" && !Array.isArray(value);
  const restored = data.nodes.map(node => {
    let type = node?.type;
    if (typeof type === "string" && type.startsWith("resize_") && !Object.hasOwn(definitions, type) &&
        definitions.resize_advanced && node.params && Object.keys(definitions.resize_advanced.fields).every(key => Object.hasOwn(node.params, key))) {
      type = "resize_advanced";
    }
    if (!record(node) || typeof node.id !== "string" || !/^[a-zA-Z0-9_-]{1,48}$/.test(node.id) || ids.has(node.id) ||
        typeof type !== "string" || !/^[a-zA-Z0-9_-]{1,48}$/.test(type) ||
        (node.params !== undefined && !record(node.params)) || (node.inputs !== undefined && !record(node.inputs)) ||
        !Number.isFinite(node.x) || !Number.isFinite(node.y)) {
      throw new Error("Invalid node in the workflow.");
    }
    ids.add(node.id);
    if (!Object.hasOwn(definitions, type)) {
      // Keep the original payload, not a fake native node or guessed defaults.
      const result = structuredClone(node);
      // Use only field declarations recorded by the server, not the placeholder UI.
      result.params = publicNodeParams(node);
      result.inputs ??= {};
      if (result.mode != null && !["mute", "bypass"].includes(result.mode)) throw new Error("Invalid node mode.");
      for (const value of Object.values(result.inputs)) {
        if (value == null) continue;
        const source = connection(value);
        if (typeof source?.node !== "string" || typeof source.port !== "string") {
          throw new Error("The workflow contains an invalid connection.");
        }
      }
      return result;
    }
    const result = newNode(type, node.x, node.y, node.id);
    if (definitions[type].editor === "asset" && !Object.hasOwn(node.params ?? {}, "asset")) result.params.asset = "demo";
    result.params = { ...result.params, ...node.params };
    if (type === "random_number" && Number.isFinite(result.params.seed)) {
      const { minimum, maximum } = definitions[type].fields.seed;
      result.params.seed = Math.round(Math.max(minimum, Math.min(maximum, result.params.seed)));
    }
    if (type === "cluster") {
      if (typeof result.params.title !== "string" || !result.params.title.trim() || result.params.title.length > 100) {
        throw new Error("Invalid cluster name.");
      }
      result.graph = restoreWorkflow(node.graph, depth + 1);
      if (node.values !== undefined && !record(node.values)) throw new Error("Invalid cluster settings.");
      result.values = { ...node.values };
    }
    if (Array.isArray(node.exposedFields) && !clusterPorts.has(type)) {
      const valid = type === "cluster" ? new Set([...exposedClusterFields(result)].map(field => field.alias))
        : new Set(Object.entries(definitions[type].fields).filter(([key, spec]) => canExposeField(result, key, spec))
          .map(([key]) => key));
      const retained = [...new Set(node.exposedFields)].filter(key => valid.has(key));
      if (retained.length) result.exposedFields = retained;
    }
    if (clusterPorts.has(type) && (!depth || typeof result.params.name !== "string" ||
      !result.params.name.trim() || result.params.name.length > 80 ||
      !definitions[type].fields.kind.options.some(([kind]) => kind === result.params.kind))) {
      throw new Error("Invalid cluster port.");
    }
    if (node.collapsed === true) result.collapsed = true;
    if (node.mode === "mute" || node.mode === "bypass") result.mode = node.mode;
    if (typeof node.title === "string" && node.title.trim()) result.title = node.title.trim().slice(0, 100);
    if (Number.isFinite(node.width)) result.width = clampNodeSize(node.width, NODE_LIMITS.minWidth, NODE_LIMITS.maxWidth);
    if (Number.isFinite(node.height)) result.height = clampNodeSize(node.height, NODE_LIMITS.minHeight, NODE_LIMITS.maxHeight);
    if (Number.isFinite(node.previewHeight)) {
      result.previewHeight = clampNodeSize(node.previewHeight, NODE_LIMITS.minPreviewHeight, NODE_LIMITS.maxPreviewHeight);
    }
    if (definitions[type].editor === "image-compare" && node.alignImages === true) result.alignImages = true;
    for (const [port] of nodeDefinition({ ...result, inputs: node.inputs ?? {} }).ports) {
      const value = node.inputs?.[port];
      if (value == null) continue;
      const source = connection(value);
      if (typeof source?.node !== "string" || typeof source.port !== "string") {
        throw new Error("The workflow contains an invalid connection.");
      }
      result.inputs[port] = typeof value === "string" ? value : { node: source.node, port: source.port };
    }
    return result;
  });
  const sources = new Map(restored.map(node => [node.id, node]));
  for (const node of restored) {
    for (const [port, value] of Object.entries(node.inputs)) {
      if (value == null && missingNode(node)) continue;
      const { node: source, port: output } = connection(value);
      if (!compatible(sources.get(source), output, node, port)) {
        throw new Error("The workflow contains an invalid connection.");
      }
    }
  }
  const frames = data.groups ?? [];
  if (!Array.isArray(frames) || frames.length > 100) throw new Error("Invalid node groups.");
  const groupIds = new Set();
  const restoredGroups = frames.map(group => {
    if (!record(group) || typeof group.id !== "string" || !/^[a-zA-Z0-9_-]{1,48}$/.test(group.id) ||
      groupIds.has(group.id) || typeof group.title !== "string" || group.title.length > 100 ||
      ![group.x, group.y, group.width, group.height].every(Number.isFinite) || group.width < 120 || group.height < 60) {
      throw new Error("Invalid group frame.");
    }
    groupIds.add(group.id);
    const result = { id: group.id, title: group.title, x: group.x, y: group.y, width: group.width, height: group.height };
    if (group.bypassed === true) result.bypassed = true;
    const ports = restoreGroupPorts(group.ports, restored);
    if (ports.length) result.ports = ports;
    return result;
  });
  const graph = { version: 1, nodes: restored, groups: restoredGroups };
  if (!depth && typeof data.cacheId === "string" && /^[a-f0-9]{32,64}$/.test(data.cacheId)) graph.cacheId = data.cacheId;
  if (depth && record(data.rails)) {
    const rails = {};
    for (const type of clusterPorts) {
      const point = data.rails[type];
      if (Number.isFinite(point?.x) && Number.isFinite(point.y)) rails[type] = { x: point.x, y: point.y };
    }
    if (Object.keys(rails).length) graph.rails = rails;
  }
  return graph;
}

async function openWorkflowFile(file, dropped = false) {
  if (!file) return;
  if (workflowImageFile(file)) return openWorkflowImage(file, dropped);
  if (file.size > 512 * 1024) throw new Error("Workflow file size is limited to 512 KB.");
  const bytes = await file.arrayBuffer();
  const label = file.name.replace(/\.json$/i, "");
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const version = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("");
  showWorkflow(JSON.parse(new TextDecoder().decode(bytes)), label, version, "", dropped);
}

const workflowImageFile = file => /\.(png|jpe?g|webp|tiff?)$/i.test(file.name);

function showWorkflow(data, label, version = null, folder = "", dropped = false) {
  const restored = restoreWorkflow(data);
  restored.cacheId ??= version ?? crypto.randomUUID().replaceAll("-", "");
  let tab;
  if (!activeTab.path.length && !nodes.length && !groups.length && revision === 0 && tabs.length === 1 && !activeRun) {
    tab = activeTab;
    activeTab.label = label;
    activeTab.snapshot = JSON.stringify(restored);
    activeTab.root = activeTab.canvas = restored;
    ({ nodes, groups } = restored);
    revision++;
    renderTabs();
    redraw();
    fit();
    restoreCachedPreviews(tab);
  } else tab = addTab(label, restored);
  if (version) tab.saved = { name: label.normalize("NFC"), version, folder };
  tab.protectedOriginal = hasUnknownSchema(restored);
  renderTabs();
  if (tab.protectedOriginal) notice(unknownSchemaMessage, true);
  else notice(`Opened workflow ${label}.`);
  if (dropped) window.dispatchEvent(new Event("spaghui:workflow-dropped"));
  else window.dispatchEvent(new Event("spaghui:workflow-opened"));
}

async function openWorkflowImage(file, dropped = false) {
  const response = await request("/api/workflows/image", {
    method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file
  });
  const { workflow: embedded } = await response.json();
  showWorkflow(embedded, file.name.replace(/\.[^.]+$/, ""), null, "", dropped);
}

function openSaveDialog() {
  if (activeTab.protectedOriginal || hasUnknownSchema(workflow())) {
    notice(unknownSchemaMessage, true);
    return;
  }
  saveTab = activeTab;
  workflowName.value = saveTab.label;
  byId("workflow-destination").value = saveTab.saved?.folder ?? workflowFolder;
  resetSaveDialog();
  saveDialog.showModal();
  workflowName.select();
}

function resetSaveDialog() {
  saveConflict = null;
  byId("save-confirm").textContent = "Save";
  const folder = byId("workflow-destination").value.trim();
  byId("save-feedback").textContent = `Destination · workflow/${folder}`;
}

byId("save-form").addEventListener("submit", async event => {
  event.preventDefault();
  const submit = byId("save-confirm");
  if (submit.disabled) return;
  const tab = saveTab;
  const graph = workflow(tab);
  if (tab.protectedOriginal || hasUnknownSchema(graph)) {
    byId("save-feedback").textContent = unknownSchemaMessage;
    return;
  }
  const snapshot = JSON.stringify(graph);
  const name = workflowName.value;
  const destination = byId("workflow-destination");
  const folder = destination.value.trim();
  const enteredName = name.trim().replace(/\.json$/i, "").trimEnd().normalize("NFC");
  const expected = saveConflict?.version ?? (tab.saved?.name === enteredName && tab.saved.folder === folder ? tab.saved.version : undefined);
  submit.disabled = byId("save-cancel").disabled = workflowName.disabled = destination.disabled = true;
  try {
    const response = await fetch("/api/workflows", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, folder, workflow: cleanSessionGraph(graph), expected })
    });
    const result = await response.json();
    if (response.status === 409) {
      saveConflict = result;
      submit.textContent = "Replace";
      byId("save-feedback").textContent = `“${result.name}.json” already exists. Replace it or choose a different name.`;
      return;
    }
    if (!response.ok) throw new Error(result.error || "Unable to save.");
    tab.label = result.name;
    tab.saved = result;
    tab.snapshot = snapshot;
    saveDialog.close();
    renderTabs();
    if (dockPanel === "workflows") refreshSavedWorkflows();
    notice(`Saved workflow to ${result.path}.`);
  } catch (error) {
    byId("save-feedback").textContent = error.message;
  } finally {
    submit.disabled = byId("save-cancel").disabled = workflowName.disabled = destination.disabled = false;
  }
});
workflowName.addEventListener("input", resetSaveDialog);
byId("workflow-destination").addEventListener("input", resetSaveDialog);
byId("save-cancel").onclick = () => saveDialog.close();
saveDialog.addEventListener("cancel", event => { if (byId("save-confirm").disabled) event.preventDefault(); });

function download(blob, name) {
  const link = element("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
}

function dataURL(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

async function captureWorkflowCanvas() {
  const { clientWidth: width, clientHeight: height } = board;
  if (!width || !height) throw new Error("Open the workflow canvas before exporting.");
  const copied = board.cloneNode(true);
  copied.style.cssText = `position:relative;width:${width}px;height:${height}px;margin:0`;
  const wrapper = element("div");
  const root = getComputedStyle(document.documentElement);
  wrapper.style.font = root.font;
  wrapper.style.color = root.color;
  for (const property of root) {
    if (property.startsWith("--")) wrapper.style.setProperty(property, root.getPropertyValue(property));
  }
  const style = element("style");
  style.textContent = [...document.styleSheets].flatMap(sheet => [...sheet.cssRules].map(rule => rule.cssText)).join("\n");
  wrapper.append(style, copied);
  const originals = board.querySelectorAll("img, canvas, input, select, textarea");
  const clones = copied.querySelectorAll("img, canvas, input, select, textarea");
  const imageSources = [];
  for (const [index, source] of [...originals].entries()) {
    const target = clones[index];
    if (source instanceof HTMLImageElement) {
      const url = source.currentSrc || source.src;
      if (!url || !source.naturalWidth) { target.remove(); continue; }
      imageSources.push([target, url]);
    } else if (source instanceof HTMLCanvasElement) {
      const image = element("img");
      image.className = target.className;
      image.width = source.clientWidth;
      image.height = source.clientHeight;
      image.src = source.toDataURL();
      target.replaceWith(image);
    } else if (source instanceof HTMLInputElement) {
      if (source.type !== "password" && source.type !== "file") target.setAttribute("value", source.value);
      else target.removeAttribute("value");
      target.toggleAttribute("checked", source.checked);
    } else if (source instanceof HTMLTextAreaElement) {
      target.textContent = source.value;
    } else {
      for (const [position, option] of [...target.options].entries()) {
        option.toggleAttribute("selected", source.options[position].selected);
      }
    }
  }
  const images = new Map();
  for (const [target, url] of imageSources) {
    if (!images.has(url)) images.set(url, await dataURL(await (await fetch(url)).blob()));
    target.src = images.get(url);
  }
  copied.querySelectorAll(".wire.pending, #marquee, .duplicate-ghost").forEach(item => item.remove());
  const content = new XMLSerializer().serializeToString(wrapper);
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><foreignObject width="100%" height="100%">${content}</foreignObject></svg>`;
  const image = new Image();
  image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  await image.decode();
  const canvas = element("canvas");
  const scale = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(24_000_000 / (width * height)));
  canvas.width = Math.floor(width * scale);
  canvas.height = Math.floor(height * scale);
  canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/png").split(",")[1];
}

async function exportWorkflow(png) {
  const tab = activeTab;
  const graph = cleanSessionGraph(workflow(tab));
  const sanitizedCopy = tab.protectedOriginal || hasUnknownSchema(graph);
  byId("workflow-export").hidePopover();
  const button = byId("export-workflow");
  button.disabled = true;
  try {
    const image = png ? await captureWorkflowCanvas() : undefined;
    const response = await request(`/api/workflows/export${png ? "-image" : ""}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ workflow: graph, image }),
    });
    download(await response.blob(), `${tab.label.replace(/[<>:"/\\|?*]/g, "_")}${sanitizedCopy ? "-sanitized" : ""}.${png ? "png" : "json"}`);
    notice(sanitizedCopy ? "Sanitized copy exported. Original unchanged." : png ? "Canvas PNG exported." : "Workflow JSON exported.");
  } catch (error) { notice(error.message, true); }
  finally { button.disabled = false; }
}

function updateViewer(tab) {
  const view = tab.viewer;
  const preview = byId("preview");
  const value = byId("preview-value");
  const audio = byId("preview-audio");
  byId("preview-placeholder").hidden = Boolean(view);
  audio.hidden = !view?.audio;
  if (view?.audio) audio.src = view.url;
  else if (audio.hasAttribute("src")) { audio.removeAttribute("src"); audio.load(); }
  preview.hidden = !view?.url || Boolean(view.audio);
  if (view?.url && !view.audio) preview.src = view.url;
  else preview.removeAttribute("src");
  value.hidden = !view || Boolean(view.url);
  if (view && !view.url) {
    value.textContent = displayValue(view.value);
  }
  byId("size").textContent = view?.size ?? "";
  const panel = byId("timings");
  panel.replaceChildren();
  for (const timing of tab.timings) {
    const row = element("div", "metric");
    row.append(element("span", "", timing.name),
      element("span", "", timing.cached ? "Cached" : `${timing.ms.toFixed(2)} ms`));
    panel.append(row);
  }
}

const resumable = state => state === "paused" || state === "pausing";

function updateTransport() {
  const run = activeRun;
  byId("run").disabled = Boolean(run?.command);
  byId("pause").disabled = run?.state !== "running" || Boolean(run.command);
  byId("stop").disabled = !run?.id || !["running", "paused", "pausing"].includes(run.state) || Boolean(run.command);
  for (const card of nodesLayer.querySelectorAll("[data-id]")) {
    const id = qualifyNode(card.dataset.id);
    card.classList.toggle("executing", run?.tab === activeTab && (run.node === id || run.node?.startsWith(id + "/")));
    const action = card.querySelector(".node-export");
    if (action) action.disabled = !activeTab.previews.get(qualifyNode(card.dataset.id))?.url;
  }
}

function updateRun(run, status) {
  Object.assign(run, { id: status.id, state: status.state, node: status.node });
  updateTransport();
  const step = run.names?.get(run.node);
  if (run.live) mcpLive.job(run, run.state, step);
  const messages = {
    running: step ? `Running · ${step}` : "Running…",
    pausing: "Pausing after the current node…",
    paused: "Run paused.",
    stopping: "Stopping after the current node…",
    saving: "Saving files…"
  };
  if (messages[run.state]) notice(messages[run.state]);
}

async function controlRun(action) {
  const run = activeRun;
  if (!run?.id || run.command) return;
  run.command = true;
  updateTransport();
  try {
    const response = await request(`/api/runs/${run.id}/${action}`, { method: "POST" });
    const status = await response.json();
    if (activeRun === run) updateRun(run, status);
  } catch (error) {
    notice(error.message, true);
  } finally {
    run.command = false;
    updateTransport();
  }
}

let pollingQueue = false;

// Progress of the running job at the right of the status bar: current node, its own percent, then the job total.
function drawStatusProgress(active) {
  const panel = byId("run-progress");
  panel.hidden = !active;
  if (!active) return;
  const run = activeRun?.id === active.id ? activeRun : queuedJobs.get(active.id);
  const step = active.progressNode;
  const name = step?.name ?? run?.names?.get(active.node) ?? "";
  const percent = Number.isFinite(active.progress) ? active.progress : 0;
  const states = { pausing: "Pausing…", paused: "Paused", stopping: "Stopping…", saving: "Saving…" };
  const parts = [];
  if (active.batch) parts.push(`Image ${active.batch.index} / ${active.batch.total}`);
  if (name) parts.push(step?.percent ? `${name} ${step.percent}%` : name);
  if (states[active.state]) parts.push(states[active.state]);
  const label = parts.join(" · ");
  panel.querySelector(".run-progress-node").textContent = label;
  panel.querySelector("progress").value = percent;
  panel.querySelector("strong").textContent = `${percent}%`;
  panel.title = `${active.label ?? "Job"} · ${label ? `${label} · ` : ""}Total ${percent}%`;
}

function drawQueue(queue) {
  latestQueue = queue;
  const active = queue.active;
  drawStatusProgress(active);
  byId("queue-count").textContent = queue.pending.length + Number(Boolean(active));
  const summary = byId("queue-progress-summary");
  summary.hidden = !Number.isFinite(active?.progress);
  summary.textContent = summary.hidden ? "" : ` · ${active.progress}%`;
  byId("queue-clear").disabled = !queue.pending.length;
  byId("queue-history-clear").disabled = !queue.history.length;
  byId("queue-stop-all").disabled = !queue.pending.length && !active;
  const list = byId("queue-jobs");
  const jobs = completedOnly ? queue.history.filter(job => job.state === "completed") :
    [...(active ? [active] : []), ...queue.pending, ...queue.history];
  const state = JSON.stringify([completedOnly, jobs.map(({ progress, progressNode, batch, previews, node, ...job }) => job)]);
  if (state !== previousQueue) {
    previousQueue = state;
    const rows = jobs.map(job => {
      const row = element("div", "queue-row");
      const title = element("span", "queue-job-title", job.label);
      title.title = job.error || job.label;
      row.append(title, element("span", `queue-state ${job.state}`, job.state));
      if (job.id === active?.id) {
        row.classList.add("queue-active");
        const detail = element("div", "queue-progress");
        const meter = element("progress");
        meter.max = 100;
        meter.setAttribute("aria-label", "Estimated job progress");
        detail.append(meter, element("strong"), element("span", "queue-progress-node"));
        row.append(detail);
      } else if (job.state === "queued") {
        const front = button("↑", () => editQueue(`${job.id}/front`));
        front.title = front.ariaLabel = "Move to front";
        const remove = button("×", () => editQueue(`${job.id}/cancel`));
        remove.title = remove.ariaLabel = "Cancel queued job";
        row.append(front, remove);
      } else if (job.state === "completed" && job.hasResults) {
        row.append(button("View result", () => viewJobResult(job)));
      }
      return row;
    });
    list.replaceChildren(...(rows.length ? rows : [element("p", "hint", completedOnly ? "No completed jobs yet." : "No jobs yet.")]));
  }
  const detail = list.querySelector(".queue-progress");
  if (!detail) return;
  detail.hidden = summary.hidden;
  if (detail.hidden) return;
  detail.querySelector("progress").value = active.progress;
  detail.querySelector("strong").textContent = active.batch
    ? `Total ${active.progress}% · Image ${active.batch.index} / ${active.batch.total}`
    : `Total ${active.progress}%`;
  const step = active.progressNode;
  detail.querySelector(".queue-progress-node").textContent = step ? `${step.name} · ${step.percent}%` : "";
}

async function viewJobResult(job) {
  const tab = activeTab;
  try {
    const status = await (await request(`/api/runs/${job.id}`)).json();
    if (!status.targets.length) throw new Error("This job's result has expired.");
    const response = await request(`/api/runs/${job.id}/result/${encodeURIComponent(status.targets[0])}`);
    const type = response.headers.get("Content-Type") ?? "";
    let view;
    if (type.startsWith("multipart/form-data")) {
      const result = await response.formData();
      view = { url: comparisonImageUrl(result.get("a")), image: true };
    } else if (type.startsWith("application/json")) {
      const result = await response.json();
      view = result.comparison ? { url: comparisonImageUrl(result.comparison[0]), image: true }
        : { value: result.value };
    } else {
      const data = await response.blob();
      const size = response.headers.get("X-Image-Size")?.replace("x", "×") ?? response.headers.get("X-Audio-Info");
      view = { url: URL.createObjectURL(data), size, audio: type.startsWith("audio/"), image: type.startsWith("image/") };
    }
    if (!tabs.includes(tab)) { if (view.url) URL.revokeObjectURL(view.url); return; }
    if (tab.viewer?.url) URL.revokeObjectURL(tab.viewer.url);
    tab.viewer = view;
    if (activeTab === tab) updateViewer(tab);
    byId("job-queue").hidePopover();
  } catch (error) { notice(error.message, true); }
}

async function editQueue(action) {
  try {
    const result = await request(`/api/queue/${action}`, { method: "POST" });
    drawQueue(await result.json());
    await pollQueue();
  } catch (error) { notice(error.message, true); }
}

async function refreshRunPreviews(run, status) {
  const current = () => tabs.includes(run.tab) && run.tab.root.cacheId === run.cacheId;
  if (!run.previewTypes || !current()) return;
  await run.tab.previewRefresh;
  if (!current()) return;
  const present = new Map([...graphNodes(run.tab.root)].map(({ id, node }) => [id, node.type]));
  run.previewVersions ??= new Map();
  let changed = false;
  for (const [id, version] of Object.entries(status.previews ?? {})) {
    if (run.previewVersions.get(id) === version || present.get(id) !== run.previewTypes.get(id)) continue;
    const editor = definitions[present.get(id)]?.editor;
    try {
      if (editor === "preview") {
        await readCachedPreview(run.tab, id, { latest: true, view: true });
      } else if (editor === "image-compare") {
        const response = await request(`/api/runs/${run.id}/result/${encodeURIComponent(id)}`);
        const data = await response.formData();
        if (!current()) return;
        releasePreview(run.tab.previews.get(id));
        run.tab.previews.set(id, { comparison: [data.get("a"), data.get("b")].map(comparisonImageUrl) });
      } else if (editor === "display") {
        const response = await request(`/api/runs/${run.id}/result/${encodeURIComponent(id)}`);
        if (!(response.headers.get("Content-Type") ?? "").includes("application/json")) continue;
        const payload = await response.json();
        if (!current()) return;
        const length = response.headers.get("X-Series-Length");
        releasePreview(run.tab.previews.get(id));
        run.tab.previews.set(id, { value: payload.value, size: length === null ? "" : `${length} value(s)` });
      } else continue;
      run.previewVersions.set(id, version);
      changed = true;
    } catch {
      // Retry on the next queue poll if a newer frame replaced this one.
    }
  }
  if (changed && current() && run.tab === activeTab) {
    redraw();
    updateViewer(run.tab);
  }
}

async function pollQueue() {
  if (pollingQueue) return;
  pollingQueue = true;
  try {
    const queue = await (await request("/api/queue")).json();
    drawQueue(queue);
    const status = queue.active;
    if (status) {
      const run = queuedJobs.get(status.id) ?? (activeRun?.id === status.id ? activeRun : { id: status.id });
      const changed = activeRun !== run || run.state !== status.state || run.node !== status.node;
      activeRun = run;
      if (changed && !run.command) updateRun(run, status);
      await refreshRunPreviews(run, status);
    } else if (activeRun) {
      activeRun = null;
      updateTransport();
    }
    const ended = new Set([...queue.history.map(job => job.id), ...(queue.finished ?? [])]);
    const live = new Set([...queue.pending.map(job => job.id), status?.id]);
    for (const [id, run] of queuedJobs) {
      if (ended.has(id) || (!live.has(id) && performance.now() - run.submitted > 5000)) {
        queuedJobs.delete(id);
        request(`/api/runs/${id}`).then(response => response.json()).then(run.resolve, run.reject);
      }
    }
  } finally {
    pollingQueue = false;
  }
}

function runEffects(status) {
  const messages = [];
  if (status.saved.length) messages.push(`Saved to data/outputs · ${status.saved.join(", ")}`);
  if (status.copied) messages.push("Copied to the clipboard.");
  return messages.join(" · ");
}

async function render(target = null, save = false, output = undefined, batch = {}, live = null) {
  const unavailable = [...graphNodes(workflow())].find(({ node }) => missingNode(node));
  if (unavailable) {
    if (live) throw new Error(unavailable.node.type + ": " + missingMessage);
    notice(`${unavailable.node.type}: ${missingMessage}`, true);
    return;
  }
  const previewNode = target && nodeById(target);
  if (!live && previewNode && nodeDefinition(previewNode).editor === "preview") {
    const tab = activeTab;
    try {
      await readCachedPreview(tab, qualifyNode(target), { save, view: !save, port: output });
      if (!save && tab === activeTab) { redraw(); updateViewer(tab); }
    } catch (error) { notice(error.message, true); }
    return;
  }
  const manifest = new Map([...graphNodes(workflow())].map(item => [item.id, {
    ...item, definition: nodeDefinition(item.node), mode: nodeMode(item.node, item.frames),
  }]));
  if (live && target !== null) {
    const item = manifest.get(target);
    if (!item) throw new Error("Target node not found. Inspect the tab again.");
    if (output !== undefined && !outputPorts(item.definition).some(([key]) => key === output)) {
      throw new Error("Unknown output port.");
    }
  }
  const path = live ? [] : activeTab.path;
  const scope = path.join("/");
  const terminals = [...manifest.values()].filter(({ id, node, definition, mode, path }) => {
    if (mode || (scope && !id.startsWith(scope + "/"))) return false;
    if (path.some((_, index) => manifest.get(path.slice(0, index + 1).join("/")).mode)) return false;
    if (["lut-generator", "image-compare"].includes(definition.editor) && definition.ports.some(([port]) =>
      !definition.optionalPorts.includes(port) && !node.inputs[port])) return false;
    if (node.type === "save_image" && !node.inputs.image) return false;
    if (definition.editor === "super-saver" && String(node.params.txt ?? "").trim()) return true;
    if (definition.runTarget && !["display", "super-saver"].includes(definition.editor)) return true;
    return (definition.terminal || definition.runTarget) && definition.ports.some(([port]) => node.inputs[port]);
  });
  const candidate = selectedNode();
  const selectedTarget = candidate && nodeMode(candidate) !== "mute" && Object.keys(nodeDefinition(candidate).outputTypes).length
    ? qualifyNode(candidate.id) : null;
  const internal = path.length && nodes.find(node => node.type === "cluster_output" && node.inputs.value);
  const id = (live ? target : target && qualifyNode(target)) ?? terminals.find(item => item.node.type === "output")?.id ??
    terminals[0]?.id ?? selectedTarget ?? (internal && qualifyNode(internal.id));
  if (!id) {
    if (live) throw new Error("Connect an output or specify a target node.");
    notice("Connect an output or select a node to run.", true);
    return;
  }
  const template = { tab: activeTab, revision, live, cacheId: activeTab.root.cacheId, state: "starting",
    names: new Map([...manifest].map(([id, item]) => [id, item.definition.name])),
    previewTypes: new Map([...manifest].filter(([, item]) => ["preview", "image-compare", "display"].includes(item.definition.editor))
      .map(([id, item]) => [id, item.node.type])) };
  try {
    const response = await request(live ? "/api/mcp/runs" : "/api/runs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workflow: workflow(), label: activeTab.label + (live ? " · MCP" : ""), scope, target: id, output,
        preview: !save, all: target === null && !save, ...batch })
    });
    const submitted = await response.json();
    const jobs = submitted.jobs ?? [submitted];
    for (const job of jobs) {
      for (const [nodeId, seed] of Object.entries(job.queuedSeeds ?? {})) template.tab.lastSeeds.set(nodeId, seed);
      for (const [nodeId, changes] of Object.entries(job.queuedParams ?? {})) {
        const item = manifest.get(nodeId);
        if (item && tabHasNode(template.tab, item.node)) Object.assign(item.node.params, changes);
      }
    }
    const watching = jobs.map(job => {
      const run = { ...template, id: job.id, submitted: performance.now(), batch: jobs.length > 1 };
      const finished = new Promise((resolve, reject) => queuedJobs.set(run.id, Object.assign(run, { resolve, reject })));
      return receiveRun(run, finished, manifest, id, save, output);
    });
    if (template.tab === activeTab && jobs.some(job =>
      Object.keys(job.queuedSeeds ?? {}).length || Object.keys(job.queuedParams ?? {}).length)) redraw();
    notice(jobs.length === 1 ? "Workflow added to the queue." : `${jobs.length} workflows added to the queue.`);
    pollQueue().catch(error => notice(error.message, true));
    if (live) {
      Promise.all(watching).catch(error => notice(error.message, true));
      return { id: jobs[0].id, state: jobs[0].state ?? "queued" };
    }
    await Promise.all(watching);
  } catch (error) {
    if (live) throw error;
    notice(error.message, true);
  }
}

async function receiveRun(run, finished, manifest, id, save, output) {
  const sameWorkflow = () => tabs.includes(run.tab) && run.tab.root.cacheId === run.cacheId;
  const isCurrent = () => sameWorkflow() && run.revision === (run.tab === activeTab ? revision : run.tab.revision) &&
    (save || !run.finishedAt || (run.tab.latestResult ?? 0) <= run.finishedAt);
  let status;
  let received = false;
  try {
    status = await finished;
    if (["stopped", "cancelled"].includes(status.state)) {
      notice(status.state === "stopped" ? "Run stopped." : "Queued job cancelled.");
      return;
    }
    if (status.state !== "completed") throw new Error(status.error || "The run failed.");
    run.finishedAt = status.finishedAt;
    const saved = runEffects(status);
    if (!isCurrent()) {
      notice(saved || (tabs.includes(run.tab)
        ? "The workflow changed. Run it again to update the results." : "Run completed."));
      return;
    }
    const edits = Object.entries(status.seeds ?? {}).filter(([nodeId]) => manifest.get(nodeId)?.node.type === "random_number");
    if (edits.length && !run.batch) {
      const before = snapshot(run.tab);
      const previous = run.revision;
      for (const [nodeId, seed] of edits) manifest.get(nodeId).node.params.seed = seed;
      recordChange(before, run.tab);
      run.revision = run.tab === activeTab ? revision : run.tab.revision;
      for (const job of queuedJobs.values()) {
        if (job.tab === run.tab && job.revision === previous) job.revision = run.revision;
      }
      if (run.tab === activeTab) redraw();
    }
    const displayed = status.targets.includes(id) ? id : status.targets[0];
    for (const nodeId of status.targets) {
      const definition = manifest.get(nodeId)?.definition;
      const editor = definition?.editor;
      const inline = !save && ["preview", "display", "image-compare", "listen-audio"].includes(editor);
      if (!inline && nodeId !== displayed) continue;
      const result = await request(`/api/runs/${run.id}/result/${encodeURIComponent(nodeId)}`);
      const contentType = result.headers.get("Content-Type") ?? "";
      const isValue = contentType.includes("application/json");
      const isAudio = contentType.startsWith("audio/");
      const isImage = contentType.startsWith("image/");
      const multipart = contentType.startsWith("multipart/form-data");
      const payload = multipart ? await result.formData() : isValue ? await result.json() : await result.blob();
      const comparison = multipart ? [payload.get("a"), payload.get("b")] : isValue && payload.comparison;
      const histogram = editor === "curves-pro" && output === "out_histogram" && isValue;
      const dimensions = result.headers.get("X-Image-Size")?.replace("x", "×") || result.headers.get("X-Audio-Info");
      const space = result.headers.get("X-Color-Model");
      const length = result.headers.get("X-Series-Length");
      const emptyPreview = editor === "preview" && isValue && length === "0";
      const size = [dimensions, space ? `${space} → RGB preview` : null, length === null ? null : `${length} value(s)`]
        .filter(Boolean).join(" · ");
      if (!isCurrent()) return;
      if (!save) run.tab.latestResult = run.finishedAt;
      if (save) {
        if (!isImage) throw new Error("Select an image output to export as PNG.");
        download(payload, "spaghui-output.png");
      } else {
        if (histogram) {
          const first = Array.isArray(payload.value) ? payload.value[0] : payload.value;
          curveHistograms.set(manifest.get(nodeId).node, JSON.parse(first ?? "{}"));
        }
        if (inline && (editor === "preview" && isImage || editor === "display" && isValue ||
            editor === "listen-audio" && isAudio || comparison || emptyPreview)) {
          releasePreview(run.tab.previews.get(nodeId));
          run.tab.previews.set(nodeId, comparison ? { comparison: comparison.map(comparisonImageUrl) } :
            emptyPreview ? { empty: true } : isValue ? { value: payload.value, size } :
              { url: URL.createObjectURL(payload), size, batch: batchFrom(result), cached: editor === "preview" });
        }
        if (nodeId === displayed) {
          if (run.tab.viewer?.url) URL.revokeObjectURL(run.tab.viewer.url);
          const port = output ?? Object.keys(definition?.outputTypes ?? {})[0];
          const source = { node: nodeId, port, revision: run.revision };
          const value = comparison ? "View the comparison on the node."
            : histogram ? "View the histogram on the node." : payload.value;
          run.tab.viewer = isValue || multipart ? { ...source, value }
            : { ...source, url: URL.createObjectURL(payload), size, audio: isAudio, image: isImage };
        }
      }
    }
    run.tab.timings = status.timings.map(step => ({ ...step, name: run.names.get(step.id) }));
    if (run.tab === activeTab) {
      redraw();
      updateViewer(run.tab);
    }
    notice(saved || (save ? "PNG exported." : "Preview updated."));
    received = true;
  } catch (error) {
    notice(error.message, true);
  } finally {
    if (run.live) {
      const reminder = status?.clipValidation?.map(item =>
        `Clip ${item.clip}/${item.total} · Check Validated before clip ${item.next}`).join(" / ");
      mcpLive.job(run, status?.state ?? "unavailable", reminder);
    }
    // Cached previews show the last generated image, even after edits to the graph.
    if (!received && !save && status?.previews && sameWorkflow()) {
      await refreshRunPreviews(run, status);
    }
  }
}

function arrowDelta(event) {
  const deltas = { ArrowLeft: [-20, 0], ArrowRight: [20, 0], ArrowUp: [0, -20], ArrowDown: [0, 20] };
  const delta = deltas[event.key];
  if (delta) event.preventDefault();
  return delta;
}

function clampNodeSize(value, minimum, maximum) {
  return Math.max(minimum, Math.min(maximum, value));
}

function nodeSize(width, height, preview) {
  const limits = NODE_LIMITS;
  return {
    width: Math.round(clampNodeSize(width, limits.minWidth, limits.maxWidth)),
    [preview ? "previewHeight" : "height"]: Math.round(preview
      ? clampNodeSize(height, limits.minPreviewHeight, limits.maxPreviewHeight)
      : clampNodeSize(height, limits.minHeight, limits.maxHeight)),
  };
}

function setNodeSize(card, node) {
  if (node.width) card.style.width = `${node.width}px`;
  if (node.height) {
    card.style.minHeight = `${node.height}px`;
    card.classList.add("has-height");
  }
  if (node.previewHeight) card.style.setProperty("--preview-height", `${node.previewHeight}px`);
}

function renderResizeHandle(node, card) {
  const resize = element("button", "node-resize");
  resize.type = "button";
  resize.title = "Drag to resize the node";
  resize.setAttribute("aria-label", "Resize node");
  const preview = card.querySelector(".asset-preview");
  // Batch previews replace their frame when the image changes: measure the current one.
  const height = () => (card.querySelector(".asset-preview") ?? card).offsetHeight;
  resize.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    select(node.id);
    startDrag(event, { kind: "node-resize", item: node, card, preview: Boolean(preview),
      width: card.offsetWidth, height: height() });
  });
  resize.addEventListener("keydown", event => {
    const delta = arrowDelta(event);
    if (!delta) return;
    const before = snapshot();
    Object.assign(node, nodeSize(card.offsetWidth + delta[0], height() + delta[1], Boolean(preview)));
    setNodeSize(card, node);
    recordChange(before);
    drawWires();
  });
  return resize;
}

function startDrag(event, state) {
  drag = { ...state, id: event.pointerId, x: event.clientX, y: event.clientY, dx: 0, dy: 0 };
  const capture = state.waitForMovement ? event.target : board;
  capture.setPointerCapture(event.pointerId);
}

function moveMarquee(state, event) {
  const bounds = board.getBoundingClientRect();
  const x = Math.max(0, Math.min(bounds.width, event.clientX - bounds.left));
  const y = Math.max(0, Math.min(bounds.height, event.clientY - bounds.top));
  const left = Math.min(x, state.left);
  const top = Math.min(y, state.top);
  const right = Math.max(x, state.left);
  const bottom = Math.max(y, state.top);
  const from = position(left + bounds.left, top + bounds.top);
  const to = position(right + bounds.left, bottom + bounds.top);
  marquee.hidden = false;
  setBoxPosition(marquee, left, top);
  marquee.style.width = `${right - left}px`;
  marquee.style.height = `${bottom - top}px`;
  const ids = nodes.filter(node => {
    if (clusterPorts.has(node.type)) return false;
    const box = nodeBounds(node);
    return box.x < to.x && box.x + box.width > from.x && box.y < to.y && box.y + box.height > from.y;
  }).map(node => node.id);
  selectNodes([...state.selection, ...ids], selected);
}

function moveDrag(event) {
  const { kind, card } = drag;
  const dx = event.clientX - drag.x;
  const dy = event.clientY - drag.y;
  if (drag.waitForMovement) {
    if (Math.hypot(dx, dy) < 4) return;
    drag.waitForMovement = false;
  }
  drag.dx = Math.round(dx / view.scale);
  drag.dy = Math.round(dy / view.scale);
  if (byId("setting-snap-grid").checked && ["move", "duplicate", "rail-move"].includes(kind)) {
    const anchor = kind === "rail-move" ? { x: drag.left, y: drag.top }
      : (drag.items.find(([item]) => item.id === drag.primary) ?? drag.items[0])[0];
    drag.dx = snapCoordinate(anchor.x + drag.dx) - anchor.x;
    drag.dy = snapCoordinate(anchor.y + drag.dy) - anchor.y;
  }
  if (kind === "pan") {
    view.x = drag.left + dx;
    view.y = drag.top + dy;
    setTransform();
  } else if (kind === "marquee") {
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = true;
    moveMarquee(drag, event);
  } else if (kind === "move") {
    for (const [item, element] of drag.items) setBoxPosition(element, item.x + drag.dx, item.y + drag.dy);
    drawWires();
  } else if (kind === "duplicate") {
    if (!drag.ghosts) {
      drag.ghosts = drag.items.map(([, original]) => {
        const ghost = original.cloneNode(true);
        ghost.removeAttribute("data-id");
        ghost.classList.add("duplicate-ghost");
        ghost.inert = true;
        nodesLayer.append(ghost);
        return ghost;
      });
    }
    drag.items.forEach(([item], index) => setBoxPosition(drag.ghosts[index], item.x + drag.dx, item.y + drag.dy));
  } else if (kind === "rail-move") {
    setBoxPosition(card, drag.left + drag.dx, drag.top + drag.dy);
    drawWires();
  } else if (kind === "node-resize") {
    if (!drag.dx && !drag.dy && !drag.size) return;
    drag.size = nodeSize(drag.width + drag.dx, drag.height + drag.dy, drag.preview);
    setNodeSize(card, drag.size);
    drawWires();
  } else if (kind === "group-resize") {
    drag.size = { width: Math.max(120, drag.width + drag.dx), height: Math.max(60, drag.height + drag.dy) };
    card.style.width = `${drag.size.width}px`;
    card.style.height = `${drag.size.height}px`;
    drawWires();
  }
}

function finishDrag(event) {
  moveDrag(event);
  const state = drag;
  drag = null;
  if (state.kind === "pan") return;
  if (state.kind === "duplicate") {
    for (const ghost of state.ghosts ?? []) ghost.remove();
    if (state.dx || state.dy) duplicateSelection(state);
    return;
  }
  if (state.kind === "marquee") {
    marquee.hidden = true;
    if (!state.moved && state.node) {
      const ids = new Set(state.selection);
      if (ids.has(state.node)) ids.delete(state.node);
      else ids.add(state.node);
      selectNodes(ids, state.node);
    }
    return;
  }
  if (!state.dx && !state.dy) {
    if (state.kind === "node-resize" && state.size) redraw();
    return;
  }
  const before = snapshot();
  if (state.kind === "move") {
    for (const [item] of state.items) {
      item.x += state.dx;
      item.y += state.dy;
    }
  } else if (state.kind === "rail-move") {
    setRailPosition(state.type, state.left + state.dx, state.top + state.dy);
  } else Object.assign(state.item, state.size);
  recordChange(before);
  redraw();
}

function duplicateSelection(state) {
  if (nodes.length + state.items.length > 100) {
    notice("A workflow can contain up to 100 nodes.", true);
    return;
  }
  const before = snapshot();
  const ids = new Map(state.items.map(([item]) => [item.id, crypto.randomUUID()]));
  const copies = state.items.map(([item]) => {
    const copy = structuredClone(item);
    copy.id = ids.get(item.id);
    copy.x += state.dx;
    copy.y += state.dy;
    copy.inputs = {};
    for (const [port, value] of Object.entries(item.inputs)) {
      const reference = connection(value);
      const source = ids.get(reference?.node) ?? (state.keepInputs ? reference?.node : null);
      if (source) copy.inputs[port] = reference.port === "out" ? source : { node: source, port: reference.port };
    }
    return copy;
  });
  nodes.push(...copies);
  recordChange(before);
  redraw();
  selectNodes(ids.values(), ids.get(state.primary));
}

board.addEventListener("pointerdown", event => {
  if (!activeTab || event.button !== 0) return;
  const target = event.target;
  if (spaceDown) {
    event.preventDefault();
    event.stopPropagation();
    pending = null;
    startDrag(event, { kind: "pan", left: view.x, top: view.y });
    drawWires();
  } else if (event.ctrlKey && !target.closest("button, input, select, textarea")) {
    event.preventDefault();
    event.stopPropagation();
    const bounds = board.getBoundingClientRect();
    startDrag(event, { kind: "marquee", left: event.clientX - bounds.left, top: event.clientY - bounds.top,
      selection: new Set(selection), node: target.closest(".node")?.dataset.id });
  } else if (!target.closest(".node, .cluster-rail, .group-header, .group-resize, .group-boundary")) {
    pending = null;
    select(null);
    startDrag(event, { kind: "pan", left: view.x, top: view.y });
    drawWires();
  }
}, { capture: true });

board.addEventListener("pointermove", event => {
  boardCursor = { x: event.clientX, y: event.clientY };
  cursor = position(event.clientX, event.clientY);
  if (pending && !wireDrag?.moved) drawWires();
});

document.addEventListener("pointermove", event => {
  if (drag?.id === event.pointerId) moveDrag(event);
  if (wireDrag?.pointerId !== event.pointerId) return;
  wireDrag.moved ||= Math.hypot(event.clientX - wireDrag.x, event.clientY - wireDrag.y) >= 4;
  if (wireDrag.moved) {
    cursor = position(event.clientX, event.clientY);
    drawWires();
  }
});

document.addEventListener("pointerup", event => {
  if (drag?.id === event.pointerId) finishDrag(event);
  if (wireDrag?.pointerId !== event.pointerId) return;
  const { from, to, moved, origin, search: searchOnDrop } = wireDrag;
  wireDrag = null;
  if (!moved) return;
  pending = null;
  const drop = document.elementFromPoint(event.clientX, event.clientY);
  const groupAdd = drop?.closest("[data-group-add]");
  if (groupAdd) {
    const group = groups.find(item => item.id === groupAdd.closest(".node-group").dataset.id);
    const direction = groupAdd.dataset.groupAdd;
    const endpoint = direction === "in" ? to ?? (origin && { node: origin.node.id, port: origin.key }) : !origin && from;
    if (group) exposeGroupPort(group, direction, endpoint);
    drawWires();
    return;
  }
  const add = drop?.closest("[data-cluster-add]");
  if (add) {
    const type = add.dataset.clusterAdd;
    if (type === "cluster_input" && (to || origin)) {
      addClusterPort(type, { to: to ?? { node: origin.node.id, port: origin.key } });
    } else if (type === "cluster_output" && from && !origin) {
      addClusterPort(type, { from });
    }
    drawWires();
    return;
  }
  const pin = drop?.closest(`.port[data-direction="${from ? "in" : "out"}"]`);
  const before = snapshot();
  if (pin) {
    const pinNode = nodeById(pin.dataset.node);
    if (from) {
      if (link(from, pinNode, pin.dataset.port) && origin && (origin.node !== pinNode || origin.key !== pin.dataset.port)) {
        delete origin.node.inputs[origin.key];
      }
    } else link({ node: pinNode.id, port: pin.dataset.port }, nodeById(to.node), to.port);
  } else if (origin) {
    delete origin.node.inputs[origin.key];
    notice("Connection removed.");
  } else if (searchOnDrop && drop?.closest("#board") && !drop.closest(".node, .cluster-rail, .group-header, .group-resize, .group-boundary")) {
    const point = position(event.clientX, event.clientY);
    const insert = { x: point.x - (to ? 252 : 0), y: point.y - 44 };
    openNodeMenu(event.clientX, event.clientY, insert, { from, to, point });
  }
  recordChange(before);
  redraw();
});

function cancelPointer(event) {
  if (drag?.id === event.pointerId) {
    drag = null;
    marquee.hidden = true;
    redraw();
  }
  if (wireDrag?.pointerId === event.pointerId) {
    wireDrag = null;
    drawWires();
  }
}

document.addEventListener("pointercancel", cancelPointer);
board.addEventListener("lostpointercapture", cancelPointer);

function zoomBy(factor, x, y) {
  const anchor = position(x, y);
  const rect = board.getBoundingClientRect();
  view.scale = Math.min(2.25, Math.max(.2, view.scale * factor));
  view.x = x - rect.left - anchor.x * view.scale;
  view.y = y - rect.top - anchor.y * view.scale;
  setTransform();
  drawWires();
}

function commitZoom() {
  if (!zoomEdited) return;
  zoomEdited = false;
  const text = zoomField.value.trim();
  const percent = /^\d+(?:[.,]\d+)?\s*%?$/.test(text) ? Number(text.replace(",", ".").replace("%", "")) : NaN;
  if (!Number.isFinite(percent)) { setTransform(); return; }
  const rect = board.getBoundingClientRect();
  zoomBy(percent / (100 * view.scale), rect.left + rect.width / 2, rect.top + rect.height / 2);
}

zoomField.addEventListener("focus", () => zoomField.select());
zoomField.addEventListener("input", () => { zoomEdited = true; });
zoomField.addEventListener("blur", commitZoom);
zoomField.addEventListener("keydown", event => {
  if (event.key === "Enter") {
    event.preventDefault();
    commitZoom();
    zoomField.blur();
  } else if (event.key === "Escape") {
    zoomEdited = false;
    setTransform();
    zoomField.blur();
  }
});

board.addEventListener("wheel", event => {
  if (event.target.closest("textarea, select")) return;
  event.preventDefault();
  if (event.target.closest("input") || drag) return;
  zoomBy(wheelZoomFactor(event, board.clientHeight), event.clientX, event.clientY);
}, { passive: false });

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

const collapsedCategories = new Set();
const searchCategoryState = new Map();
let paletteQuerySignature = "";
let paletteSearchRevision = 0;
let menuSearchRevision = 0;
let nodeSearchMode = "contains";
try {
  const saved = localStorage.getItem("spaghui.node-search-mode");
  if (["contains", "prefix", "regex"].includes(saved)) nodeSearchMode = saved;
} catch {}
const nodeSearchTasks = new Map();
let nodeSearchWorkerURL;

function normalizeNodeSearch(value) {
  return String(value ?? "").normalize("NFKD").replace(/\p{M}/gu, "").toLocaleLowerCase("en")
    .replace(/[_-]+/g, " ").replace(/\s+/gu, " ").trim();
}

function compileNodeSearch(query, mode = "contains") {
  const raw = String(query ?? "").trim();
  if (!raw) return { matches: () => true };
  if (mode === "regex") {
    try {
      const literal = raw.match(/^\/([\s\S]*)\/([a-z]*)$/i);
      const expression = new RegExp(literal ? literal[1] : raw, literal ? literal[2] || "i" : "i");
      return { matches: (type, def) => [def.name, def.category, def.group ?? "", type].some(value => {
        expression.lastIndex = 0;
        return expression.test(value);
      }) };
    } catch (error) {
      return { error: "Invalid regular expression: " + error.message.replace(/^Invalid regular expression:\s*/, ""), matches: () => false };
    }
  }
  const text = normalizeNodeSearch(raw);
  if (mode === "prefix") {
    return { matches: (type, def) =>
      normalizeNodeSearch(def.name).replace(/^[^\p{L}\p{N}]+/u, "").startsWith(text) };
  }
  const words = text.split(" ");
  return { matches: (type, def) => {
    const value = normalizeNodeSearch([def.name, def.category, def.group ?? "", type].join(" "));
    return words.every(word => value.includes(word));
  } };
}

function cancelNodeSearch(slot) {
  nodeSearchTasks.get(slot)?.();
}
async function filterCatalog(query, mode = nodeSearchMode, slot = "palette") {
  cancelNodeSearch(slot);
  const available = catalog.filter(([type]) => nodeAvailable(type));
  if (mode !== "regex" || !query.trim()) {
    const filter = compileNodeSearch(query, mode);
    return { entries: available.filter(([type, def]) => filter.matches(type, def)), error: filter.error };
  }
  return regexNodeSearch(available, query, slot);
}

function regexNodeSearch(entries, query, slot) {
  cancelNodeSearch(slot);
  return new Promise(resolve => {
    let worker, timer, finished = false;
    const finish = result => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      worker?.terminate();
      if (nodeSearchTasks.get(slot) === cancel) nodeSearchTasks.delete(slot);
      resolve(result);
    };
    const cancel = () => finish({ entries: [], cancelled: true });
    nodeSearchTasks.set(slot, cancel);
    try {
      if (!nodeSearchWorkerURL) {
        const source = normalizeNodeSearch.toString() + "\n" + compileNodeSearch.toString() +
          "\nself.onmessage = ({data}) => { const filter = compileNodeSearch(data.query, 'regex');" +
          "self.postMessage({ error: filter.error, ids: data.entries.filter(([type, def]) => filter.matches(type, def)).map(([type]) => type) }); };";
        nodeSearchWorkerURL = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
      }
      worker = new Worker(nodeSearchWorkerURL);
      worker.onmessage = ({ data }) => {
        const matched = new Set(data.ids);
        finish({ entries: entries.filter(([type]) => matched.has(type)), error: data.error });
      };
      worker.onerror = event => {
        event.preventDefault();
        finish({ entries: [], error: "Could not evaluate this regular expression." });
      };
      timer = setTimeout(() => finish({ entries: [], error: "This regular expression took too long. Try a simpler pattern." }), 300);
      worker.postMessage({ query, entries: entries.map(([type, def]) =>
        [type, { name: def.name, category: def.category, group: def.group ?? "" }]) });
    } catch {
      finish({ entries: [], error: "Regex search is unavailable in this browser." });
    }
  });
}

function showNodeSearchStatus(input, status, query, result) {
  input.setAttribute("aria-invalid", String(Boolean(result.error)));
  status.classList.toggle("error", Boolean(result.error));
  status.hidden = !query.trim() && !result.error;
  status.textContent = result.error || (result.entries.length === 1 ? "1 node" : result.entries.length + " nodes");
}

function syncNodeSearchControls() {
  const placeholders = { contains: "Search nodes...", prefix: "Name starts with...", regex: "Regex, e.g. ^Load.*" };
  byId("library-search").placeholder = placeholders[nodeSearchMode];
  search.placeholder = menuWire && nodeSearchMode === "contains" ? "Search compatible nodes..." : placeholders[nodeSearchMode];
  for (const control of document.querySelectorAll("[data-node-search-mode]")) {
    control.setAttribute("aria-pressed", String(control.dataset.nodeSearchMode === nodeSearchMode));
  }
}
function initializeNodeSearch() {
  syncNodeSearchControls();
  for (const control of document.querySelectorAll("[data-node-search-mode]")) {
    control.disabled = false;
    control.addEventListener("click", () => {
      nodeSearchMode = control.dataset.nodeSearchMode;
      try { localStorage.setItem("spaghui.node-search-mode", nodeSearchMode); } catch {}
      syncNodeSearchControls();
      updatePalette();
      if (!nodeMenu.hidden) updateNodeMenu();
      control.closest(".node-search-controls").querySelector("input").focus();
    });
  }
  for (const row of document.querySelectorAll(".node-search-modes")) {
    row.addEventListener("keydown", event => {
      if (event.key === " " || event.key === "Enter") event.stopPropagation();
    });
  }
  byId("toggle-categories").addEventListener("click", toggleCatalogCategories);
}

function updateCatalogToggle() {
  const groups = [...byId("palette").querySelectorAll(".catalog-group")];
  const expand = groups.some(group => !group.open);
  const control = byId("toggle-categories");
  const label = expand ? "Expand all categories" : "Collapse all categories";
  control.disabled = !groups.length;
  control.title = label;
  control.setAttribute("aria-label", label);
  control.setAttribute("aria-expanded", String(!expand && groups.length > 0));
  control.querySelector("path").setAttribute("d", expand
    ? "M6 9l6-6 6 6M6 15l6 6 6-6" : "M6 3l6 6 6-6M6 21l6-6 6 6");
}
function toggleCatalogCategories() {
  const groups = [...byId("palette").querySelectorAll(".catalog-group")];
  if (!groups.length) return;
  const expand = groups.some(group => !group.open);
  for (const category of new Set(catalog.map(([, def]) => def.category))) {
    if (expand) collapsedCategories.delete(category); else collapsedCategories.add(category);
    if (byId("library-search").value.trim()) searchCategoryState.set(category, expand);
  }
  for (const group of groups) group.open = expand;
  updateCatalogToggle();
}

async function updatePalette() {
  const revision = ++paletteSearchRevision;
  const query = byId("library-search").value.trim();
  const signature = JSON.stringify([nodeSearchMode, query]);
  if (signature !== paletteQuerySignature) {
    searchCategoryState.clear();
    paletteQuerySignature = signature;
  }
  const container = byId("palette");
  if (nodeSearchMode === "regex" && query) {
    container.replaceChildren(element("p", "hint", "Searching..."));
    byId("toggle-categories").disabled = true;
  }
  const result = await filterCatalog(query, nodeSearchMode, "palette");
  if (revision !== paletteSearchRevision || result.cancelled) return;
  showNodeSearchStatus(byId("library-search"), byId("library-search-status"), query, result);
  container.replaceChildren();
  let group, category, subsection;
  for (const [type, def] of result.entries) {
    if (category !== def.category) {
      category = def.category; subsection = null;
      group = element("details", "catalog-group");
      group.open = query ? searchCategoryState.get(category) ?? true : !collapsedCategories.has(category);
      const section = group, name = category;
      section.addEventListener("toggle", () => {
        if (!section.isConnected || signature !== paletteQuerySignature) return;
        if (query) searchCategoryState.set(name, section.open);
        else if (section.open) collapsedCategories.delete(name); else collapsedCategories.add(name);
        updateCatalogToggle();
      });
      group.append(element("summary", "", category));
      container.append(group);
    }
    if (def.group && subsection !== def.group) {
      subsection = def.group;
      group.append(element("h3", "catalog-subsection", subsection));
    }
    const entry = element("div", "catalog-entry");
    entry.draggable = true; entry.dataset.type = type;
    entry.title = `Drag ${def.name} onto the canvas`;
    entry.addEventListener("dragstart", event => {
      event.dataTransfer.setData(nodeMime, type); event.dataTransfer.effectAllowed = "copy";
    });
    entry.addEventListener("dragend", () => highlightDrop(null));
    entry.append(element("span", "catalog-icon", def.icon), element("span", "catalog-name", def.name));
    group.append(entry);
  }
  if (!group && !result.error) container.append(element("p", "hint", "No nodes found."));
  updateCatalogToggle();
}

const dockPanels = {
  nodes: ["Nodes", "library-content", "M4 12h4m8 0h4M11 7h5a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-3m0 2H8a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2h3"],
  workflows: ["Workflows", "workflows-content", "M6 8v8m2-10h8m2 2v8m-2 2h-4M4 4h4v4H4zm12 0h4v4h-4zM4 16h4v4H4zm12 0h4v4h-4zm-6 2h2"],
  console: ["Console", "console-content", "M4 4h16v16H4zm3 5 3 3-3 3m6 0h4"],
  settings: ["Settings", "settings-content", "M5 4v16m7-16v16m7-16v16M3 8h4m3 7h4m3-5h4"],
};
const dockPanelKey = "spaghui.dock-panel";
const propertiesOpenKey = "spaghui.properties-open";
let dockPanel = "nodes";
let savedWorkflows = [];
let workflowFolders = [];
let workflowFolder = "";
let workflowListing = 0;
let consoleCursor = 0;
let consoleLoading = false;

function setDockPanel(panel, remember = true, refresh = true) {
  const width = board.clientWidth;
  const height = board.clientHeight;
  const main = document.querySelector("main");
  dockPanel = panel;
  byId("toggle-categories").hidden = panel !== "nodes";
  if (panel !== "workflows") closeWorkflowMenu();
  library.hidden = !panel;
  main.classList.toggle("library-collapsed", !panel);
  main.classList.toggle("console-open", panel === "console");
  for (const [key, [title, content]] of Object.entries(dockPanels)) {
    const open = panel === key;
    byId(content).hidden = !open;
    byId(`panel-${key}`)?.setAttribute("aria-expanded", String(open));
    if (open) byId("panel-heading").textContent = title;
  }
  view.x += (board.clientWidth - width) / 2;
  view.y += (board.clientHeight - height) / 2;
  setTransform();
  if (remember) {
    try { localStorage.setItem(dockPanelKey, panel ?? "closed"); } catch {}
  }
  if (refresh) refreshDockPanel();
}

function refreshDockPanel() {
  if (dockPanel === "workflows") refreshSavedWorkflows();
  if (dockPanel === "console") refreshConsole();
  if (dockPanel === "settings") window.SpaghUIUpdates?.refresh();
}

function parentWorkflowFolder() {
  return workflowFolder ? workflowFolder.split("/").slice(0, -1).join("/") : null;
}

function draggedWorkflow(transfer) {
  try {
    const file = JSON.parse(transfer.getData(workflowMime));
    if (typeof file?.name === "string" && typeof file.folder === "string") return file;
  } catch {
    // Data from another drag source may not have a valid workflow reference.
  }
  return null;
}

function allowWorkflowMove(target, destinationFolder) {
  target.addEventListener("dragover", event => {
    if (!event.dataTransfer.types.includes(workflowMime) || destinationFolder() === null) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    target.classList.add("workflow-drop-target");
  });
  target.addEventListener("dragleave", event => {
    if (!target.contains(event.relatedTarget)) target.classList.remove("workflow-drop-target");
  });
  target.addEventListener("drop", event => {
    target.classList.remove("workflow-drop-target");
    if (!event.dataTransfer.types.includes(workflowMime)) return;
    event.preventDefault();
    const workflow = draggedWorkflow(event.dataTransfer);
    const destination = destinationFolder();
    if (workflow && destination !== null && workflow.folder !== destination) {
      manageSavedWorkflow("move", workflow.name, { folder: workflow.folder, destination });
    }
  });
}

function closeWorkflowMenu() {
  workflowMenu?.remove();
  workflowMenu = null;
}

function openWorkflowMenu(event, name, folder, rename) {
  closeWorkflowMenu();
  const menu = element("div", "workflow-menu");
  menu.setAttribute("role", "group");
  menu.setAttribute("aria-label", `Actions for ${name}`);
  menu.append(
    button("Rename", () => { closeWorkflowMenu(); rename(); }),
    button("Duplicate", () => { closeWorkflowMenu(); manageSavedWorkflow("copy", name, { folder }); }),
    button("Delete", () => { closeWorkflowMenu(); manageSavedWorkflow("delete", name, { folder }); }),
  );
  workflowMenu = menu;
  placeContextMenu(event, menu);
}

function renderSavedWorkflows() {
  closeWorkflowMenu();
  const query = byId("workflow-search").value.trim().toLocaleLowerCase();
  const names = savedWorkflows.filter(name => name.toLocaleLowerCase().includes(query));
  const list = byId("saved-workflows");
  const folder = workflowFolder;
  byId("workflow-folder").textContent = `workflow/${folder}`;
  byId("workflow-folder-up").disabled = !folder;
  const rows = workflowFolders.filter(name => name.toLocaleLowerCase().includes(query)).map(name => {
    const row = element("div", "workflow-library-row");
    const path = [folder, name].filter(Boolean).join("/");
    const item = button("▸ " + name, () => refreshSavedWorkflows(path), "saved-workflow");
    item.title = `Open ${name} or drop a workflow here`;
    allowWorkflowMove(item, () => path);
    const remove = button("×", () => manageSavedWorkflow("delete-folder", name, { folder }));
    remove.title = remove.ariaLabel = "Delete folder " + name;
    row.append(item, remove);
    return row;
  });
  rows.push(...names.map(name => {
    const row = element("div", "workflow-library-row");
    const item = element("button", "saved-workflow workflow-file", name);
    item.type = "button";
    item.draggable = true;
    item.title = `${name}\nDrag onto the canvas to open. Double-click to rename.`;
    const rename = () => editGraphLabel(item, name, 125, newName => manageSavedWorkflow("rename", name, { folder, newName }));
    item.addEventListener("dblclick", rename);
    item.addEventListener("contextmenu", event => openWorkflowMenu(event, name, folder, rename));
    item.addEventListener("keydown", event => {
      if (event.key === "F2") { event.preventDefault(); rename(); }
      if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) openWorkflowMenu(event, name, folder, rename);
    });
    item.addEventListener("dragstart", event => {
      closeWorkflowMenu();
      event.dataTransfer.setData(workflowMime, JSON.stringify({ name, folder }));
      event.dataTransfer.effectAllowed = "copyMove";
    });
    item.addEventListener("dragend", () => {
      highlightDrop(null);
      for (const target of document.querySelectorAll(".workflow-drop-target")) target.classList.remove("workflow-drop-target");
    });
    row.append(item);
    return row;
  }));
  list.replaceChildren(...(rows.length ? rows : [element("p", "hint", query ? "No matching workflows." : "No saved workflows.")]));
}

async function refreshSavedWorkflows(folder = workflowFolder) {
  const refresh = byId("refresh-workflows");
  const sequence = ++workflowListing;
  refresh.disabled = true;
  try {
    const response = await request("/api/workflows?" + new URLSearchParams({ folder }));
    const data = await response.json();
    if (sequence !== workflowListing) return;
    workflowFolder = data.folder;
    workflowFolders = data.folders;
    savedWorkflows = data.workflows;
    renderSavedWorkflows();
  } catch (error) {
    notice(error.message, true);
  } finally {
    if (sequence === workflowListing) refresh.disabled = false;
  }
}

async function manageSavedWorkflow(action, name = "", { folder = workflowFolder, newName, destination } = {}) {
  const payload = { action, folder, name, newName, destination };
  if (action === "create-folder") {
    payload.name = window.prompt("New folder name");
    if (payload.name === null) return;
  } else if (action === "copy") {
    payload.newName = window.prompt("Name of the copied workflow", name + " copy");
    if (payload.newName === null) return;
  } else if ((action === "delete" || action === "delete-folder") && !window.confirm(action === "delete-folder"
    ? `Delete folder “${name}” and everything inside it?` : `Delete workflow “${name}”?`)) return;
  try {
    const response = await request("/api/workflows/manage", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    const result = await response.json();
    const deletedFolder = [folder, name].filter(Boolean).join("/");
    for (const tab of tabs) {
      if (!tab.saved) continue;
      const matches = tab.saved.folder === folder && tab.saved.name === name;
      if (matches && action === "rename") tab.label = result.name;
      if (matches && (action === "rename" || action === "move")) tab.saved = { ...tab.saved, ...result };
      if ((matches && action === "delete") || (action === "delete-folder" &&
          (tab.saved.folder === deletedFolder || tab.saved.folder.startsWith(deletedFolder + "/")))) tab.saved = null;
    }
    renderTabs();
    await refreshSavedWorkflows();
    notice(action === "move" ? `Moved “${name}” to workflow/${result.folder}.` : "Workflow library updated.");
  } catch (error) { notice(error.message, true); }
}

async function openSavedWorkflow(name, folder, dropped = false, guard = null) {
  const existing = tabs.find(tab => tab.saved?.name === name && tab.saved.folder === folder);
  if (existing) {
    switchTab(existing);
    if (dropped) window.dispatchEvent(new Event("spaghui:workflow-dropped"));
    else window.dispatchEvent(new Event("spaghui:workflow-opened"));
    return;
  }
  try {
    const response = await request(`/api/workflows?${new URLSearchParams({ name, folder })}`);
    const entry = await response.json();
    if (guard) guard();
    const opened = tabs.find(tab => tab.saved?.name === entry.name && tab.saved.folder === entry.folder);
    if (opened) {
      switchTab(opened);
      if (dropped) window.dispatchEvent(new Event("spaghui:workflow-dropped"));
      else window.dispatchEvent(new Event("spaghui:workflow-opened"));
    }
    else showWorkflow(entry.workflow, entry.name, entry.version, entry.folder, dropped);
  } catch (error) {
    if (guard) throw error;
    notice(error.message, true);
  }
}

async function refreshConsole() {
  if (dockPanel !== "console" || consoleLoading) return;
  consoleLoading = true;
  const output = byId("console-output");
  try {
    const response = await request(`/api/logs?after=${consoleCursor}`);
    const result = await response.json();
    output.querySelector(".console-error")?.remove();
    if (result.reset) output.replaceChildren();
    for (const entry of result.entries) {
      output.append(element("p", `console-line ${entry.level.toLowerCase()}`, entry.text));
    }
    while (output.childElementCount > 500) output.firstElementChild.remove();
    consoleCursor = result.cursor;
    if (result.entries.length && byId("setting-follow").checked) output.scrollTop = output.scrollHeight;
  } catch (error) {
    if (!output.querySelector(".console-error")) output.append(element("p", "console-line error console-error", error.message));
  } finally {
    consoleLoading = false;
  }
}

const sessionKey = "spaghui.workflow-session";
const restartSessionKey = "spaghui.restart-session";
let sessionReady = false;
let sessionRecovery = false;
let lastSessionJSON = null;

function schemaType(node) {
  let type = node.type;
  // Match restoreWorkflow's legacy resize migration before discarding params.
  if (typeof type === "string" && type.startsWith("resize_") && !Object.hasOwn(definitions, type) &&
      definitions.resize_advanced && node.params &&
      Object.keys(definitions.resize_advanced.fields).every(key => Object.hasOwn(node.params, key))) {
    type = "resize_advanced";
  }
  return type;
}

function hasUnknownSchema(graph) {
  return graph.nodes.some(node => {
    const type = schemaType(node);
    return (!Object.hasOwn(definitions, type) && !Object.hasOwn(knownSchemas, type)) ||
      (type === "cluster" && hasUnknownSchema(node.graph));
  });
}

function publicNodeParams(node) {
  const type = schemaType(node);
  if (Object.hasOwn(definitions, type)) {
    const fields = definitions[type].fields ?? {};
    return Object.fromEntries(Object.entries(node.params ?? {}).filter(([key]) => !fields[key]?.password));
  }
  const fields = Object.hasOwn(knownSchemas, type) ? knownSchemas[type] : {};
  return Object.fromEntries(Object.entries(node.params ?? {}).filter(([key]) =>
    Object.hasOwn(fields, key) && fields[key] === false));
}

function cleanSessionGraph(graph) {
  const copy = structuredClone(graph);
  for (const node of copy.nodes) {
    node.params = publicNodeParams(node);
    if (node.graph) node.graph = cleanSessionGraph(node.graph);
  }
  return copy;
}

function cleanStoredSession(raw) {
  // Sanitize legacy storage before restoration or exposing a recovery download.
  const state = JSON.parse(raw);
  if (!Array.isArray(state?.tabs)) throw new Error("Invalid saved session.");
  for (const item of state.tabs) {
    item.protectedOriginal = item.protectedOriginal === true || hasUnknownSchema(item.graph);
    item.graph = cleanSessionGraph(item.graph);
  }
  return JSON.stringify(state);
}

function sessionJSON() {
  if (activeTab) storeCanvas(activeTab);
  return JSON.stringify({
    version: 1, tabNumber, active: tabs.indexOf(activeTab),
    tabs: tabs.map(tab => {
      const graph = workflow(tab);
      const clean = cleanSessionGraph(graph);
      const serialized = JSON.stringify(graph);
      return { label: tab.label, graph: clean, saved: tab.saved,
        dirty: serialized !== tab.snapshot,
        protectedOriginal: tab.protectedOriginal === true || hasUnknownSchema(graph),
        path: tab.path, views: [...tab.views] };
    }),
  });
}

function sessionStatus(message, error = false) {
  const status = byId("session-status");
  status.textContent = message;
  status.classList.toggle("error", error);
}

function persistSession() {
  if (!sessionReady || sessionRecovery || !activeTab) return false;
  try {
    const raw = sessionJSON();
    if (raw !== lastSessionJSON) {
      localStorage.setItem(sessionKey, raw);
      lastSessionJSON = raw;
    }
    if (byId("session-status").textContent !== "Open workflows are saved in this browser.")
      sessionStatus("Open workflows are saved in this browser.");
    return true;
  } catch {
    const message = "Session autosave failed. Browser storage may be full or unavailable. Export your workflows before leaving.";
    if (byId("session-status").textContent !== message) notice(message, true);
    sessionStatus(message, true);
    return false;
  }
}

function saveUpdateSession() {
  if (sessionRecovery) throw new Error("Resolve the preserved session in Settings before restarting.");
  // Keep the existing one-shot handoff for updates, including downgrades.
  try { sessionStorage.setItem(restartSessionKey, sessionJSON()); }
  catch { throw new Error("Browser session storage is full. Export your workflows before restarting."); }
}

function validSessionView(value) {
  return value && [value.x, value.y, value.scale].every(Number.isFinite) &&
    value.scale >= .2 && value.scale <= 2.25;
}

function preserveFailedSession(raw) {
  sessionRecovery = true;
  const recovery = byId("session-recovery");
  const link = element("a", "", "Download preserved workflow session");
  let url = null;
  try {
    url = URL.createObjectURL(new Blob([cleanStoredSession(raw)], { type: "application/json" }));
    link.href = url;
    link.download = "SpaghUI-preserved-session.json";
  } catch {
    link.textContent = "Invalid session; a safe recovery download is unavailable.";
  }
  recovery.replaceChildren(link, button("Replace preserved session", () => {
    if (!window.confirm("Replace the preserved session with the current open workflows? Download it first if you need it.")) return;
    sessionRecovery = false;
    if (!persistSession()) { sessionRecovery = true; return; }
    try { sessionStorage.removeItem(restartSessionKey); } catch {}
    if (url) URL.revokeObjectURL(url);
    recovery.replaceChildren();
    recovery.hidden = true;
  }));
  recovery.hidden = false;
  const message = "Could not restore the preserved session. Autosave is paused; recover or replace it in Settings.";
  sessionStatus(message, true);
  notice(message, true);
}

function restoreSession() {
  let raw = null, restart = false;
  // Scrub both durable and restart copies, even when only one is selected.
  // Malformed legacy data is not re-exported as an unfiltered recovery file.
  for (const [storageName, key, handoff] of [["sessionStorage", restartSessionKey, true],
      ["localStorage", sessionKey, false]]) {
    try {
      const storage = window[storageName];
      const saved = storage.getItem(key);
      if (saved === null) continue;
      let clean;
      try { clean = cleanStoredSession(saved); }
      catch {
        if (raw === null) { raw = saved; restart = handoff; }
        continue;
      }
      if (raw === null) { raw = clean; restart = handoff; }
      if (clean !== saved) {
        try { storage.setItem(key, clean); }
        catch { storage.removeItem(key); } // Never keep a known unsafe legacy copy.
      }
    } catch {} // Storage can be disabled or full.
  }
  if (raw === null) return false;
  try {
    const state = JSON.parse(raw);
    if ((state.version !== undefined && state.version !== 1) ||
        !Array.isArray(state.tabs) || !state.tabs.length) throw new Error("Invalid saved session.");
    // Validate every workflow before creating tabs, so a missing node cannot silently
    // replace an intact saved session with only a subset of its workflows.
    const restored = state.tabs.map(item => ({ item, graph: restoreWorkflow(item.graph) }));
    for (const { item, graph } of restored) {
      const tab = addTab(String(item.label || "Workflow"), graph);
      tab.saved = item.saved;
      tab.protectedOriginal = item.protectedOriginal === true || hasUnknownSchema(graph);
      // Older restart snapshots did not preserve the dirty flag.
      if (item.dirty !== false) tab.snapshot = "";
      const savedViews = new Map((Array.isArray(item.views) ? item.views : []).filter(entry =>
        Array.isArray(entry) && typeof entry[0] === "string" && validSessionView(entry[1]) &&
        graphAt(graph, entry[0] ? entry[0].split("/") : [])));
      tab.views = savedViews;
      if (savedViews.has("")) {
        view = { ...savedViews.get("") };
        setTransform();
        drawWires();
      }
      if (Array.isArray(item.path) && item.path.every(id => typeof id === "string") &&
          item.path.length && graphAt(graph, item.path)) openCanvas(item.path);
      storeCanvas(tab);
      const numbered = /^Workflow (\d+)$/.exec(tab.label);
      if (numbered) tabNumber = Math.max(tabNumber, Number(numbered[1]));
    }
    if (Number.isSafeInteger(state.tabNumber) && state.tabNumber >= 0) tabNumber = Math.max(tabNumber, state.tabNumber);
    if (tabs[state.active]) switchTab(tabs[state.active]);
    // Only retire the update handoff after the durable copy succeeds.
    sessionReady = true;
    if (persistSession() && restart) {
      try { sessionStorage.removeItem(restartSessionKey); } catch {}
    }
    renderTabs();
    if (tabs.some(tab => tab.protectedOriginal)) notice(unknownSchemaMessage, true);
    return true;
  } catch {
    preserveFailedSession(raw);
    return tabs.length > 0;
  }
}

function initializeSessionPersistence() {
  if (!restoreSession()) addTab();
  sessionReady = true;
  persistSession();
  // Capture changes even if a custom editor does not use recordChange(). Avoid
  // redundant storage writes when the graph and viewport have not changed.
  setInterval(() => { if (!document.hidden) persistSession(); }, 2000);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) persistSession();
  });
  window.addEventListener("pagehide", () => {
    // Native inputs normally commit on change/blur, including an edited prompt.
    if (document.activeElement?.matches("[data-param]")) document.activeElement.blur();
    persistSession();
  });
}

function initializeSettings() {
  const key = "orion4d.display-settings";
  let settings = {};
  try { settings = JSON.parse(localStorage.getItem(key)) ?? {}; } catch {}
  const skipCheck = element("input");
  skipCheck.type = "checkbox";
  skipCheck.id = "setting-skip-model-check-on-drop";
  const label = element("label");
  label.append(skipCheck, " Skip model checks when dropping a workflow");
  label.title = "You can still check the current workflow from Models.";
  byId("session-status").before(label);
  const controls = [
    ["skip-model-check-on-drop", () => {}],
    ["grid", visible => board.classList.toggle("grid-hidden", !visible)],
    ["snap-grid", () => {}],
    ["resources", visible => { document.querySelector(".resource-gauges").hidden = !visible; }],
    ["follow", follow => {
      const output = byId("console-output");
      if (follow) output.scrollTop = output.scrollHeight;
    }],
  ];
  for (const [name, apply] of controls) {
    const field = byId(`setting-${name}`);
    if (typeof settings[name] === "boolean") field.checked = settings[name];
    apply(field.checked);
    field.addEventListener("change", () => {
      apply(field.checked);
      settings = { ...settings, [name]: field.checked };
      try { localStorage.setItem(key, JSON.stringify(settings)); } catch {}
    });
  }
}

function setPropertiesOpen(open, remember = true) {
  const width = board.clientWidth;
  byId("side-content").hidden = !open;
  document.querySelector("main").classList.toggle("side-collapsed", !open);
  const toggle = byId("toggle-properties");
  toggle.setAttribute("aria-expanded", String(open));
  toggle.setAttribute("aria-label", open ? "Collapse properties" : "Expand properties");
  toggle.textContent = open ? "›" : "‹";
  view.x += (board.clientWidth - width) / 2;
  setTransform();
  if (remember) {
    try { localStorage.setItem(propertiesOpenKey, String(open)); } catch {}
  }
}

function initializePanelLayout(refresh = true) {
  // Restore the layout before restoring workflow views, so their saved
  // coordinates are not shifted by the panel setters during startup.
  let panel, properties;
  try {
    panel = localStorage.getItem(dockPanelKey);
    properties = localStorage.getItem(propertiesOpenKey);
  } catch {}
  if (panel === "closed") setDockPanel(null, false, refresh);
  else if (Object.hasOwn(dockPanels, panel) && panel !== dockPanel) setDockPanel(panel, false, refresh);
  if (properties === "false") setPropertiesOpen(false, false);
  else if (properties === "true" && byId("side-content").hidden) setPropertiesOpen(true, false);
}

function closeNodeMenu() {
  nodeMenu.hidden = true;
  menuSearchRevision++;
  cancelNodeSearch("menu");
  if (menuWire) {
    menuWire = null;
    drawWires();
  }
}

function matchingPort(type, draft) {
  const params = Object.fromEntries(Object.entries(definitions[type].fields).map(([key, spec]) => [key, spec.default]));
  const sample = { type, params };
  const def = nodeDefinition(sample);
  if (draft.from) {
    const source = nodeById(draft.from.node);
    if (!source) return null;
    const kind = outputType(source, draft.from.port);
    const ports = def.ports.filter(([port]) =>
      compatible(source, draft.from.port, sample, port) &&
      (source.type !== "primitive" || kind !== "any" || primitiveMode(sample, port)));
    return ports.find(([port]) => portType(def, port, false) === kind)?.[0] ?? ports[0]?.[0] ?? null;
  }
  const target = nodeById(draft.to.node);
  if (!target || (type === "primitive" && !primitiveMode(target, draft.to.port))) return null;
  const kind = portType(nodeDefinition(target), draft.to.port, false);
  const ports = outputPorts(def).filter(([port]) => compatible(sample, port, target, draft.to.port));
  return ports.find(([port]) => outputType(sample, port) === kind)?.[0] ?? ports[0]?.[0] ?? null;
}

async function updateNodeMenu() {
  const revision = ++menuSearchRevision;
  const draft = menuWire;
  const query = search.value;
  const matches = byId("node-matches");
  matches.replaceChildren();
  const filtered = await filterCatalog(query, nodeSearchMode, "menu");
  if (revision !== menuSearchRevision || draft !== menuWire || filtered.cancelled) return;
  for (const [type, def] of filtered.entries) {
    const port = menuWire ? matchingPort(type, menuWire) : null;
    if (menuWire && port === null) continue;
    const result = button("", () => {
      addNode(type, menuPosition, menuWire, port);
      closeNodeMenu();
    }, "node-match");
    result.append(element("span", "catalog-icon", def.icon), element("span", "", def.name),
                  element("small", "", def.category));
    matches.append(result);
  }
  showNodeSearchStatus(search, byId("node-search-status"), query, { error: filtered.error, entries: matches.children });
  if (!matches.children.length && !filtered.error) matches.append(element("p", "hint", "No nodes found."));
}

function openNodeMenu(x, y, insertion = position(x, y), draft = null) {
  if (!catalog.length) return;
  menuWire = draft;
  menuPosition = insertion;
  search.value = "";
  syncNodeSearchControls();
  search.placeholder = nodeSearchMode !== "contains" ? search.placeholder : draft ? "Search compatible nodes…" : "Search nodes…";
  updateNodeMenu();
  nodeMenu.hidden = false;
  nodeMenu.style.left = `${Math.max(8, Math.min(x, window.innerWidth - nodeMenu.offsetWidth - 8))}px`;
  nodeMenu.style.top = `${Math.max(8, Math.min(y, window.innerHeight - nodeMenu.offsetHeight - 8))}px`;
  search.focus();
}

async function updateResources() {
  if (document.hidden) return;
  try {
    const usage = await (await request("/api/resources")).json();
    for (const [name, percent] of Object.entries(usage)) {
      const gauge = byId(`usage-${name}`);
      const available = Number.isFinite(percent);
      gauge.style.setProperty("--progress", available ? `${Math.round(percent)}%` : "0%");
      gauge.querySelector("b").textContent = available ? `${Math.round(percent)}%` : "–";
      gauge.title = available ? `${name.toUpperCase()} · ${percent.toFixed(1)}%`
        : `${name.toUpperCase()} · unavailable`;
    }
  } catch {
    // A failed measurement leaves the latest sample visible.
  }
}

byId("toggle-library").onclick = () => {
  const previous = dockPanel;
  setDockPanel(null);
  byId(`panel-${previous}`)?.focus();
};
byId("workflow-search").addEventListener("input", renderSavedWorkflows);
byId("refresh-workflows").onclick = () => refreshSavedWorkflows();
byId("workflow-folder-add").onclick = () => manageSavedWorkflow("create-folder");
byId("workflow-folder-up").onclick = () => {
  const folder = parentWorkflowFolder();
  if (folder !== null) refreshSavedWorkflows(folder);
};
allowWorkflowMove(byId("workflow-folder-up"), parentWorkflowFolder);
byId("toggle-properties").onclick = () => setPropertiesOpen(byId("side-content").hidden);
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
byId("run").onclick = () => activeRun && resumable(activeRun.state) ? controlRun("resume") : render();
byId("queue-clear").onclick = () => editQueue("clear");
byId("queue-history-clear").onclick = () => editQueue("clear-history");
byId("queue-stop-all").onclick = () => editQueue("stop-all");
byId("queue-add").onclick = () => {
  const count = byId("queue-batch");
  if (count.reportValidity()) render(null, false, undefined, { count: count.valueAsNumber });
};
for (const [id, filter] of [["queue-all", false], ["queue-completed", true]]) {
  byId(id).onclick = () => {
    completedOnly = filter;
    byId("queue-all").setAttribute("aria-pressed", String(!filter));
    byId("queue-completed").setAttribute("aria-pressed", String(filter));
    if (latestQueue) drawQueue(latestQueue);
  };
}
byId("pause").onclick = () => controlRun("pause");
byId("stop").onclick = () => controlRun("stop");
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
  const rail = byId("panel-rail");
  for (const [key, [title, content, icon]] of Object.entries(dockPanels)) {
    const control = iconButton(title, icon, () => setDockPanel(dockPanel === key ? null : key), "panel-toggle");
    control.id = `panel-${key}`;
    control.dataset.panel = key;
    control.setAttribute("aria-controls", content);
    control.setAttribute("aria-expanded", String(dockPanel === key));
    control.append(element("span", "", title));
    rail.append(control);
  }
  for (const [label, icon, axis, position] of alignmentOptions) {
    byId("alignment").append(iconButton(label, icon, () => alignNodes(axis, position), "alignment-button"));
  }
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
  setInterval(refreshConsole, 700);
  updateResources();
  setInterval(updateResources, 2200);
}

initialize().catch(error => notice(error.message, true));
