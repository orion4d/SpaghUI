"use strict";

// Only native, typed controls are editable. A checkpoint is selected from the
// server catalogue; the agent never supplies a directory to the picker.
function mcpCanSet(spec, key = "", def = null, node = null) {
  if (!spec || spec.password || spec.hidden || spec.readOnly || !mcpSafeKey(key)) return false;
  if (!["text", "select", "number", "boolean", "color"].includes(spec.kind ?? "number")) return false;
  if (node && new Set(nodeWeb.get(node.type)?.hiddenFields ?? []).has(key)) return false;
  if (node?.graph && node.type === "cluster" && key !== "title") return mcpCanWireTo(node, key);
  if (def?.editor === "checkpoint" && key === "path") return true;
  if (["lora-stack", "dynamic-splitter"].includes(def?.editor)) return false;
  const name = key.replace(/([a-z])([A-Z])/g, "$1_$2");
  return !/(^|_)(password|passphrase|secret|token|key|auth|credentials?|url|host|endpoint|path|folder|directory|filename|filepath|file|code|script|command|javascript|shell|json)(_|$)/i.test(name);
}

// A cluster widget has a generated ID. Check each underlying field by its
// original name, including fan-out and nested clusters, before editing it.
function mcpCanWireTo(node, key) {
  if (!mcpSafeKey(key) || missingNode(node)) return false;
  if (node.type === "cluster") {
    return node.graph.nodes.every(inner => Object.entries(inner.inputs).every(([port, ref]) =>
      connection(ref)?.node !== key || mcpCanWireTo(inner, port)));
  }
  const def = definitions[node.type];
  if ((node.type === "ultimate_sd_upscale" && key === "upscale_model") ||
      (def.editor === "checkpoint" && key === "path") || (def.models && key === "engine")) return false;
  return !Object.hasOwn(def.fields, key) || mcpCanSet(def.fields[key], key, def, node);
}

function mcpSafeKey(key) {
  return typeof key === "string" && !["__proto__", "prototype", "constructor"].includes(key);
}

function mcpRelativeModel(value) {
  return typeof value === "string" && value.length <= 4096 && !/[:\\\0]/.test(value) &&
    value.split("/").every(part => part && part !== "." && part !== ".." && !part.startsWith("~"));
}

async function mcpCheckpointFiles(type) {
  const def = Object.hasOwn(definitions, type) ? definitions[type] : null;
  if (def?.models) return modelInfo(type).files.filter(mcpRelativeModel);
  const upscale = type === "ultimate_sd_upscale";
  if (!def || (!upscale && def.editor !== "checkpoint")) return [];
  const response = await request(upscale ? "/api/ultimate-sd-upscale/models" : "/api/checkpoints", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(upscale ? {} : { kind: portType(def, "out", true), path: "" })
  });
  return (await response.json()).files.filter(mcpRelativeModel);
}

function mcpFieldValue(spec, value) {
  if (value === null) return Boolean(spec.optional);
  switch (spec.kind ?? "number") {
    case "number": return Number.isFinite(value) && (Number(spec.step) !== 1 || Number.isSafeInteger(value)) &&
      value >= (spec.minimum ?? -Infinity) && value <= (spec.maximum ?? Infinity);
    case "select": return spec.options.some(([option]) => option === value);
    case "boolean": return typeof value === "boolean";
    case "color": return typeof value === "string" && /^#[\da-f]{6}$/i.test(value);
    case "text": {
      if (typeof value !== "string" || value.includes("\0")) return false;
      const length = Array.from(value).length;
      return length <= (spec.maximumLength ?? 65536) && length >= (spec.minimumLength ?? 0);
    }
    default: return false;
  }
}

// Trace actual dependencies through cluster rails. Treating every cluster as
// one vertex would reject valid independent paths through two different outputs.
function mcpValidateGraph(root) {
  const index = new Map(Array.from(graphNodes(root), item => [item.id, item]));
  // index_workflow wires a receiver to the sender in its own canvas, even
  // though the saved workflow contains no link. A muted sender is a fallback.
  const senders = new Map(), muted = new Map();
  const busKey = ({ path, node }) => JSON.stringify([path, node.params.name ?? "message"]);
  for (const item of index.values()) {
    if (item.node.type !== "secret_bus_set") continue;
    const key = busKey(item);
    if (item.node.mode === "mute") {
      if (!muted.has(key)) muted.set(key, item);
    } else {
      if (senders.has(key)) throw new Error("More than one sender for the same text bus.");
      senders.set(key, item);
    }
  }
  const visiting = new Set(), done = new Set();
  function visit(item, output) {
    const { id, node, path, frames } = item;
    if (node.type === "cluster" && nodeMode(node, frames) !== "bypass") {
      if (output) visit(index.get(id + "/" + output));
      return;
    }
    if (done.has(id)) return;
    if (visiting.has(id)) throw new Error("The edit would create a cycle.");
    visiting.add(id);
    if (node.type === "cluster_input") {
      const owner = index.get(path.join("/"));
      follow(owner, node.id, owner.node.inputs[node.id]);
    } else if (node.type === "secret_bus_get") {
      const key = busKey(item);
      const sender = senders.get(key) ?? muted.get(key);
      if (sender) visit(sender, "out");
    } else {
      for (const [key, value] of Object.entries(node.inputs)) follow(item, key, value);
    }
    visiting.delete(id);
    done.add(id);
  }
  function follow(item, key, value) {
    if (value == null) return;
    const link = connection(value);
    const source = index.get(qualifyNode(link.node, item.path));
    if (!source || (!missingNode(source.node) && !missingNode(item.node) &&
        !compatible(source.node, link.port, item.node, key))) {
      throw new Error("Invalid connection at " + item.id + "." + key);
    }
    visit(source, link.port);
  }
  for (const item of index.values()) visit(item);
}

function mcpDetach(graph, id, output = null) {
  for (const node of graph.nodes) {
    for (const [key, value] of Object.entries(node.inputs)) {
      const from = connection(value);
      if (from?.node !== id || (output !== null && from.port !== output)) continue;
      delete node.inputs[key];
    }
  }
}

function mcpRemoveNode(root, graph, path, node) {
  graph.nodes.splice(graph.nodes.indexOf(node), 1);
  mcpDetach(graph, node.id);
  for (const group of graph.groups) {
    if (!group.ports) continue;
    group.ports = group.ports.filter(port => port.node !== node.id);
    if (!group.ports.length) delete group.ports;
  }
  if (!clusterPorts.has(node.type)) return;
  const parent = graphAt(root, path.slice(0, -1));
  const owner = parent.nodes.find(item => item.id === path.at(-1));
  for (const group of parent.groups) {
    if (!group.ports) continue;
    group.ports = group.ports.filter(port => port.node !== owner.id || port.port !== node.id);
    if (!group.ports.length) delete group.ports;
  }
  if (node.type === "cluster_input") {
    delete owner.inputs[node.id];
    delete owner.values[node.id];
  } else {
    mcpDetach(parent, owner.id, node.id);
  }
}

// Invalidate the affected subgraph in the old AND new topology. A removed
// cluster output has already lost its consumers in the new graph.
function mcpStaleNodes(previous, draft, path, affected) {
  const stale = new Set(path.length && affected.size ? [path[0]] : affected);
  for (const id of stale) {
    for (const graph of [previous, draft]) {
      for (const node of graph.nodes) {
        if (Object.values(node.inputs).some(value => connection(value)?.node === id)) stale.add(node.id);
      }
    }
  }
  return id => id && stale.has(id.split("/")[0]);
}

const mcpOperationKeys = {
  add: ["type", "as", "x", "y", "params"],
  set: ["id", "params"],
  categories: ["id", "categories", "preset", "replace_all"],
  clip_prompts: ["id", "prompts"],
  extender_clip: ["id", "action", "clip_number", "prompt", "duration", "confirm_invalidation"],
  move: ["id", "x", "y"],
  mode: ["id", "mode"],
  remove: ["id"],
  connect: ["from", "output", "to", "input", "replace"],
  disconnect: ["to", "input"]
};

async function mcpEditGraph(operations, clusterPath = "", guard = () => {}, project = null) {
  const record = value => value !== null && typeof value === "object" && !Array.isArray(value);
  const identifier = id => mcpSafeKey(id) && /^[a-zA-Z0-9_-]{1,48}$/.test(id);
  const coordinate = value => {
    if (!Number.isFinite(value) || Math.abs(value) > 1000000) throw new Error("Invalid canvas coordinate.");
    return value;
  };
  if (!Array.isArray(operations) || (project ? operations.length !== 0 : !operations.length) || operations.length > 100) {
    throw new Error("Expected 1 to 100 operations.");
  }
  if (typeof clusterPath !== "string") throw new Error("Invalid cluster path.");
  const path = clusterPath ? clusterPath.split("/") : [];
  if (path.length > maxClusterDepth || !path.every(identifier)) throw new Error("Invalid cluster path.");
  const tab = activeTab, start = revision;
  const before = snapshot(), draft = structuredClone(tab.root);
  const graph = graphAt(draft, path);
  if (!graph) throw new Error("Cluster not found.");
  const aliases = new Map(), changed = new Set(), affected = new Set();
  const details = [], added = [], removed = [], catalogs = new Map();
  const previousInvalidations = new Map();
  const full = id => qualifyNode(id, path);
  const original = new Set(graph.nodes.map(node => node.id));
  let reposition = false;

  function find(ref) {
    if (typeof ref !== "string") throw new Error("Expected a node ID.");
    const id = ref.includes("/") ? ref.split("/").at(-1) : aliases.get(ref) ?? ref;
    if (!identifier(id) || (ref.includes("/") && full(id) !== ref)) throw new Error("Invalid node scope.");
    const node = graph.nodes.find(item => item.id === id);
    if (!node || missingNode(node)) throw new Error("Unknown or unavailable node: " + ref);
    return node;
  }

  async function setFields(node, params, adding = false) {
    if (!record(params) || (!adding && !Object.keys(params).length)) throw new Error("Expected non-empty params.");
    const def = definitions[node.type];
    const resizeH3 = node.type === "h3_extender" && (Object.hasOwn(params, "width") || Object.hasOwn(params, "height"));
    for (const [key, value] of Object.entries(params)) {
      if (!mcpSafeKey(key)) throw new Error("Invalid parameter key.");
      if (node.inputs[key] != null) throw new Error("Disconnect input before setting " + key + ".");
      if (node.type === "h3_extender" && ["generation_mode", "motion_context", "refine_enabled", "resolution_mode"].includes(key) &&
          !(resizeH3 && key === "resolution_mode" && value === "manual" && node.params.resolution_mode === "manual")) {
        throw new Error("Use set_extender_mode for " + key + ".");
      }
      const widget = node.type === "cluster" && key !== "title";
      const fields = widget ? nodeDefinition(node).fields : def.fields;
      const engine = def.models && key === "engine";
      if (!engine) {
        const spec = Object.hasOwn(fields, key) && fields[key];
        if (!mcpCanSet(spec, key, def, node)) throw new Error("Unknown or protected parameter: " + key);
        if (!mcpFieldValue(spec, value)) throw new Error("Invalid parameter value for " + key + ".");
      }
      if ((def.editor === "checkpoint" && key === "path") || engine ||
          (node.type === "ultimate_sd_upscale" && key === "upscale_model")) {
        if (!catalogs.has(node.type)) catalogs.set(node.type, await mcpCheckpointFiles(node.type));
        if (value !== "" && !catalogs.get(node.type).includes(value)) throw new Error("Model not in catalogue.");
      }
      if ((node.type === "cluster" && key === "title" && (!value.trim() || value.length > 100)) ||
          (clusterPorts.has(node.type) && key === "name" && (!value.trim() || value.length > 80))) {
        throw new Error("Invalid cluster name.");
      }
      (widget ? node.values : node.params)[key] = value;
    }
    if (resizeH3) details.push({ id: full(node.id), ...mcpExtender.syncResolution(node) });
  }

  // Only the dedicated New Project command has permission to clear disk state.
  // Build and validate the entire replacement before issuing the native reset.
  if (project) {
    const node = find(project.node_id);
    details.push({ id: full(node.id), ...mcpExtender.fresh(node, project) });
    changed.add(node.id);
    affected.add(node.id);
  }
  for (const op of operations) {
    if (!record(op) || typeof op.op !== "string" || !Object.hasOwn(mcpOperationKeys, op.op) ||
        Object.keys(op).some(key => key !== "op" && !mcpOperationKeys[op.op].includes(key))) {
      throw new Error("Unknown operation or unexpected argument.");
    }
    let node;
    if (op.op === "add") {
      const type = op.type;
      if (!identifier(type) || !Object.hasOwn(definitions, type) || type === "qwen_model_loader" ||
          (clusterPorts.has(type) && !path.length) || (type === "cluster" && path.length >= maxClusterDepth)) {
        throw new Error("Unknown or unavailable node type.");
      }
      if (graph.nodes.length >= 100) throw new Error("Canvas node limit reached.");
      const right = clusterPorts.has(type) ? 0 :
        graph.nodes.reduce((x, item) => Math.max(x, item.x + (item.width ?? 320) + 60), 0);
      node = newNode(type, coordinate(op.x === undefined ? right : op.x), coordinate(op.y === undefined ? 0 : op.y));
      if (definitions[type].models) node.params.engine = modelInfo(type).files[0] ?? "";
      if (op.as !== undefined) {
        if (!identifier(op.as) || aliases.has(op.as) || original.has(op.as) ||
            graph.nodes.some(item => item.id === op.as)) throw new Error("Invalid or duplicate alias.");
        aliases.set(op.as, node.id);
      }
      if (op.params !== undefined) await setFields(node, op.params, true);
      graph.nodes.push(node);
      added.push({ id: full(node.id), type, as: op.as });
      reposition = true;
    } else if (op.op === "connect" || op.op === "disconnect") {
      node = find(op.to);
      const key = op.input, def = nodeDefinition(node);
      if (!def.ports.some(([port]) => port === key) || !mcpCanWireTo(node, key)) {
        throw new Error("Unknown or protected input.");
      }
      if (op.op === "disconnect") {
        if (node.inputs[key] == null) throw new Error("Input is not connected.");
        delete node.inputs[key];
      } else {
        const source = find(op.from);
        if (!mcpSafeKey(op.output) || !compatible(source, op.output, node, key)) {
          throw new Error("Unknown or incompatible ports.");
        }
        const from = { node: source.id, port: op.output };
        if (op.replace !== undefined && typeof op.replace !== "boolean") throw new Error("Expected boolean replace.");
        if (node.inputs[key] != null && !samePort(connection(node.inputs[key]), from) && op.replace !== true) {
          throw new Error("Input already connected. Specify replace=true to replace it.");
        }
        if (definitions[source.type].editor === "primitive" && source.params.mode === "auto") {
          const mode = primitiveMode(node, key);
          if (!mode) throw new Error("Unsupported primitive input.");
          // Read the exposed widget as unconnected, including on replace.
          const value = node.type === "cluster"
            ? clusterInputFallbacks({ ...node, inputs: {} }).get(key)?.value
            : node.params[key] ?? def.fields[key]?.default;
          source.params.mode = mode;
          if (value != null) source.params[mode] = value;
          affected.add(source.id);
        }
        node.inputs[key] = op.output === "out" ? source.id : from;
      }
    } else {
      node = find(op.id);
      if (op.op === "categories") details.push({ id: full(node.id), ...await mcpCrea.edit(node, op) });
      if (["clip_prompts", "extender_clip"].includes(op.op)) {
        details.push({ id: full(node.id), ...mcpExtender.edit(node, op, previousInvalidations, full(node.id)) });
      }
      if (op.op === "set") await setFields(node, op.params);
      if (op.op === "remove") {
        mcpRemoveNode(draft, graph, path, node);
        removed.push(full(node.id));
      }
      if (op.op === "move") {
        if (clusterPorts.has(node.type)) throw new Error("Cluster rails are positioned automatically.");
        const mode = nodeMode(node, graph.groups);
        node.x = coordinate(op.x);
        node.y = coordinate(op.y);
        reposition = true;
        changed.add(node.id);
        if (mode === nodeMode(node, graph.groups)) continue;
      }
      if (op.op === "mode") {
        if (clusterPorts.has(node.type) || !["mute", "bypass", "normal"].includes(op.mode)) {
          throw new Error("Invalid mode for this node.");
        }
        if (op.mode === "normal") delete node.mode;
        else node.mode = op.mode;
      }
    }
    changed.add(node.id);
    affected.add(node.id);
  }

  mcpValidateGraph(draft);
  // Catalogue lookups may have yielded to a different tab, an edit or a job.
  const checkDraft = () => {
    guard();
    if (activeTab !== tab || revision !== start || before.path.join("/") !== tab.path.join("/") ||
        before.graph !== JSON.stringify(workflow(tab)) ||
        [...graphNodes(tab.root)].some(({ node }) => fileUploads.get(node)?.size || assetUploads.has(node))) {
      throw new Error("Workflow changed or busy. Inspect again before editing.");
    }
  };
  checkDraft();
  if (previousInvalidations.size) {
    const changes = Array.from(previousInvalidations, ([owner_id, ids]) =>
      ({ owner_id, history_clip_ids: [...ids], validated: false }));
    before.fl2va = await mcpExtender.applyValidations(changes, checkDraft);
  }
  if (project) {
    const result = await mcpExtender.reset(project.node_id, checkDraft);
    Object.assign(details[0], result);
    try { checkDraft(); } catch {
      throw new Error("H3 cache reset, but the workflow changed. Inspect again before editing.");
    }
  }
  const highlights = [...changed].filter(id => graph.nodes.some(item => item.id === id));
  const stale = mcpStaleNodes(tab.root, draft, path, affected);
  const ids = new Set(Array.from(graphNodes(draft), item => item.id));
  storeCanvas(tab);
  const old = { ...tab, undo: tab.undo.slice(), redo: tab.redo.slice(), views: new Map(tab.views) };
  try {
    tab.root = draft;
    // recordChange operates on tab.root, while tab.canvas still refers to
    // the old graph until openCanvas switches to the staged one.
    recordChange(before);
    if (tab.undo.at(-1) !== before) {
      tab.root = old.root;
      if (before.fl2va?.length) await mcpExtender.applyValidations(before.fl2va, () => {});
      return { changed: false, details, cluster_path: tab.path.join("/"), added: [], removed: [],
        selected: [...selection].map(id => qualifyNode(id, tab.path)) };
    }
    mcpValidateGraph(draft); // includes native dynamic socket compaction
    tab.previews = new Map([...old.previews].filter(([id, preview]) => ids.has(id) && (!stale(id) || preview.cached)));
    tab.lastSeeds = new Map([...old.lastSeeds].filter(([id]) => ids.has(id) && !stale(id)));
    if (stale(tab.viewer?.node)) tab.viewer = null;
    if (affected.size) tab.timings = [];
    openCanvas(path, highlights.at(-1));
    if (removed.length) pruneExposedFields();
    selectNodes(highlights, highlights.at(-1));
    if (reposition) fit();
    storeCanvas(tab);
  } catch (error) {
    Object.assign(tab, old);
    ({ nodes, groups, selected, selection, selectedGroup, view, revision } = old);
    redraw();
    updateViewer(tab);
    updatePalette();
    if (before.fl2va?.length) await mcpExtender.applyValidations(before.fl2va, () => {});
    throw error;
  }
  for (const [id, preview] of old.previews) if (!tab.previews.has(id)) releasePreview(preview);
  if (old.viewer?.url && !tab.viewer) URL.revokeObjectURL(old.viewer.url);
  return { changed: true, details, cluster_path: clusterPath, added, removed, selected: highlights.map(full) };
}
