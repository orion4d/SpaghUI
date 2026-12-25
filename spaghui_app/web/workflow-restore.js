"use strict";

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
