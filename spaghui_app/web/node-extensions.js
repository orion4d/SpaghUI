"use strict";

const nodeWeb = new Map();
const nodeWebDisposers = new WeakMap();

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
