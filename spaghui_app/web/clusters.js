"use strict";

const clusterPorts = new Set(["cluster_input", "cluster_output"]);
const clusterWidgetKinds = new Set(["number", "text", "boolean", "color"]);
const exposableFieldKinds = new Set([...clusterWidgetKinds, "select", "file"]);
const customFieldEditors = new Set(["color-picker", "dynamic-splitter", "lora-stack"]);
const maxClusterDepth = 8;
let clusterPortMenu = null;

function* clusterWidgetMatches(cluster, entries) {
  const byId = new Map(entries.map(entry => [entry.id, entry]));
  for (const node of cluster.graph?.nodes ?? []) {
    if (missingNode(node)) continue; // An unavailable node cannot supply a cluster widget.
    for (const [key, value] of Object.entries(node.inputs)) {
      const source = connection(value);
      const entry = byId.get(source?.node);
      if (!entry || source.port !== "out") continue;
      const field = nodeDefinition(node).fields[key];
      if (!field || field.password || !clusterWidgetKinds.has(field.kind) ||
        !["any", field.kind].includes(entry.params.kind)) continue;
      const values = node.type === "cluster" ? node.values : node.params;
      yield [entry, { ...field, default: values[key] ?? field.default }];
    }
  }
}

function clusterWidgets(cluster, entries) {
  const widgets = Object.create(null);
  for (const [entry, field] of clusterWidgetMatches(cluster, entries)) {
    widgets[entry.id] ??= { ...field, label: ["Input", "Entrée"].includes(entry.params.name) ? field.label : entry.params.name };
  }
  return widgets;
}

function clusterInputFallbacks(cluster) {
  const widgets = new Map();
  for (const [entry, field] of clusterWidgetMatches(cluster, cluster.graph.nodes.filter(node => node.type === "cluster_input"))) {
    if (cluster.inputs[entry.id]) continue;
    if (!widgets.has(entry.id)) widgets.set(entry.id, []);
    widgets.get(entry.id).push(field);
  }
  const fallbacks = new Map();
  for (const [id, fields] of widgets) {
    const first = fields[0];
    let value = cluster.values[id] ?? (fields.every(field => field.default === first.default) ? first.default : undefined);
    if (value == null) continue;
    if (first.kind === "number" && Number.isFinite(value)) {
      value = Math.min(first.maximum ?? Infinity, Math.max(first.minimum ?? -Infinity, value));
      if (first.step === 1) {
        const floor = Math.floor(value);
        value = value - floor === 0.5 && floor % 2 === 0 ? floor : Math.round(value);
      }
    }
    fallbacks.set(id, { id, field: first, value });
  }
  return fallbacks;
}

function clusterOwner() {
  const path = activeTab.path;
  if (!path.length) return null;
  return graphAt(activeTab.root, path.slice(0, -1)).nodes.find(node => node.id === path.at(-1));
}

function canExposeField(node, key, spec) {
  return spec && !spec.password && exposableFieldKinds.has(spec.kind ?? "number") &&
    !clusterPorts.has(node.type) &&
    !customFieldEditors.has(nodeDefinition(node).editor) &&
    !(node.type === "curves_pro" && key === "all_curves_json");
}

function* exposedClusterFields(cluster) {
  const graph = cluster.graph;
  for (const node of graph.nodes) {
    if (!node.exposedFields?.length) continue;
    if (node.type === "cluster") {
      for (const binding of exposedClusterFields(node)) {
        if (node.exposedFields.includes(binding.alias)) yield { ...binding, alias: node.id + "/" + binding.alias };
      }
    } else {
      const def = nodeDefinition(node);
      for (const key of node.exposedFields) {
        const spec = def.fields[key];
        if (!canExposeField(node, key, spec)) continue;
        const checkpoint = def.editor === "checkpoint" && key === "path";
        yield { alias: node.id + "/" + key, target: node, graph, key, spec, checkpoint,
          label: checkpoint ? def.name + " · " + spec.label : spec.label };
      }
    }
  }
}

function updateFieldExposure(node, key, exposed) {
  const before = snapshot();
  const fields = (node.exposedFields ?? []).filter(item => item !== key);
  if (exposed) fields.push(key);
  if (fields.length) node.exposedFields = fields;
  else delete node.exposedFields;
  if (!exposed) pruneExposedFields();
  recordChange(before);
  redraw();
}

function pruneExposedFields() {
  const graph = workflow();
  for (let length = activeTab.path.length; length > 0; length--) {
    const path = activeTab.path.slice(0, length);
    const cluster = graphAt(graph, path.slice(0, -1)).nodes.find(node => node.id === path.at(-1));
    if (!cluster.exposedFields) continue;
    const valid = new Set([...exposedClusterFields(cluster)].map(field => field.alias));
    const retained = cluster.exposedFields.filter(key => valid.has(key));
    if (retained.length) cluster.exposedFields = retained;
    else delete cluster.exposedFields;
  }
}

function showClusterFieldChoices(panel, node) {
  if (!clusterOwner() || clusterPorts.has(node.type)) return;
  const def = nodeDefinition(node);
  const fields = node.type === "cluster" ? [...exposedClusterFields(node)].map(({ alias, label }) => [alias, label])
    : visibleNodeFields(node, def).filter(([key, spec]) => canExposeField(node, key, spec))
      .map(([key, spec]) => [key, spec.label]);
  if (!fields.length) return;
  const section = element("div", "cluster-field-choices");
  section.append(element("strong", "", "Expose fields"));
  for (const [index, [key, label]] of fields.entries()) {
    const control = element("label");
    const input = element("input");
    input.type = "checkbox";
    input.checked = node.exposedFields?.includes(key) ?? false;
    input.addEventListener("change", () => {
      updateFieldExposure(node, key, input.checked);
      byId("properties").querySelectorAll(".cluster-field-choices input")[index]?.focus();
    });
    control.append(input, element("span", "", label));
    section.append(control);
  }
  panel.append(section);
}

function fieldExposureMenu(row, node, key, label) {
  if (!clusterOwner()) return;
  row.addEventListener("contextmenu", event => {
    if (event.target.closest(".port")) return;
    const exposed = node.exposedFields?.includes(key);
    const menu = element("div", "cluster-port-menu");
    menu.setAttribute("aria-label", label);
    menu.append(button(exposed ? "Remove from cluster" : "Expose on cluster", () => {
      closeClusterPortMenu();
      updateFieldExposure(node, key, !exposed);
    }));
    showClusterMenu(event, menu);
  });
}

function nodeDefinition(node) {
  const definition = node && (Object.hasOwn(definitions, node.type) ? definitions[node.type] : missingDefinition(node));
  if (definition?.dynamicPortPattern) {
    const pattern = new RegExp(definition.dynamicPortPattern);
    const used = Object.keys(node.inputs ?? {}).map(key => key.match(pattern)).filter(Boolean);
    // Optional named groups allow independent growable socket families.
    // Existing patterns still use the first capture and a single family.
    const group = match => match.groups?.group ?? "";
    const index = match => Number(match.groups?.index ?? match[1]);
    const counts = new Map();
    for (const match of used) {
      const key = group(match);
      counts.set(key, Math.max(counts.get(key) ?? 1, index(match) + 1));
    }
    return { ...definition, name: node.title || definition.name,
      ports: definition.ports.filter(([key]) => {
        const match = key.match(pattern);
        return !match || index(match) <= (counts.get(group(match)) ?? 1);
      }) };
  }
  const editor = definition?.editor;
  if (editor === "dynamic-splitter") {
    const config = splitterConfig(node);
    const outputs = definition.outputs.flatMap(([port, label], index) => {
      if (!index) return [[port, label]];
      const row = config[index - 1];
      return row && !row.removed ? [[port, String(row.label || label)]] : [];
    });
    return { ...definition, outputs, name: node.title || definition.name };
  }
  if (editor === "color-pro" || editor === "super-saver") {
    const prefix = editor === "color-pro" ? "fx_" : "alpha_";
    const used = Object.keys(node.inputs ?? {}).filter(port => port.startsWith(prefix));
    const count = 1 + Math.max(0, ...used.map(port => Number(port.slice(prefix.length)) || 0));
    const ports = definition.ports.filter(([port]) => !port.startsWith(prefix) || Number(port.slice(prefix.length)) <= count);
    return { ...definition, ports, name: node.title || definition.name };
  }
  if (node?.type === "cluster") {
    const entries = (node.graph?.nodes ?? []).filter(item => item.type === "cluster_input");
    const exits = (node.graph?.nodes ?? []).filter(item => item.type === "cluster_output");
    const fields = clusterWidgets(node, entries);
    return { ...definition, name: node.params.title,
      fields,
      ports: entries.map(item => [item.id, fields[item.id]?.label ?? item.params.name]),
      portTypes: Object.fromEntries(entries.map(item => [item.id, item.params.kind])),
      outputs: exits.map(item => [item.id, item.params.name]),
      outputTypes: Object.fromEntries(exits.map(item => [item.id, item.params.kind])),
    };
  }
  if (node?.type === "cluster_input") {
    return { ...definition, outputs: [["out", node.params.name]], outputTypes: { out: node.params.kind } };
  }
  if (node?.type === "cluster_output") {
    return { ...definition, ports: [["value", node.params.name]], portTypes: { value: node.params.kind },
      outputs: [], outputTypes: { out: node.params.kind } };
  }
  return definition && node.title ? { ...definition, name: node.title } : definition;
}

function qualifyNode(id, path = activeTab.path) {
  return [...path, id].join("/");
}

function graphAt(root, path) {
  let graph = root;
  for (const id of path) {
    graph = graph?.nodes.find(node => node.id === id && node.type === "cluster")?.graph;
  }
  return graph;
}

function* graphNodes(graph, path = []) {
  for (const node of graph.nodes) {
    yield { node, path, id: qualifyNode(node.id, path), frames: graph.groups };
    if (node.type === "cluster") yield* graphNodes(node.graph, [...path, node.id]);
  }
}

function graphDepth(node) {
  if (node.type !== "cluster") return 0;
  return 1 + Math.max(0, ...node.graph.nodes.map(graphDepth));
}

function tabHasNode(tab, node) {
  if (!tabs.includes(tab)) return false;
  for (const item of graphNodes(workflow(tab))) if (item.node === node) return true;
  return false;
}

function storeCanvas(tab) {
  Object.assign(tab.canvas, { nodes, groups });
  Object.assign(tab, { nodes, groups, selected, selection, selectedGroup, view, revision });
  tab.views.set(tab.path.join("/"), view);
}

function openCanvas(path, selectId = null) {
  storeCanvas(activeTab);
  closeClusterPortMenu();
  const graph = graphAt(activeTab.root, path);
  if (!graph) return;
  const remembered = activeTab.views.get(path.join("/"));
  Object.assign(activeTab, { path, canvas: graph });
  ({ nodes, groups } = graph);
  selection = new Set(selectId ? [selectId] : []);
  selected = selectId;
  selectedGroup = null;
  pending = null;
  wireDrag = null;
  setEyedropper(null);
  closeNodeMenu();
  view = remembered ?? { x: 0, y: 0, scale: 1 };
  setTransform();
  redraw();
  if (!remembered) fit();
  updateViewer(activeTab);
  updatePalette();
  updateTransport();
}

function renderClusterPath() {
  const bar = byId("graph-path");
  const path = activeTab.path;
  bar.hidden = path.length === 0;
  byId("cluster-in").hidden = byId("cluster-out").hidden = !path.length;
  bar.replaceChildren();
  if (!path.length) return;
  const root = button("Main workflow", () => openCanvas([], path[0]), "cluster-crumb");
  bar.append(root);
  path.forEach((id, index) => {
    const parent = graphAt(activeTab.root, path.slice(0, index));
    const title = parent.nodes.find(node => node.id === id).params.title;
    const crumb = index === path.length - 1 ? element("span", "cluster-crumb", title)
      : button(title, () => openCanvas(path.slice(0, index + 1), path[index + 1]), "cluster-crumb");
    const separator = element("span", "cluster-separator", "›");
    separator.setAttribute("aria-hidden", "true");
    bar.append(separator, crumb);
  });
}

function groupContainsAnchor(group, node) {
  return node.x >= group.x && node.x < group.x + group.width &&
    node.y >= group.y && node.y < group.y + group.height;
}

function nodeMode(node, frames = groups) {
  if (!node) return null;
  return node.mode || (nodeInBypassedGroup(node, frames) ? "bypass" : null);
}

function nodeInBypassedGroup(node, frames = groups) {
  return !clusterPorts.has(node.type) && frames.some(group => group.bypassed && groupContainsAnchor(group, node));
}

function toggleGroupBypass(group) {
  const before = snapshot();
  if (group.bypassed) delete group.bypassed;
  else group.bypassed = true;
  invalidateDownstream(nodes.filter(node => groupContainsAnchor(group, node)).map(node => node.id));
  recordChange(before);
  redraw();
  updateViewer(activeTab);
}

function editGraphLabel(caption, current, limit, commit) {
  if (!caption?.isConnected) return;
  const input = element("input", "graph-label-edit");
  Object.assign(input, { type: "text", maxLength: limit, value: current });
  input.setAttribute("aria-label", "Rename");
  caption.replaceWith(input);
  let finished = false;
  function finish(save) {
    if (finished || !input.isConnected) return;
    finished = true;
    const value = input.value.trim();
    input.replaceWith(caption);
    if (save && value && value !== current) commit(value);
  }
  input.addEventListener("blur", () => finish(true));
  input.addEventListener("keydown", event => {
    if (event.key === "Enter" || event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      finish(event.key === "Enter");
    }
  });
  input.focus();
  input.select();
}

function beginGroupRename(group, caption) {
  selectNodes([], null, group.id);
  editGraphLabel(caption, group.title, 100, title => {
    const before = snapshot();
    group.title = title;
    recordChange(before);
    redraw();
  });
}

function beginNodeRename(node, caption) {
  select(node.id);
  editGraphLabel(caption, nodeDefinition(node).name, 100, title => {
    const before = snapshot();
    if (node.type === "cluster") node.params.title = title;
    else node.title = title;
    recordChange(before);
    redraw();
  });
}

function selectedForCluster() {
  const frame = groups.find(group => group.id === selectedGroup);
  return { frame, members: nodes.filter(node => !clusterPorts.has(node.type) &&
    (selection.has(node.id) || (frame && groupContainsAnchor(frame, node)))) };
}

function encapsulateSelection() {
  const { frame, members } = selectedForCluster();
  if (!members.length) return;
  if (activeTab.path.length + 1 + Math.max(...members.map(graphDepth)) > maxClusterDepth) {
    notice("Workflows support up to eight nested cluster levels.", true);
    return;
  }
  const moved = new Set(members.map(node => node.id));
  const before = snapshot();
  const boxes = members.map(nodeBounds);
  const x = Math.min(...boxes.map(box => box.x));
  const y = Math.min(...boxes.map(box => box.y));
  const right = Math.max(...boxes.map(box => box.x + box.width));
  const cluster = newNode("cluster", x, y);
  cluster.params.title = frame?.title || "Cluster";
  if (frame?.bypassed) cluster.mode = "bypass";
  const entries = new Map();
  const exits = new Map();
  const changes = [];

  for (const node of nodes) {
    for (const [port, value] of Object.entries(node.inputs)) {
      const source = connection(value);
      const input = moved.has(node.id) && !moved.has(source.node);
      const output = !moved.has(node.id) && moved.has(source.node);
      if (!input && !output) continue;
      const peers = input ? entries : exits;
      const key = JSON.stringify(source);
      let boundary = peers.get(key);
      if (!boundary) {
        const origin = nodeById(source.node);
        const name = input ? nodeDefinition(node).ports.find(([id]) => id === port)?.[1]
          : outputPorts(nodeDefinition(origin)).find(([id]) => id === source.port)?.[1];
        const type = input ? "cluster_input" : "cluster_output";
        boundary = newNode(type, input ? x - 280 : right + 44, y + peers.size * 140);
        boundary.params.name = (name || boundary.params.name).slice(0, 80);
        boundary.params.kind = outputType(origin, source.port);
        peers.set(key, boundary);
        if (input) cluster.inputs[boundary.id] = value;
        else boundary.inputs.value = value;
      }
      changes.push([node, port, input ? boundary.id : { node: cluster.id, port: boundary.id }]);
    }
  }
  const childNodes = [...entries.values(), ...members, ...exits.values()];
  if (childNodes.length > 100) {
    notice("Each canvas supports up to 100 nodes, including cluster ports.", true);
    return;
  }
  const innerFrames = groups.filter(group => group !== frame && nodes.some(node => moved.has(node.id) &&
    groupContainsAnchor(group, node)) && nodes.every(node => !groupContainsAnchor(group, node) || moved.has(node.id)));
  cluster.graph = { version: 1, nodes: childNodes, groups: innerFrames };
  if (activeTab.path.length) {
    const keys = [...exposedClusterFields(cluster)].map(field => field.alias);
    if (keys.length) {
      cluster.exposedFields = keys;
      let replacements = new Map(keys.map(key => [key, cluster.id + "/" + key]));
      for (let length = activeTab.path.length; length > 0; length--) {
        const id = activeTab.path[length - 1];
        const owner = graphAt(activeTab.root, activeTab.path.slice(0, length - 1)).nodes.find(node => node.id === id);
        if (owner.exposedFields) owner.exposedFields = owner.exposedFields.map(key => replacements.get(key) ?? key);
        replacements = new Map([...replacements].map(([old, next]) => [id + "/" + old, id + "/" + next]));
      }
    }
  }
  for (const [node, port, value] of changes) node.inputs[port] = value;
  for (const id of moved) clearNodeResult(id);
  nodes = [...nodes.filter(node => !moved.has(node.id)), cluster];
  groups = groups.filter(group => group !== frame && !innerFrames.includes(group));
  recordChange(before);
  select(cluster.id);
  redraw();
  updateViewer(activeTab);
  notice("Cluster created. Open it to edit its ports.");
}

function dissolveCluster(cluster) {
  if (!nodes.includes(cluster)) return;
  const before = snapshot();
  const outer = nodes.filter(node => node !== cluster);
  const byId = new Map(outer.map(node => [node.id, node]));
  const members = cluster.graph.nodes.filter(node => !clusterPorts.has(node.type));
  const x = members.length ? Math.min(...members.map(node => node.x)) : cluster.x;
  const y = members.length ? Math.min(...members.map(node => node.y)) : cluster.y;
  const dx = cluster.x - x;
  const dy = cluster.y - y;

  const moved = new Map();
  for (const node of members) {
    const copy = structuredClone(node);
    if (byId.has(node.id) || node.id === cluster.id) copy.id = crypto.randomUUID();
    copy.x += dx;
    copy.y += dy;
    moved.set(node.id, copy);
    byId.set(copy.id, copy);
  }

  const entries = new Set(cluster.graph.nodes.filter(node => node.type === "cluster_input").map(node => node.id));
  const exits = new Map(cluster.graph.nodes.filter(node => node.type === "cluster_output").map(node => [node.id, node]));
  const fallbacks = clusterInputFallbacks(cluster);
  // Follow links through either side of the cluster, including an input wired straight to an output.
  function resolve(reference, inside, seen = new Set()) {
    const source = connection(reference);
    if (!source) return null;
    if (inside && entries.has(source.node)) {
      if (source.port !== "out" || seen.has("in/" + source.node)) return null;
      seen.add("in/" + source.node);
      const upstream = cluster.inputs[source.node];
      return upstream ? resolve(upstream, false, seen) : fallbacks.get(source.node) ?? null;
    }
    if (!inside && source.node === cluster.id) {
      if (seen.has("out/" + source.port)) return null;
      seen.add("out/" + source.port);
      return resolve(exits.get(source.port)?.inputs.value, true, seen);
    }
    const origin = inside ? moved.get(source.node) : byId.get(source.node);
    return origin ? { node: origin.id, port: source.port } : null;
  }

  const constants = new Map();
  let incompatible = false;
  function reconnect(node, port, source, originallyBypassed = false) {
    if (source?.field) {
      const field = nodeDefinition(node).fields[port];
      if (field?.kind === source.field.kind && !field.password && !originallyBypassed && nodeMode(node) !== "bypass") {
        return { value: source.value };
      }
      if (!definitions.primitive) {
        incompatible = true;
        return {};
      }
      if (!constants.has(source.id)) {
        const constant = newNode("primitive", cluster.x - 300, cluster.y + 150 * constants.size);
        const mode = source.field.kind === "number" && Number(source.field.step) === 1 ? "integer" : source.field.kind;
        Object.assign(constant.params, { mode, [mode]: source.value });
        constants.set(source.id, constant);
        byId.set(constant.id, constant);
      }
      source = { node: constants.get(source.id).id, port: "out" };
    }
    if (source && !compatible(byId.get(source.node), source.port, node, port)) incompatible = true;
    return { source };
  }

  function applyInput(node, port, { source, value }) {
    if (source) node.inputs[port] = source;
    else {
      delete node.inputs[port];
      if (value !== undefined) (node.type === "cluster" ? node.values : node.params)[port] = value;
    }
  }

  const inputTargets = new Map([...entries].map(id => [id, []]));
  for (const member of members) {
    const node = moved.get(member.id);
    const bypassed = nodeMode(member, cluster.graph.groups) === "bypass";
    for (const [port, reference] of Object.entries(node.inputs)) {
      const inlet = inputTargets.get(connection(reference).node);
      if (inlet) inlet.push({ node: node.id, port });
      applyInput(node, port, reconnect(node, port, resolve(reference, true), bypassed));
    }
  }

  const changes = [];
  for (const node of outer) {
    for (const [port, reference] of Object.entries(node.inputs)) {
      if (connection(reference).node === cluster.id) {
        changes.push([node, port, reconnect(node, port, resolve(reference, false))]);
      }
    }
  }
  if (incompatible) {
    notice("Disconnect incompatible cluster ports before dissolving the cluster.", true);
    return;
  }

  const innerGroups = cluster.graph.groups;
  const contents = [...moved.values(), ...constants.values()];
  if (outer.length + contents.length > 100 || groups.length + innerGroups.length > 100) {
    notice("Dissolving this cluster would exceed the canvas limit of 100 nodes or 100 groups.", true);
    return;
  }

  const groupIds = new Set(groups.map(group => group.id));
  const nextNodes = [...outer, ...contents];
  const nextGroups = [...groups];
  for (const group of innerGroups) {
    const copy = { ...group, x: group.x + dx, y: group.y + dy };
    if (groupIds.has(copy.id)) copy.id = crypto.randomUUID();
    groupIds.add(copy.id);
    const ports = restoreGroupPorts(group.ports?.map(binding => ({ ...binding, node: moved.get(binding.node)?.id })), contents);
    if (ports.length) copy.ports = ports;
    else delete copy.ports;
    nextGroups.push(copy);
  }
  for (const group of groups) {
    if (!group.ports?.some(binding => binding.node === cluster.id)) continue;
    const bindings = group.ports.flatMap(binding => {
      if (binding.node !== cluster.id) return [binding];
      if (binding.direction === "in") {
        return (inputTargets.get(binding.port) ?? []).map(target => ({ ...binding, ...target }));
      }
      const source = resolve({ node: cluster.id, port: binding.port }, false);
      const target = source?.field ? constants.get(source.id) : byId.get(source?.node);
      return target && contents.includes(target)
        ? [{ ...binding, node: target.id, port: source.field ? "out" : source.port }] : [];
    });
    const ports = restoreGroupPorts(bindings, nextNodes);
    if (ports.length) group.ports = ports;
    else delete group.ports;
  }

  // Update the paths used by fields that are also exposed on enclosing clusters.
  let aliases = new Map();
  for (const { alias } of exposedClusterFields(cluster)) {
    const separator = alias.indexOf("/");
    aliases.set(cluster.id + "/" + alias, moved.get(alias.slice(0, separator)).id + alias.slice(separator));
  }
  for (let length = activeTab.path.length; length > 0; length--) {
    const id = activeTab.path[length - 1];
    const owner = graphAt(activeTab.root, activeTab.path.slice(0, length - 1)).nodes.find(node => node.id === id);
    if (owner.exposedFields) owner.exposedFields = owner.exposedFields.map(key => aliases.get(key) ?? key);
    aliases = new Map([...aliases].map(([old, next]) => [id + "/" + old, id + "/" + next]));
  }

  closeClusterPortMenu();
  for (const change of changes) applyInput(...change);
  clearNodeResult(cluster.id);
  if (pending?.node === cluster.id) pending = null;
  nodes = nextNodes;
  groups = nextGroups;
  pruneExposedFields();
  recordChange(before);
  invalidateDownstream(changes.map(([node]) => node.id));
  selectNodes(contents.map(node => node.id));
  redraw();
  updateViewer(activeTab);
  notice("Cluster dissolved.");
}

function openClusterNodeMenu(event, cluster) {
  const menu = element("div", "cluster-port-menu");
  menu.setAttribute("aria-label", "Cluster actions");
  menu.append(
    button("Open cluster", () => openCanvas([...activeTab.path, cluster.id])),
    button("Dissolve cluster", () => {
      closeClusterPortMenu();
      dissolveCluster(cluster);
    })
  );
  showClusterMenu(event, menu);
}

function removeExternalPorts(removed) {
  if (!activeTab.path.length) return;
  const path = activeTab.path;
  const parent = graphAt(activeTab.root, path.slice(0, -1));
  const owner = parent.nodes.find(node => node.id === path.at(-1));
  for (const boundary of removed) {
    if (boundary.type === "cluster_input") {
      delete owner.inputs[boundary.id];
      delete owner.values[boundary.id];
    }
    if (boundary.type !== "cluster_output") continue;
    for (const node of parent.nodes) {
      for (const [port, reference] of Object.entries(node.inputs)) {
        if (samePort(connection(reference), { node: owner.id, port: boundary.id })) delete node.inputs[port];
      }
    }
  }
}

function validPortChange() {
  const root = workflow();
  const scope = activeTab.path;
  const check = graph => {
    const byId = new Map(graph.nodes.map(node => [node.id, node]));
    return graph.nodes.every(node => Object.entries(node.inputs).every(([port, reference]) => {
      const from = connection(reference);
      return compatible(byId.get(from.node), from.port, node, port);
    }));
  };
  return check(activeTab.canvas) && check(graphAt(root, scope.slice(0, -1)));
}

function createsCycle(from, target, port) {
  const root = workflow();
  const seen = new Set();

  function reaches(reference, path) {
    if (!reference) return false;
    const graph = graphAt(root, path);
    const node = graph.nodes.find(item => item.id === reference.node);
    if (!node) return false;
    const cluster = node.type === "cluster" && nodeMode(node, graph.groups) !== "bypass";
    if (node === target && !cluster) return true;
    const key = JSON.stringify([path, node.id, cluster ? reference.port : null]);
    if (seen.has(key)) return false;
    seen.add(key);
    if (cluster) {
      const boundary = node.graph.nodes.find(item => item.type === "cluster_output" && item.id === reference.port);
      return reaches(connection(boundary?.inputs.value), [...path, node.id]);
    }
    if (node.type === "cluster_input") {
      const parentPath = path.slice(0, -1);
      const owner = graphAt(root, parentPath).nodes.find(item => item.id === path.at(-1));
      return (owner === target && node.id === port) ||
        reaches(connection(owner.inputs[node.id]), parentPath);
    }
    return Object.values(node.inputs).some(value => reaches(connection(value), path));
  }

  return reaches(from, activeTab.path);
}

function nodeAvailable(type) {
  const depth = activeTab?.path.length ?? 0;
  return !clusterPorts.has(type) && type !== "qwen_model_loader" && (type !== "cluster" || depth < maxClusterDepth);
}

function addClusterPort(type, wire = null) {
  if (!activeTab.path.length) return;
  if (nodes.length >= 100) {
    notice("Each canvas supports up to 100 nodes, including cluster ports.", true);
    return;
  }
  const inlet = type === "cluster_input";
  const endpoint = inlet ? wire?.to : wire?.from;
  if (wire && !endpoint) return;
  const before = snapshot();
  const boundary = newNode(type, 0, 0);
  const peer = endpoint && nodeById(endpoint.node);
  if (peer) {
    const def = nodeDefinition(peer);
    const titles = inlet ? def.ports : outputPorts(def);
    const name = titles.find(([key]) => key === endpoint.port)?.[1];
    const kind = inlet ? portType(def, endpoint.port, false) : outputType(peer, endpoint.port);
    if (name) boundary.params.name = name.slice(0, 80);
    if (definitions[type].fields.kind.options.some(([candidate]) => candidate === kind)) boundary.params.kind = kind;
  }
  nodes.push(boundary);
  if (peer) {
    const linked = inlet ? link({ node: boundary.id, port: "out" }, peer, endpoint.port)
      : link(endpoint, boundary, "value");
    if (!linked) {
      nodes.pop();
      return;
    }
  }
  recordChange(before);
  select(boundary.id);
  redraw();
}

function clusterPortLabel(node) {
  const fallback = definitions[node.type].fields.name.default;
  if (node.params.name !== fallback) return node.params.name;
  if (node.type === "cluster_input") {
    return nodeDefinition(clusterOwner()).fields[node.id]?.label ?? fallback;
  }
  const reference = connection(node.inputs.value);
  const source = reference && nodeById(reference.node);
  return source ? outputPorts(nodeDefinition(source)).find(([key]) => key === reference.port)?.[1] ?? fallback : fallback;
}

function renameClusterPort(node, label) {
  editGraphLabel(label, clusterPortLabel(node), 80, name => {
    const before = snapshot();
    node.params.name = name;
    recordChange(before);
    redraw();
  });
}

function closeClusterPortMenu() {
  clusterPortMenu?.remove();
  clusterPortMenu = null;
}

function placeContextMenu(event, menu) {
  event.preventDefault();
  event.stopPropagation();
  document.body.append(menu);
  const bounds = event.currentTarget.getBoundingClientRect();
  menu.style.left = `${Math.max(0, Math.min(event.clientX || bounds.left, innerWidth - menu.offsetWidth))}px`;
  menu.style.top = `${Math.max(0, Math.min(event.clientY || bounds.bottom, innerHeight - menu.offsetHeight))}px`;
  menu.querySelector("button")?.focus();
}

function showClusterMenu(event, menu) {
  closeClusterPortMenu();
  clusterPortMenu = menu;
  placeContextMenu(event, menu);
}

function openClusterPortMenu(event, node, label) {
  const menu = element("div", "cluster-port-menu");
  menu.setAttribute("role", "group");
  menu.setAttribute("aria-label", `Port ${clusterPortLabel(node)}`);
  const menuType = element("select");
  menuType.setAttribute("aria-label", "Port type");
  for (const [kind, title] of definitions[node.type].fields.kind.options) {
    const option = element("option", "", title);
    option.value = kind;
    menuType.append(option);
  }
  menuType.value = node.params.kind;
  menuType.addEventListener("change", () => {
    const before = snapshot();
    const old = node.params.kind;
    node.params.kind = menuType.value;
    if (!validPortChange()) {
      node.params.kind = menuType.value = old;
      notice("Disconnect incompatible links before changing the port type.", true);
      return;
    }
    recordChange(before);
    closeClusterPortMenu();
    redraw();
  });
  const rename = button("Rename port", () => { closeClusterPortMenu(); renameClusterPort(node, label); });
  const remove = button("Delete port", () => { closeClusterPortMenu(); select(node.id); removeSelected(); });
  menu.append(rename, menuType, remove);
  showClusterMenu(event, menu);
}

function renderClusterRails() {
  if (!activeTab.path.length) return;
  const boxes = nodes.filter(node => !clusterPorts.has(node.type)).map(nodeBounds);
  const left = boxes.length ? Math.min(...boxes.map(box => box.x)) : 240;
  const right = boxes.length ? Math.max(...boxes.map(box => box.x + box.width)) : 500;
  const top = boxes.length ? Math.min(...boxes.map(box => box.y)) : 60;
  for (const type of clusterPorts) {
    const inlet = type === "cluster_input";
    const title = inlet ? "Cluster inputs" : "Cluster outputs";
    const rail = element("section", `cluster-rail ${inlet ? "cluster-rail-in" : "cluster-rail-out"}`);
    rail.setAttribute("aria-label", title);
    const point = activeTab.canvas.rails?.[type] ?? { x: inlet ? left - 204 : right + 46, y: top + 30 };
    setBoxPosition(rail, point.x, point.y);
    const grip = element("button", "cluster-rail-grip");
    grip.type = "button";
    const moveLabel = inlet ? "Move the input rail" : "Move the output rail";
    grip.title = moveLabel;
    grip.setAttribute("aria-label", moveLabel);
    const move = event => {
      if (event.button !== 0) return;
      startDrag(event, { kind: "rail-move", card: rail, type, left: point.x, top: point.y });
    };
    grip.addEventListener("pointerdown", move);
    rail.addEventListener("pointerdown", event => {
      if (event.target === rail) move(event);
    });
    grip.addEventListener("keydown", event => {
      const delta = arrowDelta(event);
      if (!delta) return;
      const before = snapshot();
      setRailPosition(type, point.x + delta[0], point.y + delta[1]);
      recordChange(before);
      redraw();
      nodesLayer.querySelector(`.${inlet ? "cluster-rail-in" : "cluster-rail-out"} .cluster-rail-grip`)?.focus();
    });
    rail.append(grip);
    for (const node of nodes) {
      if (node.type !== type) continue;
      const row = element("div", `cluster-port port-row ${inlet ? "out" : "in"}`);
      row.dataset.id = node.id;
      row.classList.toggle("selected", selection.has(node.id));
      const name = clusterPortLabel(node);
      const label = button(name, () => select(node.id), "cluster-port-label");
      const pin = renderPin(node, inlet ? "out" : "value", name, inlet);
      row.append(pin, label);
      row.addEventListener("contextmenu", event => openClusterPortMenu(event, node, label), { capture: true });
      label.addEventListener("dblclick", event => {
        event.stopPropagation();
        renameClusterPort(node, label);
      });
      label.addEventListener("keydown", event => {
        if (event.key === "F2") renameClusterPort(node, label);
        if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) openClusterPortMenu(event, node, label);
      });
      rail.append(row);
    }
    const add = button("＋", () => addClusterPort(type), "cluster-port-add");
    add.dataset.clusterAdd = type;
    add.title = inlet ? "Add an input or drop a cable from an input" : "Add an output or drop a cable here";
    add.setAttribute("aria-label", inlet ? "Add cluster input" : "Add cluster output");
    rail.append(add);
    nodesLayer.append(rail);
  }
}

function setRailPosition(type, x, y) {
  activeTab.canvas.rails ??= {};
  activeTab.canvas.rails[type] = { x, y };
}

document.addEventListener("pointerdown", event => {
  if (clusterPortMenu && !clusterPortMenu.contains(event.target)) closeClusterPortMenu();
});
