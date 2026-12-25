"use strict";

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
