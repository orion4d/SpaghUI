"use strict";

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

function initializeAlignment() {
  for (const [label, icon, axis, position] of alignmentOptions) {
    byId("alignment").append(iconButton(label, icon, () => alignNodes(axis, position), "alignment-button"));
  }
}
