"use strict";

let wireDrag = null;
let pending = null;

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

function moveWireDrag(event) {
  if (wireDrag?.pointerId !== event.pointerId) return;
  wireDrag.moved ||= Math.hypot(event.clientX - wireDrag.x, event.clientY - wireDrag.y) >= 4;
  if (wireDrag.moved) {
    cursor = position(event.clientX, event.clientY);
    drawWires();
  }
}

function finishWireDrag(event) {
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
}
