"use strict";

let groupBoundaries = new Map();
let groupWireRoutes = new Map();

const groupPortKey = (direction, node, port) => JSON.stringify([direction, node, port]);

function isGroupMember(group, node) {
  return node && !clusterPorts.has(node.type) && groupContainsAnchor(group, node);
}

function groupPortTitle(node, direction, port) {
  const definition = nodeDefinition(node);
  return (direction === "in" ? definition.ports : outputPorts(definition)).find(([key]) => key === port)?.[1];
}

function restoreGroupPorts(ports, restoredNodes) {
  if (!Array.isArray(ports)) return [];
  const ids = new Map(restoredNodes.map(node => [node.id, node]));
  const unique = new Map();
  for (const binding of ports) {
    if (!binding || !["in", "out"].includes(binding.direction) || typeof binding.port !== "string") continue;
    const node = ids.get(binding.node);
    if (!node || clusterPorts.has(node.type)) continue;
    const { direction, port } = binding;
    const entry = { direction, node: node.id, port };
    if (typeof binding.name === "string" && binding.name.trim()) entry.name = binding.name.trim().slice(0, 80);
    unique.set(groupPortKey(direction, node.id, port), entry);
  }
  return [...unique.values()];
}

function prepareGroupBoundaries() {
  groupBoundaries = new Map(groups.map(group => [group.id, new Map()]));
  groupWireRoutes = new Map();
  if (!groups.length) return;
  const ordered = [...groups].sort((left, right) => left.width * left.height - right.width * right.height);
  const memberships = new Map(nodes.map(node => [node.id,
    new Set(ordered.filter(group => isGroupMember(group, node)))]));
  const byId = new Map(nodes.map(node => [node.id, node]));
  const add = (group, direction, node, port) => {
    const slots = groupBoundaries.get(group.id);
    const key = groupPortKey(direction, node.id, port);
    if (!slots.has(key)) {
      slots.set(key, { group, direction, node, port, name: groupPortTitle(node, direction, port), wires: [] });
    }
    return slots.get(key);
  };
  for (const group of groups) {
    for (const binding of group.ports ?? []) {
      const owner = byId.get(binding.node);
      if (!isGroupMember(group, owner) || !groupPortTitle(owner, binding.direction, binding.port)) continue;
      const slot = add(group, binding.direction, owner, binding.port);
      if (binding.name) slot.name = binding.name;
    }
  }
  for (const destination of nodes) {
    for (const [port, ref] of Object.entries(destination.inputs)) {
      const source = connection(ref);
      if (!source || !byId.has(source.node)) continue;
      const origin = byId.get(source.node);
      if (!groupPortTitle(origin, "out", source.port) || !groupPortTitle(destination, "in", port)) continue;
      const from = memberships.get(origin.id);
      const to = memberships.get(destination.id);
      const exits = [...from].filter(group => !to.has(group)).map(group => add(group, "out", origin, source.port));
      const entries = [...to].reverse().filter(group => !from.has(group)).map(group => add(group, "in", destination, port));
      const route = [...exits, ...entries];
      if (!route.length) continue;
      for (const slot of route) slot.wires.push([destination, port]);
      groupWireRoutes.set(groupPortKey("in", destination.id, port), route);
    }
  }
}

function getGroupBoundary(group, direction, node, port) {
  return groupBoundaries.get(group)?.get(groupPortKey(direction, node, port));
}

function exposeGroupPort(group, direction, endpoint, name) {
  const node = endpoint && nodeById(endpoint.node);
  if (!isGroupMember(group, node) || !groupPortTitle(node, direction, endpoint.port)) {
    notice(direction === "in" ? "Choose an input on a node inside this group."
      : "Choose an output on a node inside this group.", true);
    return;
  }
  const before = snapshot();
  const key = groupPortKey(direction, node.id, endpoint.port);
  group.ports ??= [];
  let binding = group.ports.find(item => groupPortKey(item.direction, item.node, item.port) === key);
  if (!binding) {
    binding = { direction, node: node.id, port: endpoint.port };
    group.ports.push(binding);
  }
  if (name) binding.name = name;
  recordChange(before);
  redraw();
}

function removeGroupPort(slot) {
  const { group, direction, node, port, wires } = slot;
  const before = snapshot();
  if (group.ports) {
    group.ports = group.ports.filter(item => !(item.direction === direction && item.node === node.id && item.port === port));
    if (!group.ports.length) delete group.ports;
  }
  for (const [target, key] of wires) delete target.inputs[key];
  recordChange(before);
  redraw();
}

function pickGroupPort(event, group, direction) {
  const menu = element("div", "cluster-port-menu group-port-menu");
  menu.setAttribute("role", "group");
  menu.setAttribute("aria-label", direction === "in" ? "Choose a group input" : "Choose a group output");
  const list = element("div", "group-port-options");
  for (const node of nodes) {
    if (!isGroupMember(group, node)) continue;
    const def = nodeDefinition(node);
    for (const [port, name] of direction === "in" ? def.ports : outputPorts(def)) {
      if (getGroupBoundary(group.id, direction, node.id, port)) continue;
      list.append(button(def.name + " · " + name, () => {
        closeClusterPortMenu();
        exposeGroupPort(group, direction, { node: node.id, port });
      }));
    }
  }
  if (!list.children.length) list.append(element("span", "hint", "No additional ports available."));
  menu.append(list);
  showClusterMenu(event, menu);
}

function renderGroupBoundaries(group, frame) {
  const slots = groupBoundaries.get(group.id);
  for (const direction of ["in", "out"]) {
    const inlet = direction === "in";
    const rail = element("div", `group-boundary ${direction}`);
    rail.setAttribute("aria-label", inlet ? "Group inputs" : "Group outputs");
    for (const slot of slots.values()) {
      if (slot.direction !== direction) continue;
      const { node, name, port } = slot;
      const row = element("div", "group-port");
      const caption = button(name, () => selectNodes([], null, group.id), "group-port-caption");
      caption.title = nodeDefinition(node).name + " · " + name;
      const rename = () => editGraphLabel(caption, name, 80,
        value => exposeGroupPort(group, direction, { node: node.id, port }, value));
      const menuForSlot = event => {
        const menu = element("div", "cluster-port-menu");
        menu.setAttribute("role", "group");
        menu.setAttribute("aria-label", `Group port ${name}`);
        const removeLabel = slot.wires.length ? "Remove port and disconnect external links" : "Remove port";
        menu.append(button("Rename port", () => { closeClusterPortMenu(); rename(); }),
          button(removeLabel, () => { closeClusterPortMenu(); removeGroupPort(slot); }));
        showClusterMenu(event, menu);
      };
      caption.addEventListener("dblclick", event => {
        event.stopPropagation();
        rename();
      });
      caption.addEventListener("contextmenu", menuForSlot);
      caption.addEventListener("keydown", event => {
        if (event.key === "F2") rename();
        if (event.key === "ContextMenu" || event.shiftKey && event.key === "F10") menuForSlot(event);
      });
      const pin = renderPin(node, port, name, !inlet, slot);
      slot.pin = pin;
      row.append(...(inlet ? [caption, pin] : [pin, caption]));
      rail.append(row);
    }
    const add = button("＋", event => pickGroupPort(event, group, direction), "group-port-add");
    add.dataset.groupAdd = direction;
    add.setAttribute("aria-label", inlet ? "Add group input" : "Add group output");
    add.title = inlet ? "Add an input or drop an internal input cable here" : "Add an output or drop an internal output cable here";
    rail.append(add);
    frame.append(rail);
  }
}
