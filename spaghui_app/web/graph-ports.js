"use strict";

const outputPorts = def => def.outputs ?? (def.terminal ? [] : [["out", "Image"]]);
const connection = value => typeof value === "string" ? { node: value, port: "out" } : value;
const samePort = (first, second) => first?.node === second?.node && first?.port === second?.port;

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

function renderPort(node, key, name, out = false) {
  const row = element("div", `port-row ${out ? "out" : "in"}`);
  row.append(renderPin(node, key, name, out), element("span", "", name));
  if (out) row.append(previewButton(node, key, name));
  return row;
}
