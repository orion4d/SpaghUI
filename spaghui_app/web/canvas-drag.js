"use strict";

// Bounds of a node resized by hand. Large previews and custom editors (video players,
// timelines) need far more than a typical node, so the maxima leave room for them.
const NODE_LIMITS = { minWidth: 240, maxWidth: 4000, minHeight: 64, maxHeight: 4000,
  minPreviewHeight: 100, maxPreviewHeight: 3000 };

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

function initializeCanvasDrag() {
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
    moveWireDrag(event);
  });

  document.addEventListener("pointerup", event => {
    if (drag?.id === event.pointerId) finishDrag(event);
    finishWireDrag(event);
  });

  document.addEventListener("pointercancel", cancelPointer);
  board.addEventListener("lostpointercapture", cancelPointer);
}
