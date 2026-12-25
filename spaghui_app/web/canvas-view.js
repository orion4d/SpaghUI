"use strict";

let zoomEdited = false;

const GRID_SIZE = 18;
function snapCoordinate(value) {
  return byId("setting-snap-grid")?.checked ? Math.round(value / GRID_SIZE) * GRID_SIZE : Math.round(value);
}

function setTransform() {
  const spacing = GRID_SIZE * view.scale;
  board.style.backgroundSize = `${spacing}px ${spacing}px`;
  board.style.backgroundPosition = `${view.x - spacing / 2}px ${view.y - spacing / 2}px`;
  world.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.scale})`;
  if (!zoomEdited) zoomField.value = `${Number((view.scale * 100).toFixed(1))}%`;
}

function fit() {
  const rails = [...nodesLayer.querySelectorAll(".cluster-rail")].map(rail => ({
    x: rail.offsetLeft, y: rail.offsetTop, width: rail.offsetWidth, height: rail.offsetHeight,
  }));
  for (const rail of groupsLayer.querySelectorAll(".group-boundary")) {
    const rect = rail.getBoundingClientRect();
    rails.push({ ...position(rect.left, rect.top), width: rect.width / view.scale, height: rect.height / view.scale });
  }
  const boxes = [...nodes.filter(node => !clusterPorts.has(node.type)).map(nodeBounds), ...groups, ...rails];
  if (!boxes.length) {
    view = { x: 0, y: 0, scale: 1 };
  } else {
    const left = Math.min(...boxes.map(rect => rect.x));
    const top = Math.min(...boxes.map(rect => rect.y));
    const width = Math.max(...boxes.map(rect => rect.x + rect.width)) - left;
    const height = Math.max(...boxes.map(rect => rect.y + rect.height)) - top;
    const scale = Math.max(.2, Math.min(1, (board.clientWidth - 40) / width, (board.clientHeight - 40) / height));
    view = { x: (board.clientWidth - width * scale) / 2 - left * scale,
      y: (board.clientHeight - height * scale) * .36 - top * scale, scale };
  }
  setTransform();
}

function position(clientX, clientY) {
  const rect = board.getBoundingClientRect();
  return { x: (clientX - rect.left - view.x) / view.scale, y: (clientY - rect.top - view.y) / view.scale };
}

function zoomBy(factor, x, y) {
  const anchor = position(x, y);
  const rect = board.getBoundingClientRect();
  view.scale = Math.min(2.25, Math.max(.2, view.scale * factor));
  view.x = x - rect.left - anchor.x * view.scale;
  view.y = y - rect.top - anchor.y * view.scale;
  setTransform();
  drawWires();
}

function commitZoom() {
  if (!zoomEdited) return;
  zoomEdited = false;
  const text = zoomField.value.trim();
  const percent = /^\d+(?:[.,]\d+)?\s*%?$/.test(text) ? Number(text.replace(",", ".").replace("%", "")) : NaN;
  if (!Number.isFinite(percent)) { setTransform(); return; }
  const rect = board.getBoundingClientRect();
  zoomBy(percent / (100 * view.scale), rect.left + rect.width / 2, rect.top + rect.height / 2);
}

function initializeCanvasZoom() {
  zoomField.addEventListener("focus", () => zoomField.select());
  zoomField.addEventListener("input", () => { zoomEdited = true; });
  zoomField.addEventListener("blur", commitZoom);
  zoomField.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      commitZoom();
      zoomField.blur();
    } else if (event.key === "Escape") {
      zoomEdited = false;
      setTransform();
      zoomField.blur();
    }
  });

  board.addEventListener("wheel", event => {
    if (event.target.closest("textarea, select")) return;
    event.preventDefault();
    if (event.target.closest("input") || drag) return;
    zoomBy(wheelZoomFactor(event, board.clientHeight), event.clientX, event.clientY);
  }, { passive: false });
}
