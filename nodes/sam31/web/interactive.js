// Display prompts in image space. A resized editor or workflow keeps the same selection.
const sheet = document.createElement("link");
sheet.rel = "stylesheet";
sheet.href = new URL("./interactive.css", import.meta.url);
document.head.append(sheet);

const lastMasks = new Map();
const inside = n => Number.isFinite(n) && n >= 0 && n <= 1;
const unit = n => Math.round(Math.max(0, Math.min(1, n)) * 1e6) / 1e6;

function readSelection(value) {
  try {
    const { points = [], box, boxes = box == null ? [] : [box] } = JSON.parse(value || "{}");
    if (Array.isArray(points) && points.length <= 128 && points.every(p => Array.isArray(p) && p.length === 3 &&
        inside(p[0]) && inside(p[1]) && (p[2] === 0 || p[2] === 1)) &&
        Array.isArray(boxes) && boxes.length <= 128 && boxes.every(b => Array.isArray(b) &&
          b.length === 4 && b.every(inside) && b[2] > b[0] && b[3] > b[1])) {
      // Older editors could stack opposite labels. Keep the last visible point.
      const unique = points.filter(([x, y], i) => points.findLastIndex(([a, b]) => a === x && b === y) === i);
      return { points: unique, boxes };
    }
  } catch { /* Let the user replace a malformed selection in the editor. */ }
  return { points: [], boxes: [] };
}

// A point in nested rectangles belongs to the smallest one, newest first on ties.
function boxAt(boxes, [x, y]) {
  let best = -1, area = Infinity;
  boxes.forEach(([x0, y0, x1, y1], i) => {
    if (x < x0 || x > x1 || y < y0 || y > y1) return;
    const size = (x1 - x0) * (y1 - y0);
    if (size <= area) { best = i; area = size; }
  });
  return best;
}

function count({ points, boxes }) {
  const pos = points.filter(p => p[2]).length;
  const total = boxes.length + points.filter(p => p[2] && boxAt(boxes, p) < 0).length;
  return [pos + " included", points.length - pos + " excluded",
    boxes.length && (boxes.length === 1 ? "1 box" : boxes.length + " boxes"),
    total > 1 && total + " selections"].filter(Boolean).join(" · ");
}

function markers(ctx, { points, boxes }, { left, top, w, h }, r, hover = -1) {
  for (const [i, [x0, y0, x1, y1]] of boxes.entries()) {
    const rect = [left + x0 * w, top + y0 * h, (x1 - x0) * w, (y1 - y0) * h];
    ctx.strokeStyle = "#132232";
    ctx.lineWidth = 3;
    ctx.strokeRect(...rect);
    ctx.strokeStyle = i === hover ? "#ff847c" : "#ffca62";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(...rect);
  }
  for (const [px, py, positive] of points) {
    const x = left + px * w, y = top + py * h;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = positive ? "#44edb8" : "#ff847c";
    ctx.fill();
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = "#111926";
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x - r / 2, y);
    ctx.lineTo(x + r / 2, y);
    if (positive) { ctx.moveTo(x, y - r / 2); ctx.lineTo(x, y + r / 2); }
    ctx.stroke();
  }
}

async function load(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  return image;
}

async function maskOverlay(url, source) {
  const mask = await load(url);
  if (mask.width !== source.width || mask.height !== source.height) return null;
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 2048 / Math.max(mask.width, mask.height));
  const w = canvas.width = Math.max(1, Math.round(mask.width * scale));
  const h = canvas.height = Math.max(1, Math.round(mask.height * scale));
  const ctx = canvas.getContext("2d");
  ctx.drawImage(mask, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h);
  const data = rgba.data;
  for (let i = 0; i < data.length; i += 4) {
    data[i + 3] = data[i] * .46;
    data[i] = 37;
    data[i + 1] = 222;
    data[i + 2] = 197;
  }
  ctx.putImageData(rgba, 0, 0);
  return canvas;
}

async function resolve(api) {
  // SpaghUI replaces the editor state when resolving inputs. Keep just the
  // prior URL, and only offer its mask when the actual input pixels match.
  const key = api.cacheId + "/" + api.nodeId;
  const { images } = await api.getEditorState();
  if (images?.mask && images.input_image) {
    lastMasks.set(key, { revision: images.input_image.revision, url: images.mask.url });
    if (lastMasks.size > 64) lastMasks.delete(lastMasks.keys().next().value);
  }
  const state = await api.getEditorState({ resolveInputs: true });
  const url = state.inputs?.image?.url;
  if (!url) throw new Error("Run the upstream image node to refresh its input.");
  const source = await load(url);
  const record = lastMasks.get(key);
  const matching = record && !state.cachedInputs && record.revision === state.images?.input_image?.revision;
  const overlay = matching ? await maskOverlay(record.url, source).catch(() => null) : null;
  return { source, overlay, cached: state.cachedInputs };
}

function openEditor(api) {
  const raw = api.getParams().selection;
  const inputKey = () => {
    const src = api.getInputSource("image");
    return JSON.stringify([src?.id, src?.port, src?.params]);
  };
  const key = inputKey();
  const dialog = document.createElement("dialog");
  dialog.className = "sam31-editor";
  dialog.setAttribute("aria-label", "SAM 3.1 selection");
  dialog.innerHTML = `
    <header>
      <strong>SAM 3.1</strong>
      <button data-tool="include" aria-pressed="true">＋ Include</button>
      <button data-tool="exclude" aria-pressed="false">− Exclude</button>
      <button data-tool="remove" aria-pressed="false" title="Remove a single point without adding new ones">Remove point</button>
      <button data-tool="box" aria-pressed="false">Rectangle</button>
      <button data-tool="removeBox" aria-pressed="false" title="Click inside the rectangle to remove it">Remove box</button>
      <button data-tool="pan" aria-pressed="false">Pan</button>
      <button data-undo disabled>Undo</button>
      <button data-clear disabled>Clear</button>
      <label hidden><input type="checkbox" checked> Last mask</label>
      <span class="sam31-zoom"><button data-minus aria-label="Zoom out">−</button>
        <output></output><button data-plus aria-label="Zoom in">+</button><button data-fit>Fit</button></span>
    </header>
    <canvas aria-label="Select the object on the image"></canvas>
    <footer><span role="status">Loading image…</span>
      <button data-cancel>Cancel</button><button data-apply disabled>Apply</button>
      <button data-run disabled title="Apply the selection and run this workflow">Apply &amp; run</button>
    </footer>`;
  const find = selector => dialog.querySelector(selector);
  const status = find("[role=status]");
  const canvas = find("canvas"), ctx = canvas.getContext("2d");
  const undo = find("[data-undo]"), clear = find("[data-clear]");
  const apply = find("[data-apply]"), run = find("[data-run]");
  const showMask = find("input");
  let selection = readSelection(raw);
  const history = [];
  let source, overlay, cached, drag, view, tool = "include";
  let scale = 1, dx = 0, dy = 0, hover = -1;

  function draw() {
    if (!source) return;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const pixelRatio = Math.min(devicePixelRatio, 2);
    const cw = Math.round(width * pixelRatio), ch = Math.round(height * pixelRatio);
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const ratio = Math.min(width / source.width, height / source.height) * scale;
    const w = source.width * ratio, h = source.height * ratio;
    const limit = (shift, size, area) => Math.sign(shift) * Math.min(Math.abs(shift), Math.max(0, (size - area) / 2));
    dx = limit(dx, w, width);
    dy = limit(dy, h, height);
    const left = (width - w) / 2 + dx, top = (height - h) / 2 + dy;
    view = { left, top, w, h };
    ctx.drawImage(source, left, top, w, h);
    if (overlay && showMask.checked) ctx.drawImage(overlay, left, top, w, h);
    markers(ctx, drag?.preview ?? selection, view, 8, hover);
    find("output").value = Math.round(100 * ratio) + "%";
    canvas.style.cursor = drag?.index >= 0 || drag?.mode === "pan" ? "grabbing" :
      tool === "pan" ? "grab" : hover >= 0 ? "pointer" : "crosshair";
  }

  function update() {
    // Firefox drops focus to the page when Clear or Undo becomes disabled.
    // Keep graph shortcuts, in particular Undo, inside this modal.
    hover = -1;
    const empty = !selection.points.length && !selection.boxes.length;
    if ((!history.length && document.activeElement === undo) || (empty && document.activeElement === clear)) {
      find('[aria-pressed="true"]').focus();
    }
    undo.disabled = !history.length;
    clear.disabled = empty;
    const needsObject = !selection.boxes.length && !selection.points.some(p => p[2]);
    apply.disabled = !source || (!empty && needsObject);
    run.disabled = !source || needsObject;
    const help = tool === "removeBox" ? "Click inside the highlighted box to remove it. Points are kept." :
      tool === "remove" ? "Click to remove a point. Drag to move it. Undo restores it." :
      !empty && needsObject ? "Include a point or draw a rectangle." :
      tool === "pan" ? "Drag to pan when zoomed." : tool === "box" ?
      "Drag to add a rectangle. Points inside it refine that object." :
      "Each free + selects an object. Drag to move, click to remove. Right-click to exclude.";
    status.textContent = (cached ? "Cached input · " : "") + count(selection) + " · " + help;
    draw();
  }

  function change(next) {
    if (history.length >= 128) history.shift();
    history.push(selection);
    selection = next;
    update();
  }

  function zoom(factor, x = 0, y = 0) {
    if (drag) return;
    hover = -1;
    const next = Math.max(1, Math.min(32, scale * factor));
    dx = x - (x - dx) * (next / scale);
    dy = y - (y - dy) * (next / scale);
    scale = next;
    draw();
  }

  for (const button of dialog.querySelectorAll("[data-tool]")) {
    button.onclick = () => {
      if (!source || drag) return;
      find('[aria-pressed="true"]').setAttribute("aria-pressed", "false");
      tool = button.dataset.tool;
      button.setAttribute("aria-pressed", "true");
      update();
    };
  }
  undo.onclick = () => { if (!drag && history.length) { selection = history.pop(); update(); } };
  clear.onclick = () => { if (!drag) change({ points: [], boxes: [] }); };
  showMask.onchange = draw;
  find("[data-fit]").onclick = () => zoom(0);
  find("[data-minus]").onclick = () => zoom(1 / 1.3);
  find("[data-plus]").onclick = () => zoom(1.3);
  canvas.onwheel = e => {
    e.preventDefault();
    zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.offsetX - canvas.clientWidth / 2, e.offsetY - canvas.clientHeight / 2);
  };
  canvas.oncontextmenu = e => e.preventDefault();

  function point(e) {
    const rect = canvas.getBoundingClientRect();
    return [(e.clientX - rect.left - view.left) / view.w, (e.clientY - rect.top - view.top) / view.h];
  }
  // Hit-test in visible CSS pixels so zoom and device pixel ratio do not change the target.
  function markerAt([x, y], skip = -1) {
    let best = -1, distance = tool === "remove" && skip < 0 ? 12 : 8;
    selection.points.forEach(([px, py], i) => {
      if (i === skip) return;
      const d = Math.hypot((px - x) * view.w, (py - y) * view.h);
      if (d <= distance) { best = i; distance = d; }
    });
    return best;
  }
  canvas.onpointerdown = e => {
    if (!view || drag || e.button > 2 || (e.button === 2 && (tool === "remove" || tool === "removeBox"))) return;
    const mode = e.button === 1 ? "pan" : e.button === 2 ? "exclude" : tool;
    const start = point(e);
    hover = -1;
    if (mode === "removeBox") {
      e.preventDefault();
      const target = boxAt(selection.boxes, start);
      if (target >= 0) change({ ...selection, boxes: selection.boxes.filter((_, i) => i !== target) });
      return;
    }
    if (mode === "box" && selection.boxes.length >= 128) {
      status.textContent = "Up to 128 rectangles. Remove a box to make room.";
      return;
    }
    const index = mode !== "pan" && mode !== "box" ? markerAt(start) : -1;
    if (index < 0 && mode !== "pan" && (mode === "remove" || !start.every(inside))) return;
    e.preventDefault();
    if (e.button === 2 && index >= 0) {
      const [x, y, positive] = selection.points[index];
      if (!positive) return;
      const points = selection.points.slice();
      points[index] = [x, y, 0];
      return change({ ...selection, points });
    }
    canvas.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, mode, index, start: start.map(unit), x: e.clientX, y: e.clientY, dx, dy };
    if (index >= 0) canvas.style.cursor = "grabbing";
  };
  canvas.onpointerleave = () => {
    if (hover >= 0) { hover = -1; draw(); }
  };
  canvas.onpointermove = e => {
    if (view && !drag && tool === "removeBox") {
      const target = boxAt(selection.boxes, point(e));
      if (target !== hover) { hover = target; draw(); }
      return;
    }
    if (view && !drag && tool !== "pan" && tool !== "box") {
      canvas.style.cursor = markerAt(point(e)) >= 0 ? "grab" : "crosshair";
      return;
    }
    if (drag?.id !== e.pointerId) return;
    const mx = e.clientX - drag.x, my = e.clientY - drag.y;
    if (drag.index >= 0) {
      // Keep the grab offset and point label. Commit the entire move as one undo step.
      if (!drag.preview && Math.hypot(mx, my) < 2) return;
      const points = selection.points.slice();
      const [x, y, label] = points[drag.index];
      points[drag.index] = [unit(x + mx / view.w), unit(y + my / view.h), label];
      drag.preview = { ...selection, points };
    } else if (drag.mode === "pan") {
      dx = drag.dx + mx;
      dy = drag.dy + my;
    } else if (drag.mode === "box") {
      const [x, y] = drag.start, [a, b] = point(e).map(unit);
      const box = [Math.min(x, a), Math.min(y, b), Math.max(x, a), Math.max(y, b)];
      drag.preview = { ...selection, boxes: [...selection.boxes, box] };
    }
    draw();
  };
  canvas.onpointerup = e => {
    if (drag?.id !== e.pointerId) return;
    canvas.onpointermove(e);
    const { mode, start, index, preview } = drag;
    drag = null;
    if (index >= 0) {
      if (!preview) return change({ ...selection, points: selection.points.filter((_, i) => i !== index) });
      const [x, y] = preview.points[index];
      if (x === selection.points[index][0] && y === selection.points[index][1]) return draw();
      // Dropping on another marker replaces it. Undo restores both points.
      const target = markerAt([x, y], index);
      if (target >= 0) preview.points.splice(target, 1);
      return change(preview);
    }
    if (mode === "pan") return draw();
    if (mode === "box") {
      const box = preview.boxes.at(-1);
      if (box[2] <= box[0] || box[3] <= box[1]) return draw();
      return change(preview);
    }
    if (selection.points.length >= 128) {
      status.textContent = "Up to 128 points. Undo or clear to make room.";
      return;
    }
    change({ ...selection, points: [...selection.points, [...start, mode === "include" ? 1 : 0]] });
  };
  canvas.onpointercancel = canvas.onlostpointercapture = e => {
    if (drag?.id === e.pointerId) { drag = null; draw(); }
  };
  dialog.onkeydown = e => {
    e.stopPropagation();
    if (drag && e.key === "Escape") {
      e.preventDefault();
      if (canvas.hasPointerCapture(drag.id)) canvas.releasePointerCapture(drag.id);
      drag = null;
      return draw();
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      undo.click();
    }
  };

  function commit(execute) {
    if (drag || !source) return;
    const encoded = selection.points.length || selection.boxes.length ? JSON.stringify(selection) : "";
    if (inputKey() !== key || api.getParams().selection !== raw || !api.setParam("selection", encoded)) {
      status.textContent = "The original node or input changed. Reopen the editor.";
      return;
    }
    dialog.close();
    if (execute) api.runWorkflow();
  }
  find("[data-cancel]").onclick = () => dialog.close();
  apply.onclick = () => commit(false);
  run.onclick = () => commit(true);
  const observer = new ResizeObserver(draw);
  dialog.onclose = () => { observer.disconnect(); dialog.remove(); };
  document.body.append(dialog);
  dialog.showModal();
  observer.observe(canvas);
  resolve(api).then(result => {
    if (!dialog.open) return;
    ({ source, overlay, cached } = result);
    find("label").hidden = !overlay;
    update();
  }).catch(error => { status.textContent = error.message; });
}

export function render(panel, api) {
  const selection = readSelection(api.params.selection);
  const canvas = document.createElement("canvas");
  const status = document.createElement("small");
  const button = document.createElement("button");
  panel.classList.add("sam31-panel");
  button.type = "button";
  button.textContent = "Edit selection";
  button.disabled = !api.isConnected("image");
  status.textContent = button.disabled ? "Connect an image to select an object." : count(selection);
  panel.append(canvas, status, button);
  if (button.disabled) return;
  button.onclick = canvas.ondblclick = () => openEditor(api);
  let disposed = false;
  let observer;
  api.onDispose(() => { disposed = true; observer?.disconnect(); });
  api.getEditorState().then(async state => {
    const url = state.inputs?.image?.url;
    if (!url || disposed) return;
    const image = await load(url);
    if (disposed) return;
    observer = new ResizeObserver(() => {
      const scale = Math.min(canvas.clientWidth / image.width, canvas.clientHeight / image.height);
      if (!scale || disposed) return;
      const w = image.width * scale, h = image.height * scale;
      const ratio = Math.min(devicePixelRatio, 2, 2560 / Math.max(w, h));
      canvas.width = Math.max(1, Math.round(w * ratio));
      canvas.height = Math.max(1, Math.round(h * ratio));
      const ctx = canvas.getContext("2d");
      ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
      ctx.drawImage(image, 0, 0, w, h);
      markers(ctx, selection, { left: 0, top: 0, w, h }, 7);
    });
    observer.observe(canvas);
  }).catch(() => { status.textContent = "Open the editor to refresh the image."; });
}
