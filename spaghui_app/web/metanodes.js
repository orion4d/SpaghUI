"use strict";

function splitterConfig(node) {
  try {
    const config = JSON.parse(node.params.config_json);
    return Array.isArray(config) ? config.slice(0, 32).map(slot =>
      slot && typeof slot === "object" && !Array.isArray(slot) ? slot : { removed: true }) : [];
  } catch {
    return [];
  }
}

function renderSplitterControls(node) {
  const panel = element("div", "splitter-controls");
  const config = splitterConfig(node);
  function update(removedPort) {
    const before = snapshot();
    node.params.config_json = JSON.stringify(config);
    if (removedPort) {
      const removed = { node: node.id, port: removedPort };
      if (samePort(pending, removed)) pending = null;
      for (const downstream of nodes) {
        for (const [key, source] of Object.entries(downstream.inputs)) {
          if (!samePort(connection(source), removed)) continue;
          delete downstream.inputs[key];
          invalidateDownstream([downstream.id]);
        }
      }
    }
    invalidateDownstream([node.id]);
    recordChange(before);
    redraw();
  }
  config.forEach((slot, index) => {
    if (!slot || slot.removed) return;
    const row = element("div", "splitter-row");
    const active = element("input");
    active.type = "checkbox";
    active.checked = slot.enabled !== false;
    active.setAttribute("aria-label", `Enable output ${index + 1}`);
    const label = element("input");
    label.value = slot.label ?? "";
    label.maxLength = 80;
    label.placeholder = `Output ${index + 1}`;
    label.setAttribute("aria-label", `Rename output ${index + 1}`);
    active.addEventListener("change", () => {
      slot.enabled = active.checked;
      update();
    });
    label.addEventListener("change", () => {
      slot.label = label.value.trim();
      update();
    });
    const remove = button("×", () => {
      config[index] = { removed: true };
      update(`out_${index + 1}`);
    });
    remove.setAttribute("aria-label", `Remove output ${index + 1}`);
    row.append(active, label, remove);
    panel.append(row);
  });
  const add = button("+ Add output", () => {
    const hole = config.findIndex(slot => !slot || slot.removed);
    const index = hole === -1 ? config.length : hole;
    config[index] = { label: `Output ${index + 1}`, enabled: true };
    update();
  });
  add.disabled = config.length >= 32 && config.every(slot => slot && !slot.removed);
  panel.append(add);
  return panel;
}

function colorPresetPanel(node) {
  const panel = element("div", "prop-actions");
  const tab = activeTab;
  const fields = Object.entries(nodeDefinition(node).fields).filter(([key]) => !["enabled", "label"].includes(key));
  const picker = element("input");
  picker.type = "file";
  picker.accept = "application/json,.json";
  picker.hidden = true;
  picker.addEventListener("change", async () => {
    const file = picker.files[0];
    if (!file) return;
    try {
      if (file.size > 256 * 1024) throw new Error("Preset file size is limited to 256 KB.");
      let preset = JSON.parse(await file.text());
      if (!preset || typeof preset !== "object" || Array.isArray(preset)) throw new Error("Invalid JSON preset.");
      if (node.type === "curves_pro" && curveChannels.some(([key]) => Array.isArray(preset[key]))) {
        preset = { all_curves_json: JSON.stringify(preset) };
      }
      const values = {};
      for (const [key, field] of fields) {
        if (!Object.hasOwn(preset, key)) continue;
        const value = preset[key];
        const valid = field.kind === "select" ? field.options.some(([option]) => option === value)
          : field.kind === "boolean" ? typeof value === "boolean"
          : field.kind === "number" ? typeof value === "number" && Number.isFinite(value)
            && value >= field.minimum && value <= field.maximum
          : typeof value === "string" && value.length <= (field.maximumLength ?? Infinity);
        if (!valid) throw new Error(`Invalid value · ${field.label}`);
        values[key] = value;
      }
      if (!Object.keys(values).length) throw new Error("This preset contains no compatible settings.");
      if (!tabHasNode(tab, node)) return;
      const before = snapshot(tab);
      Object.assign(node.params, values);
      recordChange(before, tab);
      if (tab === activeTab) {
        invalidateDownstream([node.id]);
        redraw();
      }
    } catch (error) {
      notice(error.message, true);
    } finally {
      picker.value = "";
    }
  });
  panel.append(button("Import JSON Preset", () => picker.click()),
    button("Export Preset", () => {
      const preset = Object.fromEntries(fields.map(([key, field]) => [key, node.params[key] ?? field.default]));
      download(new Blob([JSON.stringify(preset, null, 2)], { type: "application/json" }), `${node.type}.json`);
    }), picker);
  return panel;
}

const curveChannels = [["rgb", "RGB", "#edf2fa"], ["r", "Red", "#f18e95"],
  ["g", "Green", "#8bd5a7"], ["b", "Blue", "#91b8f4"]];
const curveChannel = new WeakMap();
const curveHistograms = new WeakMap();
const curveStraight = () => [[0, 0], [1, 1]];

function renderCurvesEditor(node) {
  const panel = element("div", "curves-editor");
  const options = element("div", "curve-options");
  const select = element("select");
  select.setAttribute("aria-label", "Curve channel");
  for (const [key, label] of curveChannels) {
    const option = element("option", "", label);
    option.value = key;
    select.append(option);
  }
  select.value = curveChannel.get(node) ?? "rgb";
  const canvas = element("canvas");
  canvas.width = 400;
  canvas.height = 240;
  canvas.setAttribute("aria-label", "Curve. Click to add a point or right-click to remove it.");
  const context = canvas.getContext("2d");
  const pad = 12;
  const spanX = canvas.width - 2 * pad;
  const spanY = canvas.height - 2 * pad;
  let curves;
  try {
    const decoded = JSON.parse(node.params.all_curves_json);
    curves = Object.fromEntries(curveChannels.map(([key]) => {
      const points = (decoded[key] ?? curveStraight()).map(point => Array.isArray(point) ? point : [point.x, point.y]);
      if (points.length < 2 || points.some(point => point.length !== 2 ||
          point.some(value => !Number.isFinite(value) || value < 0 || value > 1))) throw new Error();
      return [key, points.sort((a, b) => a[0] - b[0])];
    }));
  } catch {
    curves = Object.fromEntries(curveChannels.map(([key]) => [key, curveStraight()]));
  }
  const pixels = ([x, y]) => [pad + x * spanX, pad + (1 - y) * spanY];
  const points = () => curves[select.value];
  function draw() {
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.strokeStyle = "#45546a";
    context.lineWidth = 1;
    context.beginPath();
    for (let index = 0; index <= 4; index++) {
      const step = index / 4;
      context.moveTo(...pixels([step, 0]));
      context.lineTo(...pixels([step, 1]));
      context.moveTo(...pixels([0, step]));
      context.lineTo(...pixels([1, step]));
    }
    context.stroke();
    context.strokeStyle = context.fillStyle = curveChannels.find(([key]) => key === select.value)[2];
    context.lineWidth = 2;
    const curve = points();
    const histogram = node.inputs.image && curveHistograms.get(node)?.[select.value];
    if (histogram?.length) {
      context.save();
      context.globalAlpha = .24;
      context.beginPath();
      context.moveTo(...pixels([0, 0]));
      histogram.forEach((count, index) => context.lineTo(...pixels([index / (histogram.length - 1), count])));
      context.lineTo(...pixels([1, 0]));
      context.fill();
      context.restore();
    }
    context.beginPath();
    context.moveTo(...pixels([0, curve[0][1]]));
    context.lineTo(...pixels(curve[0]));
    for (let index = 0; index < curve.length - 1; index++) {
      const [p0, a, b, p3] = [curve[Math.max(index - 1, 0)], curve[index], curve[index + 1],
        curve[Math.min(index + 2, curve.length - 1)]];
      const delta = (b[0] - a[0]) / 3;
      if (curve.length === 2) context.lineTo(...pixels(b));
      else context.bezierCurveTo(...pixels([a[0] + delta, a[1] + (b[1] - p0[1]) / 6]),
        ...pixels([b[0] - delta, b[1] - (p3[1] - a[1]) / 6]), ...pixels(b));
    }
    context.lineTo(...pixels([1, curve.at(-1)[1]]));
    context.stroke();
    for (const point of curve) {
      context.beginPath();
      context.arc(...pixels(point), 5, 0, 2 * Math.PI);
      context.fill();
    }
  }
  function positionOnCurve(event) {
    const bounds = canvas.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width * canvas.width;
    const y = (event.clientY - bounds.top) / bounds.height * canvas.height;
    const clamp = n => Math.max(0, Math.min(1, n));
    return [clamp((x - pad) / spanX), clamp(1 - (y - pad) / spanY)];
  }
  const near = ([x, y]) => points().findIndex(([px, py]) => Math.hypot((x - px) * spanX, (y - py) * spanY) <= 14);
  function previewCurves(value = JSON.stringify(curves)) {
    window.dispatchEvent(new CustomEvent("spaghui:node-parameter-preview", {
      detail: { cacheId: activeTab.root.cacheId, nodeId: qualifyNode(node.id),
        values: { all_curves_json: value } },
    }));
  }
  function commit() {
    const before = snapshot();
    node.params.all_curves_json = JSON.stringify(curves);
    invalidateDownstream([node.id]);
    recordChange(before);
    redraw();
  }
  select.addEventListener("change", () => {
    curveChannel.set(node, select.value);
    draw();
  });
  let moving;
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0 || node.inputs.all_curves_json) return;
    const point = positionOnCurve(event);
    let index = near(point);
    if (index < 0 && points().length < 256) {
      points().push(point);
      points().sort((a, b) => a[0] - b[0]);
      index = points().indexOf(point);
    }
    if (index < 0) return;
    moving = index;
    canvas.setPointerCapture(event.pointerId);
    draw();
    previewCurves();
  });
  canvas.addEventListener("pointermove", event => {
    if (moving === undefined) return;
    const [x, y] = positionOnCurve(event);
    const min = points()[moving - 1]?.[0] ?? 0;
    const max = points()[moving + 1]?.[0] ?? 1;
    points()[moving] = [Math.min(max, Math.max(min, x)), y];
    draw();
    previewCurves();
  });
  canvas.addEventListener("pointerup", () => {
    if (moving === undefined) return;
    moving = undefined;
    commit();
  });
  canvas.addEventListener("pointercancel", () => {
    moving = undefined;
    previewCurves(node.params.all_curves_json);
    redraw();
  });
  canvas.addEventListener("contextmenu", event => {
    event.preventDefault();
    if (node.inputs.all_curves_json || points().length <= 2) return;
    const index = near(positionOnCurve(event));
    if (index < 0) return;
    points().splice(index, 1);
    commit();
  });
  const reset = button("Reset Channel", () => {
    curves[select.value] = curveStraight();
    commit();
  });
  reset.disabled = Boolean(node.inputs.all_curves_json);
  options.append(select, reset);
  panel.append(options, canvas);
  const histogram = button("Calculate Histogram", () => render(node.id, false, "out_histogram"));
  histogram.disabled = !node.inputs.image;
  panel.append(histogram);
  draw();
  return panel;
}
