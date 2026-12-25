"use strict";

let eyedropper = null;

function colorHex(value) {
  if (typeof value === "string") return value;
  if (!Array.isArray(value?.values)) return "";
  const channels = value.kind === "grayscale" ? Array(3).fill(value.values[0]) : value.values;
  return "#" + channels.map(channel => Math.round(Math.min(1, Math.max(0, channel)) * 255)
    .toString(16).padStart(2, "0")).join("");
}

function hexFromRgb(channels) {
  return "#" + channels.map(value => value.toString(16).padStart(2, "0")).join("").toUpperCase();
}

function rgbFromHex(value) {
  return [1, 3, 5].map(index => parseInt(value.slice(index, index + 2), 16));
}

function hsvFromHex(value) {
  const [red, green, blue] = rgbFromHex(value).map(channel => channel / 255);
  const v = Math.max(red, green, blue);
  const chroma = v - Math.min(red, green, blue);
  if (chroma === 0) return { h: 0, s: 0, v };
  let sector = (green - blue) / chroma;
  if (v === green) sector = 2 + (blue - red) / chroma;
  else if (v === blue) sector = 4 + (red - green) / chroma;
  return { h: (sector * 60 + 360) % 360, s: chroma / v, v };
}

function hexFromHsv({ h, s, v }) {
  const sector = h / 60;
  const low = v * (1 - s);
  const middle = v * (1 - s * Math.abs(sector % 2 - 1));
  const rgb = [[v, middle, low], [middle, v, low], [low, v, middle],
    [low, middle, v], [middle, low, v], [v, low, middle]][Math.floor(sector)];
  return hexFromRgb(rgb.map(channel => Math.round(channel * 255)));
}

function updateColor(node, hex) {
  if (node.params.hex === hex) return;
  const before = snapshot();
  node.params.hex = hex;
  recordChange(before);
}

function setEyedropper(node) {
  eyedropper = node ? { node, tab: activeTab, busy: false } : null;
  document.body.classList.toggle("picking-color", Boolean(node));
  for (const control of nodesLayer.querySelectorAll(".color-eyedropper")) {
    control.setAttribute("aria-pressed", String(control.closest(".node").dataset.id === node?.id));
  }
}

function imagePoint(image, clientX, clientY) {
  if (!image || image.hidden || !image.naturalWidth) return null;
  const rect = image.getBoundingClientRect();
  const scale = Math.min(rect.width / image.naturalWidth, rect.height / image.naturalHeight);
  const width = image.naturalWidth * scale;
  const height = image.naturalHeight * scale;
  const x = (clientX - rect.left - (rect.width - width) / 2) / width;
  const y = (clientY - rect.top - (rect.height - height) / 2) / height;
  return x >= 0 && x < 1 && y >= 0 && y < 1 ? { x, y } : null;
}

async function pickDisplayedColor(event) {
  const pick = eyedropper;
  if (!pick || event.button !== 0) return;
  const frame = event.target.closest(".asset-preview, .preview-frame");
  if (!frame) return;
  event.preventDefault();
  event.stopPropagation();
  if (pick.busy) return;
  const image = frame.querySelector("img");
  const point = imagePoint(image, event.clientX, event.clientY);
  if (!point) {
    notice("Click a pixel in the displayed image.", true);
    return;
  }

  pick.busy = true;
  try {
    const card = frame.closest('.node[data-editor="asset"]');
    const asset = card && nodeById(card.dataset.id)?.params.asset;
    let rgb;
    if (asset && asset !== "demo") {
      const query = new URLSearchParams(point);
      const response = await request(`/api/assets/${encodeURIComponent(asset)}/sample?${query}`);
      ({ rgb } = await response.json());
    } else {
      const canvas = element("canvas");
      canvas.width = canvas.height = 1;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      const x = Math.floor(point.x * image.naturalWidth);
      const y = Math.floor(point.y * image.naturalHeight);
      context.drawImage(image, x, y, 1, 1, 0, 0, 1, 1);
      rgb = Array.from(context.getImageData(0, 0, 1, 1).data.slice(0, 3));
    }
    if (eyedropper !== pick || activeTab !== pick.tab || nodeById(pick.node.id) !== pick.node) return;
    const hex = hexFromRgb(rgb);
    setEyedropper(null);
    updateColor(pick.node, hex);
    renderGraph();
    nodeCard(pick.node.id)?.querySelector(".color-eyedropper")?.focus({ preventScroll: true });
    notice(`Sampled color ${hex}.`);
  } catch (error) {
    if (eyedropper === pick) notice(error.message, true);
  } finally {
    pick.busy = false;
  }
}

document.addEventListener("click", pickDisplayedColor, { capture: true });

function renderColorPicker(node) {
  const storedHex = () => /^#[\da-f]{6}$/i.test(node.params.hex) ? node.params.hex.toUpperCase()
    : definitions[node.type].fields.hex.default;
  const panel = element("div", "color-picker");
  const wheel = element("button", "color-wheel");
  wheel.type = "button";
  wheel.setAttribute("aria-label", "Color wheel. Use left and right for hue, and up and down for saturation.");
  const marker = element("span", "color-marker");
  wheel.append(marker);

  const light = element("label", "color-brightness", "Brightness");
  const range = element("input");
  Object.assign(range, { type: "range", min: "0", max: "100", step: "0.1" });
  light.append(range);

  const line = element("label", "color-hex");
  const swatch = element("span", "color-swatch");
  swatch.setAttribute("aria-hidden", "true");
  const field = element("input");
  Object.assign(field, { type: "text", maxLength: 7, spellcheck: false, autocomplete: "off" });
  field.setAttribute("aria-label", "Hex color");
  line.append(swatch, field);
  const eyedropperButton = iconButton("Sample a color from an image",
    "m16 3 5 5-5 5-2-2-7 7-4 1 1-4 7-7-2-2 2-2m3 7 2 2",
    () => {
      const cancel = eyedropper?.node === node;
      select(node.id);
      setEyedropper(cancel ? null : node);
      notice(cancel ? "Eyedropper turned off." : "Click in a displayed image. Press Escape to cancel.");
    }, "color-eyedropper");
  eyedropperButton.setAttribute("aria-pressed", String(eyedropper?.node === node));
  const controls = element("div", "color-picker-controls");
  controls.append(line, eyedropperButton);
  const values = element("output", "color-rgb");
  panel.append(wheel, light, controls, values);

  let state = hsvFromHex(storedHex());
  let pointer = null;
  function sync(hex = hexFromHsv(state)) {
    const angle = state.h * Math.PI / 180;
    marker.style.left = `${50 + 50 * Math.sin(angle) * state.s}%`;
    marker.style.top = `${50 - 50 * Math.cos(angle) * state.s}%`;
    wheel.style.setProperty("--color-shade", String(1 - state.v));
    range.value = Math.round(state.v * 1000) / 10;
    swatch.style.backgroundColor = hex;
    field.value = hex;
    const [red, green, blue] = rgbFromHex(hex);
    values.textContent = `R ${red} · G ${green} · B ${blue}`;
  }

  function aim(event) {
    const rect = wheel.getBoundingClientRect();
    const x = 2 * (event.clientX - rect.left) / rect.width - 1;
    const y = 2 * (event.clientY - rect.top) / rect.height - 1;
    if (x || y) state.h = (Math.atan2(x, -y) * 180 / Math.PI + 360) % 360;
    state.s = Math.min(1, Math.hypot(x, y));
    sync();
  }
  wheel.addEventListener("pointerdown", event => {
    if (event.button !== 0 || pointer !== null) return;
    select(node.id);
    pointer = event.pointerId;
    wheel.setPointerCapture(pointer);
    aim(event);
  });
  wheel.addEventListener("pointermove", event => {
    if (event.pointerId === pointer) aim(event);
  });
  wheel.addEventListener("pointerup", event => {
    if (event.pointerId !== pointer) return;
    aim(event);
    pointer = null;
    updateColor(node, field.value);
  });
  wheel.addEventListener("lostpointercapture", () => {
    if (pointer === null) return;
    pointer = null;
    state = hsvFromHex(storedHex());
    sync(storedHex());
  });
  wheel.addEventListener("keydown", event => {
    const shifts = { ArrowLeft: [-3, 0], ArrowRight: [3, 0], ArrowUp: [0, .03], ArrowDown: [0, -.03] };
    const offset = shifts[event.key];
    if (!offset) return;
    event.preventDefault();
    state.h = (state.h + offset[0] + 360) % 360;
    state.s = Math.max(0, Math.min(1, state.s + offset[1]));
    sync();
    updateColor(node, field.value);
  });
  range.addEventListener("input", () => {
    state.v = Number(range.value) / 100;
    sync();
  });
  range.addEventListener("change", () => updateColor(node, field.value));
  field.addEventListener("keydown", event => {
    if (event.key === "Enter") field.blur();
  });
  field.addEventListener("change", () => {
    const value = field.value.trim();
    if (!/^#?[\da-f]{6}$/i.test(value)) {
      sync(storedHex());
      notice("Enter a color in #RRGGBB format.", true);
      return;
    }
    const hex = "#" + value.replace(/^#/, "").toUpperCase();
    state = hsvFromHex(hex);
    sync(hex);
    updateColor(node, hex);
  });
  sync(storedHex());
  return panel;
}
