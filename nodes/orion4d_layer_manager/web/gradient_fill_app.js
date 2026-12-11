const MAX_COLORS = 10;
const PALETTE_DEFAULTS = {};
for (let index = 1; index <= MAX_COLORS; index++) {
    PALETTE_DEFAULTS["color_" + index] = "#FFFFFF";
    PALETTE_DEFAULTS["opacity_" + index] = 1;
}
const CENTERED_MODES = ["radial", "angular", "reflected", "diamond"];
const ANGLED_MODES = ["linear", "angular", "reflected"];

const DEFAULTS = {
    width: 1024, height: 1024, fill_mode: "solid", color_count: "1",
    invert: false, angle: 0, center_x: 0.5, center_y: 0.5,
    inner_border_px: 0, border_color: "#FFFFFF", border_opacity: 1,
};

const nodeId = Number(new URLSearchParams(location.search).get("nodeId"));
const bridge = window.opener?.__orion4dGradientBridge;
const canvas = document.querySelector("#previewCanvas");
const ctx = canvas.getContext("2d");
const stage = document.querySelector(".preview-stage");
const statusEl = document.querySelector("#status");
const canvasInfo = document.querySelector("#canvasInfo");
const presetSelect = document.querySelector("#presetSelect");
const fields = Object.fromEntries(Object.keys(DEFAULTS).map(id => [id, document.getElementById(id)]));
fields.border_color_text = document.getElementById("border_color_text");
const stopEditor = document.querySelector("#stopEditor");
const stopTrack = document.querySelector("#stopTrack");
const ramp = document.querySelector("#gradientRamp");
const rampContext = ramp.getContext("2d");
const stopPosition = document.querySelector("#stopPosition");
const distributeStops = document.querySelector("#distributeStops");
const swatchList = document.querySelector("#colorSwatches");
const colorPicker = document.querySelector("#selectedColor");
const colorHex = document.querySelector("#selectedColorHex");
const colorLabel = document.querySelector("#colorLabel");
const transparency = document.querySelector("#selectedTransparency");
const transparencyValue = document.querySelector('output[for="selectedTransparency"]');
const swatches = Array.from({ length: MAX_COLORS }, (_, index) => {
    const number = index + 1;
    fields.color_count.add(new Option(String(number), String(number)));
    const button = document.createElement("button");
    button.type = "button";
    button.title = "Color " + number;
    button.setAttribute("aria-label", button.title);
    button.addEventListener("click", () => selectStop(number));
    swatchList.append(button);
    return button;
});
const stopHandles = Array.from({ length: MAX_COLORS }, (_, index) => {
    const number = index + 1;
    const handle = document.createElement("button");
    handle.type = "button";
    handle.className = "gradient-stop";
    handle.addEventListener("click", () => selectStop(number));
    handle.addEventListener("pointerdown", event => {
        if (event.button !== 0 || draggingStop) return;
        event.preventDefault();
        handle.focus({ preventScroll: true });
        selectStop(number);
        draggingStop = { number, pointerId: event.pointerId, startX: event.clientX,
            startPosition: displayedPosition(activePositions()[index]) };
        handle.setPointerCapture(event.pointerId);
    });
    handle.addEventListener("keydown", event => {
        const step = event.shiftKey ? 10 : 1;
        const position = displayedPosition(activePositions()[index]);
        const target = {
            ArrowLeft: position - step, ArrowDown: position - step,
            ArrowRight: position + step, ArrowUp: position + step, Home: 0, End: 100,
        }[event.key];
        if (target === undefined) return;
        event.preventDefault();
        selectStop(number);
        setStopPosition(number, target);
    });
    stopTrack.append(handle);
    return handle;
});
const checkerCanvas = document.createElement("canvas");
checkerCanvas.width = checkerCanvas.height = 24;
const checkerContext = checkerCanvas.getContext("2d");
checkerContext.fillStyle = "#cbd0d7";
checkerContext.fillRect(0, 0, 24, 24);
checkerContext.fillStyle = "#9199a5";
checkerContext.fillRect(0, 0, 12, 12);
checkerContext.fillRect(12, 12, 12, 12);
const checkerPattern = ctx.createPattern(checkerCanvas, "repeat");

let palette = { ...PALETTE_DEFAULTS };
let selectedStop = 1;
let colorCount = 1;
let stopPositions = [];
let draggingStop = null;
let currentPreset = "";
let drawRaf = 0;
let viewportWidth = 0;
let viewportHeight = 0;
let lastBoard = null;
let draggingCenter = false;

function clamp(value, min, max) { return Math.max(min, Math.min(max, Number(value))); }
function normalizeHex(value, fallback) {
    let text = String(value || "").trim();
    if (!text.startsWith("#")) text = `#${text}`;
    if (/^#[0-9a-f]{3}$/i.test(text)) text = `#${text[1]}${text[1]}${text[2]}${text[2]}${text[3]}${text[3]}`;
    return /^#[0-9a-f]{6}$/i.test(text) ? text.toUpperCase() : fallback;
}
function hexToRgb(hex) {
    const value = normalizeHex(hex, "#FFFFFF").slice(1);
    return [parseInt(value.slice(0,2),16), parseInt(value.slice(2,4),16), parseInt(value.slice(4,6),16)];
}
function rgba(hex, alpha) {
    const [r,g,b] = hexToRgb(hex);
    return `rgba(${r},${g},${b},${alpha})`;
}

function evenlySpacedStops(count) {
    return Array.from({ length: count }, (_, index) => index / (count - 1));
}

function loadPositions(raw, count) {
    let positions;
    try { positions = JSON.parse(raw ?? "[]"); } catch { return []; }
    if (!Array.isArray(positions) || positions.length !== Math.max(2, count)) return [];
    return positions.every(value => Number.isFinite(value) && value >= 0 && value <= 1) ? positions : [];
}

function activePositions() {
    return stopPositions.length ? stopPositions : evenlySpacedStops(Math.max(2, colorCount));
}

function displayedPosition(position) {
    return 100 * (fields.invert.checked ? 1 - position : position);
}

function selectStop(number) {
    selectedStop = number;
    updatePalette();
}

function setStopPosition(number, percent) {
    stopPositions = [...activePositions()];
    const tenths = Math.round(clamp(percent, 0, 100) * 10);
    stopPositions[number - 1] = (fields.invert.checked ? 1000 - tenths : tenths) / 1000;
    updatePalette();
    scheduleDraw();
}

function changeColorCount() {
    colorCount = Number(fields.color_count.value);
    const stopCount = Math.max(2, colorCount);
    if (stopPositions.length) {
        stopPositions = stopPositions.slice(0, stopCount);
        while (stopPositions.length < stopCount) {
            const boundaries = [0, ...stopPositions].sort((a, b) => a - b).concat(1);
            let start = 0, widestGap = 0;
            for (let index = 1; index < boundaries.length; index++) {
                const gap = boundaries[index] - boundaries[index - 1];
                if (gap > widestGap) {
                    widestGap = gap;
                    start = boundaries[index - 1];
                }
            }
            stopPositions.push(start + widestGap / 2);
        }
    }
    updatePalette();
}

function readForm() {
    return {
        ...palette,
        stop_positions_json: JSON.stringify(stopPositions),
        width: clamp(Math.round(Number(fields.width.value) || 1), 1, 8192),
        height: clamp(Math.round(Number(fields.height.value) || 1), 1, 8192),
        fill_mode: fields.fill_mode.value,
        color_count: String(fields.color_count.value),
        invert: fields.invert.checked,
        angle: Number(fields.angle.value),
        center_x: Number(fields.center_x.value),
        center_y: Number(fields.center_y.value),
        inner_border_px: Number(fields.inner_border_px.value),
        border_color: normalizeHex(fields.border_color_text.value, "#FFFFFF"),
        border_opacity: Number(fields.border_opacity.value),
    };
}

function writeForm(next) {
    const settings = { ...DEFAULTS, ...next };
    for (const key of Object.keys(DEFAULTS)) {
        if (fields[key].type === "checkbox") fields[key].checked = Boolean(settings[key]);
        else fields[key].value = settings[key];
    }
    if (!fields.color_count.value) fields.color_count.value = "1";
    colorCount = Number(fields.color_count.value);
    stopPositions = loadPositions(settings.stop_positions_json, colorCount);
    for (let index = 1; index <= MAX_COLORS; index++) {
        const color = "color_" + index, opacity = "opacity_" + index;
        palette[color] = normalizeHex(settings[color], PALETTE_DEFAULTS[color]);
        const value = Number(settings[opacity] ?? 1);
        palette[opacity] = Number.isFinite(value) ? clamp(value, 0, 1) : 1;
    }
    const border = normalizeHex(settings.border_color, DEFAULTS.border_color);
    fields.border_color.value = border;
    fields.border_color_text.value = border;
    selectedStop = 1;
    updatePalette();
    scheduleDraw();
}

function updatePalette() {
    const mode = fields.fill_mode.value;
    const solid = mode === "solid";
    const count = solid ? 1 : colorCount;
    const positions = activePositions();
    const centered = CENTERED_MODES.includes(mode);
    selectedStop = solid ? 1 : Math.min(selectedStop, positions.length);
    const transparentEnd = selectedStop > count;
    document.querySelector("#colorCountControl").hidden = solid;
    stopEditor.hidden = solid;
    swatchList.hidden = count < 2;
    document.querySelector("#selectedColorControl").hidden = transparentEnd;
    document.querySelector("#transparencyControl").hidden = solid || transparentEnd;
    document.querySelector("#fadeHint").hidden = solid || count !== 1;
    document.querySelector("#angleControl").hidden = !ANGLED_MODES.includes(mode);
    document.querySelector("#centerControls").hidden = !centered;
    document.querySelector("#invertControl").hidden = solid;
    document.querySelector(".preview-hint").hidden = !centered;
    canvas.classList.toggle("has-center", centered);

    stopPosition.value = Math.round(displayedPosition(positions[selectedStop - 1]) * 10) / 10;
    distributeStops.disabled = stopPositions.length === 0;
    stopHandles.forEach((handle, index) => {
        const number = index + 1;
        handle.hidden = index >= positions.length;
        if (handle.hidden) return;
        const position = displayedPosition(positions[index]);
        const isTransparentEnd = number > count;
        const label = isTransparentEnd ? "Transparent end" : "Color " + number;
        handle.title = label + " · " + Math.round(position * 10) / 10 + "%";
        handle.setAttribute("aria-label", handle.title);
        handle.setAttribute("aria-pressed", String(selectedStop === number));
        handle.style.setProperty("--position", position + "%");
        handle.style.setProperty("--swatch", isTransparentEnd ? "transparent" :
            rgba(palette["color_" + number], palette["opacity_" + number]));
    });
    swatches.forEach((button, index) => {
        const number = index + 1;
        button.hidden = number > count;
        button.style.setProperty("--swatch", rgba(palette["color_" + number], palette["opacity_" + number]));
        button.setAttribute("aria-pressed", String(selectedStop === number));
    });
    if (!transparentEnd) {
        colorLabel.textContent = count > 1 ? "Color " + selectedStop : "Color";
        colorHex.value = palette["color_" + selectedStop];
        colorPicker.value = colorHex.value;
        transparency.value = Math.round((1 - palette["opacity_" + selectedStop]) * 100);
        transparencyValue.textContent = transparency.value + "%";
    }
}

function updateLabels() {
    document.querySelector('[data-for="angle"]').textContent = `${Math.round(Number(fields.angle.value))}°`;
    document.querySelector('[data-for="center_x"]').textContent = Number(fields.center_x.value).toFixed(2);
    document.querySelector('[data-for="center_y"]').textContent = Number(fields.center_y.value).toFixed(2);
    document.querySelector('[data-for="inner_border_px"]').textContent = `${Math.round(Number(fields.inner_border_px.value))}px`;
    document.querySelector('[data-for="border_opacity"]').textContent = `${Math.round(Number(fields.border_opacity.value) * 100)}%`;
}

function resizeCanvas() {
    const width = Math.max(1, Math.floor(stage.clientWidth));
    const height = Math.max(1, Math.floor(stage.clientHeight));
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const bufferWidth = Math.round(width * dpr);
    const bufferHeight = Math.round(height * dpr);
    if (canvas.width !== bufferWidth || canvas.height !== bufferHeight) {
        canvas.width = bufferWidth;
        canvas.height = bufferHeight;
    }
    viewportWidth = width;
    viewportHeight = height;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { width, height };
}

function gradientStops(settings) {
    const positions = activePositions();
    return positions.map((position, index) => {
        const number = Math.min(colorCount, index + 1);
        return { position, rgb: hexToRgb(settings["color_" + number]),
            alpha: index < colorCount ? settings["opacity_" + number] : 0 };
    }).sort((a, b) => a.position - b.position);
}

function renderGradient(targetWidth, targetHeight, s, stops) {
    const scale = Math.min(1, 720 / Math.max(s.width, s.height), targetWidth / s.width, targetHeight / s.height);
    const rw = Math.max(Math.min(2, s.width), Math.round(s.width * scale));
    const rh = Math.max(Math.min(2, s.height), Math.round(s.height * scale));
    const offscreen = document.createElement("canvas");
    offscreen.width = rw;
    offscreen.height = rh;
    const offctx = offscreen.getContext("2d");
    if (s.fill_mode === "solid") {
        offctx.fillStyle = s.color_1;
        offctx.fillRect(0, 0, rw, rh);
        return offscreen;
    }

    const image = offctx.createImageData(rw, rh);
    const theta = (Number(s.angle) % 360) * Math.PI / 180;
    const vx = Math.cos(theta), vy = Math.sin(theta);
    const cx = clamp(s.center_x, 0, 1), cy = clamp(s.center_y, 0, 1);
    const maxX = s.width > 1 ? 1 : 0, maxY = s.height > 1 ? 1 : 0;
    const endX = maxX * vx, endY = maxY * vy;
    const linearMin = Math.min(0, endX) + Math.min(0, endY);
    const linearSpan = Math.max(1e-6, Math.abs(endX) + Math.abs(endY));
    const reflectedMax = Math.max(1e-6, ...[0, maxX].flatMap(x => [0, maxY].map(y => Math.abs((x - cx)*vx + (y-cy)*vy))));
    const farX = Math.max(cx, 1 - cx), farY = Math.max(cy, 1 - cy);
    const radialMax = Math.hypot(farX, farY);
    const diamondMax = farX + farY;
    const tau = Math.PI * 2;

    for (let y = 0; y < rh; y++) {
        const ny = y / Math.max(1, rh - 1);
        for (let x = 0; x < rw; x++) {
            const nx = x / Math.max(1, rw - 1);
            const dx = nx - cx, dy = ny - cy;
            let t = 0;
            switch (s.fill_mode) {
                case "linear": t = (nx * vx + ny * vy - linearMin) / linearSpan; break;
                case "reflected": t = Math.abs(dx * vx + dy * vy) / reflectedMax; break;
                case "radial": t = Math.hypot(dx, dy) / radialMax; break;
                case "diamond": t = (Math.abs(dx) + Math.abs(dy)) / diamondMax; break;
                case "angular": t = ((Math.atan2(dy, dx) - theta) % tau + tau) % tau / tau; break;
            }
            t = clamp(t, 0, 1);
            if (s.invert) t = 1 - t;
            let index = 0;
            while (index < stops.length - 2 && t >= stops[index + 1].position) index++;
            const left = stops[index], right = stops[index + 1];
            const span = right.position - left.position;
            const fraction = span > 0 ? clamp((t - left.position) / span, 0, 1) : Number(t >= right.position);
            const leftWeight = (1 - fraction) * left.alpha, rightWeight = fraction * right.alpha;
            const alpha = leftWeight + rightWeight;
            const offset = (y * rw + x) * 4;
            if (alpha > 0) {
                for (let channel = 0; channel < 3; channel++) {
                    image.data[offset + channel] = (left.rgb[channel] * leftWeight + right.rgb[channel] * rightWeight) / alpha;
                }
            }
            image.data[offset + 3] = alpha * 255;
        }
    }
    offctx.putImageData(image, 0, 0);
    return offscreen;
}

function draw() {
    drawRaf = 0;
    const settings = readForm();
    const { width, height } = resizeCanvas();
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#090d12";
    ctx.fillRect(0, 0, width, height);

    const margin = 22;
    const scale = Math.max(.0001, Math.min((width - margin * 2) / settings.width, (height - margin * 2) / settings.height));
    const boardW = Math.max(1, settings.width * scale);
    const boardH = Math.max(1, settings.height * scale);
    const bx = (width - boardW) / 2;
    const by = (height - boardH) / 2;
    lastBoard = { x: bx, y: by, w: boardW, h: boardH };
    canvasInfo.textContent = `${settings.width} × ${settings.height}`;

    const stops = gradientStops(settings);
    if (!stopEditor.hidden) {
        const stripeSettings = { ...settings, width: ramp.width, height: 1, fill_mode: "linear", angle: 0 };
        rampContext.clearRect(0, 0, ramp.width, 1);
        rampContext.drawImage(renderGradient(ramp.width, 1, stripeSettings, stops), 0, 0);
    }
    const rendered = renderGradient(boardW, boardH, settings, stops);
    ctx.save();
    ctx.translate(bx, by);
    ctx.fillStyle = checkerPattern;
    ctx.fillRect(0, 0, boardW, boardH);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(rendered, 0, 0, boardW, boardH);

    if (settings.inner_border_px > 0 && settings.border_opacity > 0) {
        const x = Math.min(boardW / 2, settings.inner_border_px * scale);
        const y = Math.min(boardH / 2, settings.inner_border_px * scale);
        ctx.fillStyle = rgba(settings.border_color, settings.border_opacity);
        ctx.beginPath();
        ctx.rect(0, 0, boardW, y);
        ctx.rect(0, boardH - y, boardW, y);
        ctx.rect(0, y, x, boardH - 2 * y);
        ctx.rect(boardW - x, y, x, boardH - 2 * y);
        ctx.fill();
    }
    ctx.restore();

    ctx.strokeStyle = "rgba(255,255,255,.35)";
    ctx.lineWidth = 1;
    ctx.strokeRect(bx + .5, by + .5, boardW - 1, boardH - 1);

    if (CENTERED_MODES.includes(settings.fill_mode)) {
        const px = bx + settings.center_x * boardW;
        const py = by + settings.center_y * boardH;
        ctx.save();
        ctx.beginPath(); ctx.arc(px, py, 7, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(0,0,0,.35)"; ctx.fill();
        ctx.lineWidth = 2; ctx.strokeStyle = "white"; ctx.stroke();
        ctx.restore();
    }
}

function scheduleDraw() {
    updateLabels();
    if (!drawRaf) drawRaf = requestAnimationFrame(draw);
}

function updateCenterFromPointer(event) {
    if (!lastBoard) return;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    fields.center_x.value = clamp((x - lastBoard.x) / lastBoard.w, 0, 1).toFixed(2);
    fields.center_y.value = clamp((y - lastBoard.y) / lastBoard.h, 0, 1).toFixed(2);
    scheduleDraw();
}
canvas.addEventListener("pointerdown", event => {
    if (!CENTERED_MODES.includes(fields.fill_mode.value)) return;
    draggingCenter = true;
    canvas.setPointerCapture(event.pointerId);
    updateCenterFromPointer(event);
});
canvas.addEventListener("pointermove", event => { if (draggingCenter) updateCenterFromPointer(event); });
canvas.addEventListener("pointerup", event => { draggingCenter = false; canvas.releasePointerCapture?.(event.pointerId); });
canvas.addEventListener("pointercancel", () => { draggingCenter = false; });

async function readJsonResponse(response) {
    let payload = {};
    try { payload = await response.json(); } catch {}
    if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
    return payload;
}
async function refreshPresets(preferred = currentPreset) {
    try {
        const payload = await readJsonResponse(await fetch("/orion4d/gradient_presets", { cache: "no-store" }));
        const names = Array.isArray(payload.presets) ? payload.presets : [];
        presetSelect.replaceChildren(new Option("— Preset —", ""));
        for (const name of names) presetSelect.add(new Option(name, name));
        currentPreset = names.includes(preferred) ? preferred : "";
        presetSelect.value = currentPreset;
    } catch (error) { statusEl.textContent = `Preset error — ${error.message}`; }
}
async function loadPreset(name) {
    if (!name) { currentPreset = ""; return; }
    try {
        const payload = await readJsonResponse(await fetch(`/orion4d/gradient_presets/${encodeURIComponent(name)}`, { cache: "no-store" }));
        currentPreset = payload.name || name;
        writeForm(payload.data || DEFAULTS);
        statusEl.textContent = `Preset loaded — ${currentPreset}`;
    } catch (error) { statusEl.textContent = `Preset error — ${error.message}`; }
}
async function savePreset(name, overwrite = false) {
    const cleanName = String(name || "").trim();
    if (!cleanName) return;
    if (overwrite && !window.confirm(`Overwrite preset “${cleanName}”?`)) return;
    try {
        const payload = await readJsonResponse(await fetch("/orion4d/gradient_presets/save", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: cleanName, data: readForm() }),
        }));
        currentPreset = payload.name || cleanName;
        await refreshPresets(currentPreset);
        statusEl.textContent = `Preset saved — ${currentPreset}`;
    } catch (error) { statusEl.textContent = `Preset error — ${error.message}`; }
}
async function savePresetAs() {
    const name = window.prompt("Preset name:", currentPreset || "New Gradient");
    if (name) await savePreset(name, false);
}
async function deletePreset() {
    const name = presetSelect.value;
    if (!name || !window.confirm(`Delete preset “${name}”?`)) return;
    try {
        await readJsonResponse(await fetch("/orion4d/gradient_presets/delete", {
            method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
        }));
        currentPreset = "";
        await refreshPresets();
        statusEl.textContent = `Preset deleted — ${name}`;
    } catch (error) { statusEl.textContent = `Preset error — ${error.message}`; }
}

function apply() {
    const applied = bridge?.applySettings?.(nodeId, readForm());
    if (!applied) {
        statusEl.textContent = "Unable to reach the SpaghUI node";
        return false;
    }
    statusEl.textContent = "Settings applied to SpaghUI";
    return true;
}

for (const key of Object.keys(DEFAULTS)) {
    fields[key]?.addEventListener("input", scheduleDraw);
    fields[key]?.addEventListener("change", scheduleDraw);
}
fields.fill_mode.addEventListener("change", updatePalette);
fields.color_count.addEventListener("change", changeColorCount);
fields.invert.addEventListener("change", updatePalette);
stopTrack.addEventListener("pointermove", event => {
    if (draggingStop?.pointerId !== event.pointerId) return;
    const delta = 100 * (event.clientX - draggingStop.startX) / stopTrack.clientWidth;
    setStopPosition(draggingStop.number, draggingStop.startPosition + delta);
});
stopTrack.addEventListener("lostpointercapture", event => {
    if (draggingStop?.pointerId === event.pointerId) draggingStop = null;
});
stopPosition.addEventListener("change", () => {
    if (Number.isFinite(stopPosition.valueAsNumber)) setStopPosition(selectedStop, stopPosition.valueAsNumber);
    else updatePalette();
});
stopPosition.addEventListener("keydown", event => {
    if (event.key === "Enter") stopPosition.blur();
});
distributeStops.addEventListener("click", () => {
    stopPositions = [];
    updatePalette();
    scheduleDraw();
});
colorPicker.addEventListener("input", () => {
    palette["color_" + selectedStop] = colorPicker.value.toUpperCase();
    updatePalette();
    scheduleDraw();
});
colorHex.addEventListener("change", () => {
    const key = "color_" + selectedStop;
    palette[key] = normalizeHex(colorHex.value, palette[key]);
    updatePalette();
    scheduleDraw();
});
transparency.addEventListener("input", () => {
    palette["opacity_" + selectedStop] = (100 - Number(transparency.value)) / 100;
    updatePalette();
    scheduleDraw();
});
fields.border_color.addEventListener("input", () => { fields.border_color_text.value = fields.border_color.value.toUpperCase(); scheduleDraw(); });
fields.border_color_text.addEventListener("change", () => { fields.border_color.value = normalizeHex(fields.border_color_text.value, "#FFFFFF"); fields.border_color_text.value = fields.border_color.value; scheduleDraw(); });

presetSelect.addEventListener("change", () => loadPreset(presetSelect.value));
document.querySelector("#savePreset").addEventListener("click", () => currentPreset ? savePreset(currentPreset, true) : savePresetAs());
document.querySelector("#savePresetAs").addEventListener("click", savePresetAs);
document.querySelector("#deletePreset").addEventListener("click", deletePreset);
document.querySelector("#applySettings").addEventListener("click", apply);
document.querySelector("#applyClose").addEventListener("click", () => { if (apply()) window.close(); });
document.querySelector("#resetSettings").addEventListener("click", () => writeForm(bridge?.resetSettings?.(nodeId) || DEFAULTS));
document.querySelector("#closeApp").addEventListener("click", () => window.close());

const resizeObserver = new ResizeObserver(() => {
    const nextWidth = Math.max(1, Math.floor(stage.clientWidth));
    const nextHeight = Math.max(1, Math.floor(stage.clientHeight));
    if (nextWidth !== viewportWidth || nextHeight !== viewportHeight) scheduleDraw();
});
resizeObserver.observe(stage);
window.addEventListener("resize", scheduleDraw, { passive: true });

refreshPresets();
if (!window.opener || !bridge || !Number.isFinite(nodeId)) {
    statusEl.textContent = "Open this application from the Gradient Fill node";
    writeForm(DEFAULTS);
} else {
    const state = bridge.getState(nodeId);
    if (!state) {
        statusEl.textContent = "Gradient Fill node not found";
        writeForm(DEFAULTS);
    } else {
        document.title = `${state.title} — Orion4D`;
        statusEl.textContent = "Connected to SpaghUI";
        writeForm(state.settings);
    }
}
