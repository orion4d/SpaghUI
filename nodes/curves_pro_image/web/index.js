import { applyCurves } from "./curves.js";

export const replaceFields = true;
const sources = new Map();
const modes = new Map();
async function pixels(url) {
  if (sources.has(url)) {
    const value = sources.get(url);
    sources.delete(url); sources.set(url, value);
    return value;
  }
  const pending = (async () => {
    const response = await fetch(url, { cache: "force-cache" });
    if (!response.ok) throw new Error("Input preview is unavailable. Run this node once to refresh it.");
    const image = await createImageBitmap(await response.blob());
    try {
      const ratio = Math.min(1, 1024 / Math.max(image.width, image.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(image.width * ratio));
      canvas.height = Math.max(1, Math.round(image.height * ratio));
      const context = canvas.getContext("2d", { willReadFrequently: true });
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      return context.getImageData(0, 0, canvas.width, canvas.height);
    } finally { image.close(); }
  })();
  sources.set(url, pending);
  while (sources.size > 4) sources.delete(sources.keys().next().value);
  try { return await pending; }
  catch (error) { sources.delete(url); throw error; }
}
function valueOf(source, draft, seen = new Set()) {
  if (!source || seen.has(source.id)) return undefined;
  const next = new Set([...seen, source.id]);
  if (source.type === "curves_pro" && source.port === "all_curves_json") {
    return draft?.id === source.id ? draft.value :
      valueOf(source.getInputSource("all_curves_json"), draft, next) ?? source.params.all_curves_json;
  }
  if (Object.hasOwn(source.params, source.port)) return source.params[source.port];
  if (source.type === "text") return source.params.text;
  return undefined;
}
export function render(panel, context) {
  let alive = true, source = null, lastState = null, draft = null, frame = 0;
  const key = context.cacheId + "/" + context.nodeId;
  let mode = modes.get(key) || "modified";
  const controls = document.createElement("div");
  controls.style.cssText = "display:flex;gap:5px;margin:5px 0";
  const canvas = document.createElement("canvas");
  canvas.className = "curves-live-image";
  canvas.setAttribute("aria-label", "Live curves image preview");
  canvas.style.cssText = "display:none;width:100%;height:auto;border-radius:5px;background:repeating-conic-gradient(#202c3a 0 25%,#283646 0 50%) 0/16px 16px";
  canvas.hidden = true;
  const status = document.createElement("div");
  status.className = "curves-live-status";
  status.style.cssText = "font-size:12px;color:var(--muted);margin:5px 0;line-height:1.4";
  status.setAttribute("role", "status");
  status.textContent = "Loading input preview...";
  const buttons = ["original", "modified"].map(name => {
    const button = document.createElement("button");
    button.textContent = name === "original" ? "Original" : "Modified";
    button.addEventListener("click", () => {
      mode = name;
      modes.set(key, mode);
      while (modes.size > 64) modes.delete(modes.keys().next().value);
      updateButtons(); schedule();
    });
    controls.append(button);
    return button;
  });
  function updateButtons() {
    buttons.forEach((button, index) => {
      const active = mode === ["original", "modified"][index];
      button.setAttribute("aria-pressed", active);
      button.style.borderColor = active ? "var(--accent)" : "";
      button.style.color = active ? "var(--accent)" : "";
    });
  }
  updateButtons();
  let input;
  if (!context.isConnected("curves_json")) {
    input = document.createElement("textarea");
    input.value = context.params.curves_json;
    input.rows = 3;
    input.maxLength = 65536;
    input.setAttribute("aria-label", "Curves JSON");
    input.style.cssText = "width:100%;box-sizing:border-box;resize:vertical";
    input.addEventListener("input", () => { input.setCustomValidity(""); schedule(); });
    input.addEventListener("change", () => {
      try { applyCurves(new Uint8Array(), input.value); }
      catch (error) { input.setCustomValidity(error.message); input.reportValidity(); return; }
      context.setParam("curves_json", input.value);
    });
    panel.append(input);
  }
  panel.append(controls, canvas, status);
  for (const name of ["pointerdown", "dblclick", "wheel"]) panel.addEventListener(name, event => event.stopPropagation());
  function curveData() {
    return context.isConnected("curves_json")
      ? valueOf(context.getInputSource("curves_json"), draft) ?? lastState?.ui?.curves_json ?? context.params.curves_json
      : input.value;
  }
  function draw() {
    frame = 0;
    if (!alive || !source) return;
    try {
      const output = mode === "original" ? source : new ImageData(applyCurves(source.data, curveData()), source.width, source.height);
      canvas.width = source.width; canvas.height = source.height;
      canvas.getContext("2d").putImageData(output, 0, 0);
      canvas.hidden = false; canvas.style.display = "block";
      status.textContent = mode === "original" ? "Original input" : "Live preview";
      canvas.dataset.mode = mode;
    } catch (error) { status.textContent = error.message; }
  }
  function schedule() {
    if (alive && !frame) frame = requestAnimationFrame(draw);
  }
  function live(event) {
    if (!alive || event.detail?.cacheId !== context.cacheId) return;
    const upstream = context.getInputSource("curves_json");
    if (!upstream || event.detail.nodeId !== upstream.id || !Object.hasOwn(event.detail.values, "all_curves_json")) return;
    draft = { id: upstream.id, value: event.detail.values.all_curves_json };
    schedule();
  }
  window.addEventListener("spaghui:node-parameter-preview", live);
  context.onDispose(() => {
    alive = false; cancelAnimationFrame(frame);
    window.removeEventListener("spaghui:node-parameter-preview", live);
  });
  (async () => {
    try {
      if (!context.isConnected("image")) { status.textContent = "Connect an image to preview its curves."; return; }
      const upstream = context.getInputSource("image");
      let url;
      if (upstream?.type === "source" && !upstream.params.asset) { status.textContent = "Choose an image in Load Image."; return; }
      if (upstream?.type === "source" && upstream.params.asset) {
        url = "/api/curves-pro/source/" + encodeURIComponent(upstream.params.asset);
      } else {
        lastState = await context.getEditorState();
        url = lastState.inputs?.image?.url;
      }
      if (!url) { status.textContent = "Run this node once to cache its processed input."; return; }
      const loaded = await pixels(url);
      if (!alive) return;
      source = loaded; schedule();
    } catch (error) { if (alive) status.textContent = error.message; }
  })();
}
