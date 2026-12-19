import { loadInputs, paintBuffer } from "./images.js";

export const replaceFields = true;
const sessions = new Map();
window.spaghMaskPro = { session: id => sessions.get(id) };

function element(tag, label) {
  const item = document.createElement(tag);
  if (label) item.textContent = label;
  return item;
}

function sourceKey(context) {
  return JSON.stringify(["image", "mask"].map(key => {
    const source = context.getInputSource(key);
    return source && [source.id, source.port, source.params.asset];
  }));
}

async function inputs(context, resolveInputs) {
  const { project } = context.getParams();
  const state = context.isConnected("image") || context.isConnected("mask")
    ? await context.getEditorState({ resolveInputs }) : { inputs: {} };
  const image = context.isConnected("image") && state.inputs.image?.url;
  const mask = context.isConnected("mask") && state.inputs.mask?.url;
  if ((context.isConnected("image") && !image) || (!project && context.isConnected("mask") && !mask)) {
    throw new Error("Run this node to refresh its inputs.");
  }
  return { image, mask: project ? "/api/maskpro/projects/" + project + "/paint" : mask,
    project, cached: state.cachedInputs === true };
}

async function edit(context, status) {
  const id = crypto.randomUUID();
  const popup = window.open("about:blank", "maskpro-" + id, "popup,width=1450,height=950,resizable=yes");
  if (!popup) { status.title = status.textContent = "Allow pop-ups to open MaskPro."; return; }
  try {
    const key = sourceKey(context);
    const session = await inputs(context, true);
    if (popup.closed) return;
    if (session.cached && !window.confirm("The current inputs could not be resolved. Edit the last cached inputs from a previous run?")) {
      popup.close();
      return;
    }
    function check() {
      if (session.project !== context.getParams().project || key !== sourceKey(context)) {
        throw new Error("MaskPro inputs or project changed. Export your mask and reopen the editor.");
      }
    }
    check();
    sessions.set(id, { ...session, apply: project => {
      check();
      if (!context.setParam("project", project)) throw new Error("The original node is no longer available.");
      if (context.getParams().auto_run) context.runWorkflow();
    } });
    const timer = setInterval(() => {
      if (popup.closed) { sessions.delete(id); clearInterval(timer); }
    }, 1000);
    popup.location.replace(new URL("./editor.html?session=" + id, import.meta.url));
  } catch (error) {
    popup.close();
    status.title = status.textContent = error.message;
  }
}

async function preview(context, canvas, status, disposed) {
  const session = await inputs(context, false);
  if (disposed()) return;
  const { image, mask, width, height } = await loadInputs(session);
  if (disposed()) return;
  const { invert_mask, preview_mode } = context.params;
  const scale = Math.min(1, 600 / Math.max(width, height));
  const w = canvas.width = Math.max(1, Math.round(width * scale));
  const h = canvas.height = Math.max(1, Math.round(height * scale));
  const ctx = canvas.getContext("2d");
  if (image) ctx.drawImage(image, 0, 0, w, h);
  else ctx.fillRect(0, 0, w, h);
  if (preview_mode !== "image") {
    const paint = paintBuffer(mask, !!session.project, width, height, scale);
    const pixels = ctx.getImageData(0, 0, w, h), data = pixels.data;
    for (let i = 0, p = 0; i < paint.length; i++, p += 4) {
      const keep = invert_mask ? paint[i] : 255 - paint[i];
      if (preview_mode === "mask") {
        data[p] = data[p+1] = data[p+2] = keep;
        data[p+3] = 255;
      } else data[p+3] = keep;
    }
    ctx.putImageData(pixels, 0, 0);
  }
  status.title = status.textContent = width + " × " + height + (session.project ? " · Saved layers" : mask ? " · Input mask" : "");
}

export function render(panel, context) {
  const params = context.params;
  panel.style.cssText = "display:grid;gap:8px;min-width:0";
  const canvas = element("canvas"), status = element("small");
  canvas.style.cssText = "width:100%;min-width:0;height:160px;object-fit:contain;cursor:pointer;border-radius:5px;background:repeating-conic-gradient(#233040 0 25%,#192333 0 50%) 0 0/18px 18px";
  canvas.title = "Double-click to edit the mask";
  const open = element("button", "Edit Mask"), clear = element("button", "Clear Mask");
  open.type = clear.type = "button";
  open.dataset.action = "edit-mask";
  open.onclick = canvas.ondblclick = () => edit(context, status);
  clear.disabled = !params.project;
  clear.onclick = () => context.setParam("project", "");
  const mode = element("select");
  for (const [value, label] of [["image","Image"],["mask","Mask"],["rgba","RGBA"]]) mode.add(new Option(label,value));
  mode.value = params.preview_mode;
  mode.onchange = () => context.setParam("preview_mode", mode.value);
  const row = element("label", "Preview");
  row.style.cssText = "display:flex;align-items:center;justify-content:space-between";
  row.append(mode);
  // Wire endpoints are measured before the preview and its caption arrive.
  status.style.cssText = "color:var(--muted);min-width:0;height:1.4em;line-height:1.4;white-space:nowrap;overflow:hidden;text-overflow:ellipsis";
  status.setAttribute("aria-live", "polite");
  panel.append(canvas, status, row);
  for (const [key, label] of [["invert_mask","Invert mask"],["auto_run","Run after save"]]) {
    const control = element("input"), line = element("label");
    control.type = "checkbox";
    control.checked = params[key];
    control.onchange = () => context.setParam(key, control.checked);
    line.append(control, " " + label);
    panel.append(line);
  }
  panel.append(open, clear);
  let disposed = false;
  context.onDispose(() => { disposed = true; });
  preview(context, canvas, status, () => disposed).catch(error => { status.title = status.textContent = error.message; });
}
