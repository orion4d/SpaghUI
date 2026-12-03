import { renderFiles } from "./files.js";
export const replaceFields = false;
export const hiddenFields = ["textmaker_file", "textmaker_config", "textmaker_image"];
const controls = ["canvas_width", "canvas_height", "transparent_background", "background_hex"];
function parse(value) { try { return JSON.parse(value || "{}"); } catch { return {}; } }
function payload(values, context) {
  return { canvasWidth: values.canvas_width, canvasHeight: values.canvas_height,
    transparentBackground: values.transparent_background, backgroundHex: values.background_hex,
    locks: Object.fromEntries(controls.map(key => [key, context.isConnected(key)])) };
}

export function render(panel, context) {
  let alive = true, revision = -1, refreshing = false;
  const preview = document.createElement("img");
  preview.style.cssText = "display:none;width:100%;max-height:220px;object-fit:contain";
  const params = () => context.getParams();
  if (params().textmaker_image) {
    preview.src = "/textmakerpro/image?" + new URLSearchParams({ path: params().textmaker_image });
    preview.style.display = "block";
  }
  const open = document.createElement("button");
  open.textContent = "Open TextMakerPro";
  open.style.cssText = "width:100%;margin:7px 0;padding:8px";
  const hint = document.createElement("div");
  hint.style.cssText = "font-size:12px;opacity:.8";
  hint.setAttribute("role", "status");
  hint.textContent = "Text, shapes, image layers and effects";
  panel.append(preview, open, hint);
  for (const event of ["pointerdown", "wheel", "dblclick"]) panel.addEventListener(event, event => event.stopPropagation());


  async function resolveControls() {
    const values = await context.resolveParams(controls);
    if (!Number.isInteger(values.canvas_width) || !Number.isInteger(values.canvas_height) ||
        values.canvas_width < 16 || values.canvas_height < 16 ||
        values.canvas_width > 8192 || values.canvas_height > 8192 ||
        values.canvas_width * values.canvas_height > 40000000) {
      throw new Error("Choose canvas dimensions from 16 to 8192 pixels, up to 40 megapixels.");
    }
    if (alive) {
      const card = panel.closest(".node");
      for (const key of controls) {
        const input = card?.querySelector(`[data-param="${key}"]`);
        if (input && document.activeElement !== input) {
          if (input.type === "checkbox") input.checked = values[key];
          else input.value = values[key];
        }
      }
      preview.style.background = values.transparent_background
        ? "repeating-conic-gradient(#202c3a 0 25%,#283646 0 50%) 0/16px 16px"
        : values.background_hex;
      hint.textContent = "Text, shapes, image layers and effects";
    }
    return values;
  }
  async function refresh() {
    const current = context.getRevision();
    if (refreshing || current === revision) return;
    refreshing = true;
    try { await resolveControls(); revision = current; }
    catch (error) { if (alive) hint.textContent = error.message === "Resource not found." ? "Restart SpaghUI to load the updated backend, then reload this page." : error.message; revision = current; }
    finally { refreshing = false; }
  }
  refresh();
  const refreshTimer = setInterval(refresh, 500);
  context.onDispose(() => { alive = false; clearInterval(refreshTimer); });

  function apply(value, filename = "") {
    const current = params();
    const changes = {
      canvas_width: value.canvasWidth ?? value.config?.canvas?.width ?? current.canvas_width,
      canvas_height: value.canvasHeight ?? value.config?.canvas?.height ?? current.canvas_height,
      transparent_background: value.transparentBackground ?? value.config?.canvas?.transparent_background ?? current.transparent_background,
      background_hex: value.backgroundHex ?? value.config?.canvas?.background_hex ?? current.background_hex,
      textmaker_config: JSON.stringify(value.config || {}),
      textmaker_image: value.imagePath || "", textmaker_file: filename,
    };
    return context.setParams(changes);
  }
  renderFiles(panel, context, resolveControls, apply);

  open.addEventListener("click", async () => {
    const popup = window.open("about:blank",
      "spaghui-textmaker-" + context.cacheId + "-" + context.nodeId.replaceAll("/", "-"), "width=1500,height=950");
    if (!popup) { hint.textContent = "Allow this editor window in your browser."; return; }
    let resolved;
    try { resolved = await resolveControls(); }
    catch (error) { hint.textContent = error.message === "Resource not found." ? "Restart SpaghUI to load the updated backend, then reload this page." : error.message; popup.close(); return; }
    if (popup.closed) return;
    let popupRevision = context.getRevision(), syncing = false;
    function listener(event) {
      if (event.origin !== location.origin || event.source !== popup) return;
      if (event.data?.type === "textmakerpro:ready") popup.postMessage({
        type: "textmakerpro:init", payload: { config: parse(params().textmaker_config), ...payload(resolved, context) },
      }, location.origin);
      if (event.data?.type === "textmakerpro:apply") {
        apply(event.data.payload || {});
        window.removeEventListener("message", listener);
      }
      if (event.data?.type === "textmakerpro:cancel") window.removeEventListener("message", listener);
    }
    window.addEventListener("message", listener);
    popup.location.href = new URL("textmakerpro.html", new URL(context.webURL, location.origin)).href;
    const timer = setInterval(async () => {
      if (popup.closed) {
        clearInterval(timer); window.removeEventListener("message", listener); return;
      }
      const nextRevision = context.getRevision();
      if (syncing || nextRevision === popupRevision) return;
      syncing = true;
      try {
        const next = await resolveControls();
        const changed = controls.filter(key => JSON.stringify(next[key]) !== JSON.stringify(resolved[key]));
        resolved = next; popupRevision = nextRevision;
        popup.postMessage({ type: "textmakerpro:controls", payload: { ...payload(next, context), changed } }, location.origin);
      } catch (error) { if (alive) hint.textContent = error.message === "Resource not found." ? "Restart SpaghUI to load the updated backend, then reload this page." : error.message; }
      finally { syncing = false; }
    }, 500);
  });
}
