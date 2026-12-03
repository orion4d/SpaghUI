export const replaceFields = true;
const editors = {
  Orion4D_DropShadow: ["Drop Shadow", "drop_shadow_app.html", "__orion4dDropShadowBridge"],
  Orion4D_GradientFillV2: ["Fill / Gradient Generator", "gradient_fill_app.html", "__orion4dGradientBridge"],
  InteractiveCropNode: ["Interactive Crop", "interactive_crop_app.html", "__orion4dInteractiveCropBridge"],
  Orion4D_LayerManager: ["Layer Manager", "layer_manager_app.html", "__orion4dLayerManagerBridge"],
};
const sessions = new Map();
let serial = 0;
const parse = value => { try { return JSON.parse(value || "{}"); } catch { return {}; } };
function state(session) {
  if (!session) return null;
  const params = session.context.getParams();
  const layers = [];
  for (let i = 1; i <= 20; i++) {
    const input = session.state.inputs?.[`L${i}_image`], cached = session.state.images?.[`layer_${i}`];
    if (input || cached) layers.push({ index: i, imageSrc: cached?.url || input?.url,
      rawSrc: input?.url, cacheSrc: cached?.url, hasMask: session.context.isConnected(`L${i}_mask`), maskReady: !!cached });
  }
  return { title: session.editor[0], settings: { ...params }, imageSrc: session.state.inputs?.image?.url || "",
    document: Object.fromEntries(["canvas_width", "canvas_height", "bg_hex", "flatten_output", "invert_input_masks"].map(k => [k, params[k]])),
    config: parse(params.layer_config), layers, revision: session.revision };
}
function apply(session, changes) {
  if (!session || !session.context.setParams(changes)) return null;
  session.revision++;
  return { ...session.context.getParams() };
}
function signature(session) {
  const input = session.context.getInputSource("image");
  return input ? JSON.stringify([input.id, input.port, input.params]) : "";
}
async function refresh(session, force = false) {
  if (!session || session.refreshing) return;
  session.refreshing = true;
  try {
    const next = await session.context.getEditorState({ resolveInputs: force && session.resolveInputs });
    if (JSON.stringify(next) !== JSON.stringify(session.state)) { session.state = next; session.revision++; }
    session.signature = signature(session);
  } finally { session.refreshing = false; }
}
export function render(panel, context) {
  const editor = editors[context.type];
  if (!editor) return;
  const open = document.createElement("button");
  open.textContent = "Open " + editor[0]; open.style.cssText = "width:100%;margin:6px 0;padding:8px";
  const status = document.createElement("div");
  status.style.cssText = "font-size:12px;opacity:.8;margin:5px 0";
  status.textContent = context.type === "Orion4D_LayerManager" ? "Connect image layers, then open the editor." : "Open the editor to adjust settings.";
  panel.append(open, status);
  for (const name of ["pointerdown", "wheel", "dblclick"]) panel.addEventListener(name, event => event.stopPropagation());
  open.addEventListener("click", () => {
    const id = Date.now() * 100 + (++serial % 100);
    const session = { context, editor, state: { inputs: {}, images: {}, ui: {} }, revision: 0,
      resolveInputs: ["Orion4D_DropShadow", "InteractiveCropNode"].includes(context.type) };
    sessions.set(id, session);
    window[editor[2]] ??= {
      getState: id => state(sessions.get(id)),
      refreshImage(id, force = false) {
        const session = sessions.get(id);
        return force ? refresh(session, true).then(() => session?.state.inputs?.image?.url || "") : session?.state.inputs?.image?.url || "";
      },
      refreshLayers: id => state(sessions.get(id)),
      applySettings: (id, changes) => apply(sessions.get(id), changes),
      resetSettings: id => ({ ...sessions.get(id)?.context.params }),
      applyState(id, value) {
        if (!apply(sessions.get(id), { ...value.document, layer_config: JSON.stringify(value.config) })) return null;
        return { document: value.document, config: value.config };
      },
    };
    const popup = window.open("about:blank", `spaghui-layer-${id}`, "width=1400,height=920");
    if (!popup) { sessions.delete(id); status.textContent = "Allow this editor window in your browser."; return; }
    const fail = error => {
      status.textContent = error.message === "Resource not found." ? "Restart SpaghUI to load the updated backend, then reload this page." : error.message;
    };
    refresh(session, true).then(() => {
      if (!popup.closed) popup.location.href = new URL(editor[1] + "?nodeId=" + id, new URL(context.webURL, location.origin)).href;
    }).catch(error => { fail(error); popup.close(); });
    const timer = setInterval(async () => {
      if (popup.closed) { clearInterval(timer); sessions.delete(id); return; }
      try { await refresh(session, signature(session) !== session.signature); } catch (error) { fail(error); }
    }, 1000);
  });
}
