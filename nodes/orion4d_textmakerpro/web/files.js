const messages = new Map();
const parse = value => { try { return JSON.parse(value || "{}"); } catch { return {}; } };
export function renderFiles(panel, context, resolveControls, apply) {
  let alive = true;
  const key = context.cacheId + "/" + context.nodeId;
  const name = document.createElement("input");
  name.type = "text"; name.placeholder = "Creation name"; name.maxLength = 96;
  name.setAttribute("aria-label", "Creation name");
  name.value = context.getParams().textmaker_file || "";
  name.style.cssText = "width:100%;box-sizing:border-box;margin:5px 0";
  const list = document.createElement("select");
  list.setAttribute("aria-label", "Saved creations");
  list.style.cssText = "width:100%;margin-bottom:5px";
  const buttons = document.createElement("div");
  buttons.style.cssText = "display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px";
  const status = document.createElement("div");
  status.setAttribute("role", "status");
  status.style.cssText = "font-size:11px;overflow-wrap:anywhere;color:var(--muted);margin:5px 0";
  status.textContent = messages.get(key) || "";
  const folder = document.createElement("div");
  folder.style.cssText = "font-size:10px;overflow-wrap:anywhere;color:var(--muted);user-select:text";
  folder.textContent = "Creations folder: nodes/orion4d_textmakerpro/text_creations";
  function message(value) {
    messages.set(key, value);
    if (messages.size > 64) messages.delete(messages.keys().next().value);
    if (alive) status.textContent = value;
  }
  async function json(path, body) {
    const response = await fetch(path, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "File operation failed.");
    return data;
  }
  async function refresh(selected = list.value) {
    const data = await json("/textmakerpro/list");
    if (!alive) return;
    list.replaceChildren(new Option("Select a saved creation...", ""));
    for (const item of data.items || []) list.append(new Option(item.name || item, item.name || item));
    list.value = selected;
  }
  function button(label, operation) {
    const control = document.createElement("button");
    control.textContent = label;
    control.addEventListener("click", async () => {
      control.disabled = true;
      try { await operation(); } catch (error) { message(error.message); }
      finally { control.disabled = false; }
    });
    buttons.append(control);
  }
  button("Clear", () => {
    message("Current creation cleared.");
    context.setParams({ textmaker_file: "", textmaker_config: "{}", textmaker_image: "" });
  });
  button("Refresh", () => refresh());
  button("Load", async () => {
    if (!list.value) throw new Error("Select a creation to load.");
    const data = await json("/textmakerpro/load?" + new URLSearchParams({ name: list.value }));
    data.config = { ...(data.config || {}), image_revision: Date.now() };
    message("Loaded " + list.value);
    apply(data, list.value);
  });
  button("Save", async () => {
    const current = context.getParams(), title = name.value.trim() || list.value;
    if (!title) throw new Error("Enter a creation name.");
    if (!current.textmaker_image) throw new Error("Open the editor and Apply before saving a creation.");
    const values = await resolveControls();
    const config = parse(current.textmaker_config);
    config.canvas = { ...(config.canvas || {}), width: values.canvas_width, height: values.canvas_height,
      transparent_background: values.transparent_background, background_hex: values.background_hex };
    config.image_revision = Date.now();
    const saved = await json("/textmakerpro/save", { name: title, config, imagePath: current.textmaker_image,
      canvasWidth: values.canvas_width, canvasHeight: values.canvas_height,
      transparentBackground: values.transparent_background, backgroundHex: values.background_hex });
    message("Saved " + saved.name + ".json and " + saved.name + ".png");
    context.setParams({ textmaker_file: saved.name, textmaker_config: JSON.stringify(config),
      textmaker_image: saved.imagePath || current.textmaker_image });
  });
  button("Delete", async () => {
    const selected = list.value;
    if (!selected) throw new Error("Select a creation to delete.");
    await json("/textmakerpro/delete", { name: selected });
    message("Deleted " + selected);
    if (context.getParams().textmaker_file === selected)
      context.setParams({ textmaker_file: "", textmaker_config: "{}", textmaker_image: "" });
    else await refresh("");
  });
  list.addEventListener("change", () => { if (list.value) name.value = list.value; });
  panel.append(name, list, buttons, status, folder);
  refresh(context.getParams().textmaker_file || "").catch(error => message(error.message));
  json("/textmakerpro/storage").then(data => {
    if (alive) folder.textContent = "Creations folder: " + data.creationsDirectory;
  }).catch(() => {});
  context.onDispose(() => { alive = false; });
}
