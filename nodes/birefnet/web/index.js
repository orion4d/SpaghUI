export const hiddenFields = ["path"];
export const replaceFields = false;

export function render(panel, context) {
  let alive = true;
  const row = document.createElement("div");
  row.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:5px;margin:5px 0";
  const label = document.createElement("label");
  label.textContent = "Model";
  label.style.cssText = "font-size:12px";
  const select = document.createElement("select");
  select.setAttribute("aria-label", "BiRefNet model");
  select.style.cssText = "width:100%;min-width:0";
  const browse = document.createElement("button");
  browse.type = "button"; browse.textContent = "Browse...";
  const refresh = document.createElement("button");
  refresh.type = "button"; refresh.textContent = "↻";
  refresh.title = "Refresh BiRefNet models"; refresh.setAttribute("aria-label", refresh.title);
  const input = document.createElement("input");
  input.type = "text"; input.placeholder = "Model path (optional)";
  input.setAttribute("aria-label", "BiRefNet model path");
  input.value = context.getParams().path || "";
  input.style.cssText = "width:100%;min-width:0;font-size:11px";
  const status = document.createElement("div");
  status.setAttribute("role", "status");
  status.style.cssText = "font-size:11px;opacity:.8;overflow-wrap:anywhere;margin:4px 0";
  const release = document.createElement("button");
  release.type = "button"; release.textContent = "Release model";
  release.style.cssText = "margin-top:4px";
  row.append(select, browse, refresh);
  panel.append(label, row, input, status, release);
  for (const event of ["pointerdown", "wheel", "dblclick"]) panel.addEventListener(event, e => e.stopPropagation());
  context.onDispose(() => { alive = false; });
  async function request(url, body) {
    const response = await fetch(url, body === undefined ? {} : {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
    });
    const value = await response.json();
    if (!response.ok) throw new Error(value.error || "BiRefNet request failed.");
    return value;
  }
  async function listing() {
    try {
      const data = await request("/api/birefnet/models");
      if (!alive) return;
      const current = context.getParams().path || "";
      select.replaceChildren();
      const automatic = document.createElement("option");
      automatic.value = ""; automatic.textContent = "Auto (first local model)";
      select.append(automatic);
      for (const model of data.models) {
        const option = document.createElement("option");
        option.value = model.path; option.textContent = model.name;
        select.append(option);
      }
      if (current && !data.models.some(model => model.path === current)) {
        const option = document.createElement("option");
        option.value = current; option.textContent = current.split(/[\\/]/).at(-1);
        select.append(option);
      }
      select.value = current;
      status.textContent = data.models.length + " local model(s)";
      status.title = data.directory;
    } catch (error) {
      if (alive) status.textContent = error.message === "Resource not found."
        ? "Restart SpaghUI to load BiRefNet, then reload this page." : error.message;
    }
  }
  select.onchange = () => context.setParam("path", select.value);
  input.onchange = () => context.setParam("path", input.value.trim());
  refresh.onclick = listing;
  browse.onclick = async () => {
    browse.disabled = true;
    try {
      const selected = await request("/api/birefnet/pick", {path: context.getParams().path || ""});
      if (alive && selected.path) context.setParam("path", selected.path);
    } catch (error) { if (alive) status.textContent = error.message; }
    finally { if (alive) browse.disabled = false; }
  };
  release.onclick = async () => {
    try { await request("/api/birefnet/release", {}); if (alive) status.textContent = "Model released."; }
    catch (error) { if (alive) status.textContent = error.message; }
  };
  listing();
}
