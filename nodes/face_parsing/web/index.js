// The regular Parts field remains available to text connections and live editors.
const regions = [
  "Skin", "Nose", "Hair",
  "Left eye", "Right eye", "Glasses",
  "Left brow", "Right brow", "Hat",
  "Left ear", "Right ear", "Earring",
  "Upper lip", "Lower lip", "Mouth",
  "Neck", "Necklace", "Clothes",
  "Background",
];

export function render(panel, api) {
  const hint = document.createElement("small");
  hint.style.color = "var(--muted)";
  if (api.isConnected("parts")) {
    hint.textContent = "Selection controlled by the Parts input.";
    panel.append(hint);
    return;
  }
  for (const event of ["pointerdown", "dblclick"]) {
    panel.addEventListener(event, e => e.stopPropagation());
  }
  panel.style.cssText = "display:grid;gap:6px";
  function grid() {
    const row = document.createElement("div");
    row.style.cssText = "display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px";
    panel.append(row);
    return row;
  }
  function button(row, text, click) {
    const item = document.createElement("button");
    item.type = "button";
    item.style.cssText = "min-height:26px;font-size:12px;padding:3px;overflow-wrap:anywhere";
    item.textContent = text;
    item.onclick = click;
    row.append(item);
    return item;
  }
  const presets = grid();
  for (const [label, value] of [
    ["Retouch", "skin, nose"],
    ["Face", "skin, nose, left eye, right eye, left brow, right brow, mouth, upper lip, lower lip"],
    ["Head", "skin, nose, left eye, right eye, left brow, right brow, mouth, upper lip, lower lip, hair, left ear, right ear, glasses, hat, earring"],
  ]) {
    button(presets, label, () => api.setParam("parts", value)).title = value;
  }
  const parts = grid();
  const read = text => new Set(text.toLowerCase().split(",").map(key => key.trim()).filter(Boolean));
  const buttons = new Map();
  for (const label of regions) {
    const key = label.toLowerCase();
    const item = button(parts, label, () => {
      const current = read(api.getParams().parts);
      if (current.has(key)) current.delete(key);
      else current.add(key);
      api.setParam("parts", [...current].join(", "));
    });
    if (key === "skin") item.title = "Facial skin only. Choose Retouch to include the nose.";
    buttons.set(key, item);
  }
  button(parts, "All", () => api.setParam("parts", regions.join(", ").toLowerCase()));
  button(parts, "Clear", () => api.setParam("parts", ""));
  panel.append(hint);
  function reflect(value) {
    const selected = read(value);
    for (const [key, item] of buttons) {
      const active = selected.has(key);
      item.setAttribute("aria-pressed", String(active));
      item.style.background = active ? "#204945" : "";
      item.style.borderColor = active ? "var(--accent)" : "";
    }
    const invalid = [...selected].filter(key => !buttons.has(key));
    let tip = api.isConnected("region")
      ? "Face region frames one crop. Output stays full size."
      : "For small faces, connect a mask to Face region.";
    if (selected.size === 1 && selected.has("skin")) tip = "Facial skin only. Retouch includes the nose.";
    hint.textContent = invalid.length ? "Unknown parts · " + invalid.join(", ") :
      selected.size + " / 19 selected · " + tip;
  }
  reflect(api.params.parts);
  const scope = new AbortController();
  api.onDispose(() => scope.abort());
  queueMicrotask(() => {
    const field = panel.parentElement?.querySelector('[data-param="parts"]');
    field?.addEventListener("input", () => reflect(field.value), {signal: scope.signal});
  });
}
