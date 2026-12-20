export function render(panel, api) {
  let disposed = false;
  api.onDispose(() => { disposed = true; });
  const box = document.createElement("div");
  box.className = "upscale-stats";
  if (api.type === "pixel_shift_upscale") box.style.height = "137px";
  box.textContent = "Run to see output size and tile details.";
  panel.append(box);
  api.getEditorState().then(({ ui }) => {
    if (disposed || !ui?.target) return;
    const [w, h] = ui.target;
    const sizes = document.createElement("strong");
    sizes.textContent = ui.source.join(" × ") + " → " + w + " × " + h;
    box.replaceChildren(sizes);
    for (const [label, value] of [
      ["Last output", (w * h / 1e6).toFixed(2) + " MP"],
      ["Scale", "×" + ui.scale + " (model ×" + ui.native + ")"],
      ...(ui.passes ? [["Passes", ui.passes + " · " + ui.fusion]] : []),
      ["Tiles", ui.tiles === 1 ? "Single tile" : ui.tiles + " · " + ui.tile + " px"],
      ["Precision", ui.device.toUpperCase() + " · " + ui.precision]
    ]) {
      const row = document.createElement("div");
      const data = document.createElement("span");
      data.textContent = value;
      row.append(label, data);
      box.append(row);
    }
  }).catch(() => { box.textContent = "No previous upscale details."; });
}
