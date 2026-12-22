export function render(panel, api) {
  panel.hidden = true;
  const lifetime = new AbortController();
  api.onDispose(() => lifetime.abort());
  queueMicrotask(() => {
    if (!panel.isConnected || lifetime.signal.aborted) return;
    const field = name => panel.parentElement.querySelector(`[data-param="${name}"]`);
    const source = field("source_mode");
    if (!source) return;
    const connected = api.isConnected("images");
    const hasMask = api.isConnected("mask");
    const local = field("local_video");
    // Older builds have a single Choose button. Newer builds group Browse
    // and Upload in the same field. Disable the entire field in both cases.
    const upload = panel.parentElement.querySelector(".media-file")
      ?? panel.parentElement.querySelector(".file-select")?.closest(".field-control");
    source.disabled = connected;
    const fps = field("fps");
    const input = connected && api.getInputSource?.("images");
    const upstream = input && api.getGraphSnapshot?.()?.nodes.find(node => node.id === input.id);
    if (fps && (!connected || upstream?.outputs.some(port => port.key === input.port && port.type === "video"))) {
      fps.disabled = true;
      fps.title = "Video files use their own frame rate. Sequence FPS applies to image frames.";
    }
    function update() {
      const auto = source.selectedIndex === 0;
      if (upload) {
        upload.inert = connected || !auto;
        upload.style.opacity = upload.inert ? ".45" : "";
      }
      if (local) {
        local.disabled = connected || (auto && Boolean(api.getParams().file));
        local.placeholder = "data/inputs/SAM31";
        local.title = "Enter the filename only, for example clip.mp4";
      }
    }
    if (hasMask) {
      for (const key of ["prompt", "threshold", "order", "index"]) {
        const input = field(key);
        if (!input) continue;
        input.disabled = true;
        input.title = "Using the connected first-frame mask";
      }
    }
    source.addEventListener("change", update, {signal: lifetime.signal});
    update();
  });
}
