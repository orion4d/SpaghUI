// Only change the presentation of inactive controls. Keep the saved manual range.
export function render(panel, api) {
  panel.style.display = "none";
  const listeners = new AbortController();
  api.onDispose(() => listeners.abort());
  queueMicrotask(() => {
    if (!panel.isConnected || listeners.signal.aborted) return;
    const body = panel.parentElement;
    const field = key => body.querySelector(`[data-param="${key}"]`);
    const video = api.type === "video_depth_anything";
    const mode = field(video ? "source_mode" : "mask_mode");
    if (!mode) return;
    if (!video) {
      const hints = {
        resize_by: "Short side keeps more detail on wide or tall images and uses more memory.",
        exposure: "Auto lifts deep shadows for inference only. Original disables correction. Cutout always keeps the original colors.",
        depth_scale: "Sets how near and far values map to brightness and manual mask thresholds. Auto foreground uses inverse depth.",
        depth_black: "Depth output only. Values at or below this level become black before inversion.",
        depth_white: "Depth output only. Values at or above this level become white before inversion.",
        depth_gamma: "Adjust midtones on the depth map without changing the mask.",
        depth_edges: "Refine depth contours using the source image. Zero keeps the model's contours.",
      };
      for (const [key, title] of Object.entries(hints)) {
        const input = field(key);
        if (input) input.title = title;
      }
    }
    function update() {
      const first = mode.selectedIndex === 0;
      if (video) {
        const linked = api.isConnected("images");
        mode.disabled = linked;
        // Let the native uploader keep ownership of its own busy/disabled state.
        const upload = body.querySelector(".media-file");
        if (upload) {
          upload.inert = linked || !first;
          upload.style.opacity = upload.inert ? ".45" : "";
        }
        const local = field("local_video");
        if (local) {
          local.disabled = linked || (first && Boolean(api.getParams().file));
          local.title = linked ? "Using connected video or frames" :
            local.disabled ? "Select Local filename under File source" : "File in data/inputs/DepthAnything";
        }
      } else {
        const params = api.getParams();
        for (const key of ["mask_min", "mask_max"]) {
          const input = field(key);
          if (!input) continue;
          input.disabled = first || api.isConnected(key);
          input.value = first ? "" : params[key];
          input.placeholder = first ? "Auto" : "";
          input.title = first ? "Choose Depth range to set manual thresholds" : "";
        }
      }
    }
    update();
    mode.addEventListener("change", update, {signal: listeners.signal});
  });
}
