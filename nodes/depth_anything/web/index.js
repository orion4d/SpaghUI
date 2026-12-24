// The extra row changes port positions after the initial graph layout.
let layoutFrame;
function updateWires() {
  cancelAnimationFrame(layoutFrame);
  layoutFrame = requestAnimationFrame(() => window.drawWires?.());
}

async function weightsRequest(kind, pick, signal) {
  const response = await fetch("/api/depth-weights" + (pick ? "/pick" : ""), {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({kind}), signal,
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Cannot read depth weights.");
  return result;
}

function addWeightsPicker(input, api, signal) {
  const field = input?.closest(".node-field");
  if (!field) return;
  const row = document.createElement("div");
  row.className = "checkpoint-picker";
  row.style.margin = "4px 0 0";
  const select = document.createElement("select");
  select.setAttribute("aria-label", "Depth weights");
  const browse = document.createElement("button");
  browse.type = "button";
  browse.textContent = "Browse…";
  browse.title = "Choose local weights (.safetensors, .pth, .pt)";
  const status = document.createElement("span");
  status.setAttribute("role", "status");
  status.hidden = true;
  row.append(select, browse, status);
  field.append(row);
  updateWires();
  let models = [];
  const library = document.createElement("button");
  library.type = "button";
  library.textContent = "Get models…";
  library.style.gridColumn = "1 / -1";
  library.hidden = true;
  row.append(library);
  function openLibrary() {
    window.dispatchEvent(new CustomEvent("spaghui:get-models", {detail: {id: api.nodeId, title: api.type}}));
  }
  library.addEventListener("click", openLibrary, {signal});
  function refresh() {
    const path = input.value;
    const label = path.split(/[\\/]/).pop() || "Choose weights";
    const current = new Option(label, path);
    current.title = path;
    select.replaceChildren(current);
    select.title = input.title = path;
    for (const model of models) {
      if (model.path === path) continue;
      const option = new Option(model.name, model.path);
      option.title = model.path;
      select.add(option);
    }
    const downloads = document.createElement("optgroup");
    downloads.label = "Model Manager";
    downloads.append(new Option("Get models…", ""));
    select.append(downloads);
  }
  function report(error) {
    if (signal.aborted) return;
    status.hidden = false;
    status.textContent = error.message;
    updateWires();
  }
  input.addEventListener("change", refresh, {signal});
  select.addEventListener("change", () => {
    if (select.selectedOptions[0]?.parentElement.tagName === "OPTGROUP") {
      select.selectedIndex = 0;
      openLibrary();
    } else {
      api.setParam("path", select.value);
    }
  }, {signal});
  browse.addEventListener("click", async () => {
    status.hidden = true;
    updateWires();
    browse.disabled = true;
    try {
      const result = await weightsRequest(api.type, true, signal);
      if (result.path && !signal.aborted) api.setParam("path", result.path);
    } catch (error) {
      report(error);
    } finally {
      browse.disabled = false;
    }
  }, {signal});
  refresh();
  weightsRequest(api.type, false, signal).then(result => {
    if (signal.aborted) return;
    models = result.models;
    library.hidden = models.length > 0;
    refresh();
    updateWires();
  }).catch(report);
}

// Only change the presentation of inactive controls. Keep the saved manual range.
export function render(panel, api) {
  panel.style.display = "none";
  const listeners = new AbortController();
  api.onDispose(() => listeners.abort());
  queueMicrotask(() => {
    if (!panel.isConnected || listeners.signal.aborted) return;
    const body = panel.parentElement;
    const field = key => body.querySelector(`[data-param="${key}"]`);
    addWeightsPicker(field("path"), api, listeners.signal);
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
