// Only the native Browse button uses the RIFE picker. The arrow remains a browser upload.
const pending = new Map();

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "RIFE request failed.");
  return data;
}

// A wired cluster inlet can be empty on the outside. Only a real
// upstream source takes priority over a local video.
function bindPicker(media, panel, api, signal, connected) {
  const button = media?.querySelector(".file-select");
  const arrow = media?.querySelector(".media-upload");
  if (!button) return;
  const id = JSON.stringify([api.cacheId, api.nodeId]);
  const caption = button.textContent;
  if (arrow) arrow.title = "Upload from browser (up to 32 MiB)";

  function refresh(busy, error = "") {
    if (signal.aborted) return;
    media.inert = connected || busy;
    media.style.opacity = media.inert ? ".55" : "";
    button.textContent = busy ? "Selecting or importing…" : caption;
    button.title = busy ? button.textContent : "Browse on this computer, including files over 32 MiB";
    if (error) {
      panel.textContent = error;
      panel.hidden = false;
      panel.setAttribute("role", "alert");
    }
  }

  // Redrawing the canvas replaces the DOM even while a file dialog is open.
  // Keep the pending request tied to the originating graph and node.
  if (pending.has(id)) pending.set(id, refresh);
  refresh(pending.has(id));
  button.addEventListener("click", async event => {
    event.preventDefault();
    event.stopImmediatePropagation();
    if (api.getInputSource("images") || pending.has(id) || button.disabled) return;
    const previous = api.getParams().file;
    pending.set(id, refresh);
    panel.hidden = true;
    refresh(true);
    let error = "";
    try {
      const result = await request("/api/rife/pick-video", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: "{}",
      });
      if (result.key && !api.getInputSource("images") && api.getParams().file === previous) {
        api.setParams({file: result.key, file_label: result.label});
      }
    } catch (reason) {
      error = reason.message;
    } finally {
      const update = pending.get(id);
      pending.delete(id);
      update?.(false, error);
    }
  }, {capture: true, signal});
}

async function bindModels(original, api, signal) {
  // Native selects use a catalogue index. Bind by path so removing absent
  // entries never remaps one checkpoint to another.
  if (!original) return;
  const select = original.cloneNode(false);
  original.replaceWith(select);
  select.disabled = true;
  select.add(new Option("Checking installed models…", ""));
  try {
    const {models} = await request("/api/rife/models", {cache: "no-store", signal});
    if (signal.aborted) return;
    const saved = api.getParams().path;
    select.replaceChildren();
    if (!models.some(item => item.path === saved)) {
      const prompt = models.length ? "Select an installed model" : "Download RIFE in Model Manager";
      const placeholder = new Option(prompt, "");
      placeholder.disabled = true;
      placeholder.selected = true;
      select.add(placeholder);
    }
    for (const {path, label} of models) {
      select.add(new Option(label, path, false, path === saved));
    }
    select.disabled = original.disabled || !models.length;
    select.title = "Installed RIFE models · Model Manager → Video → RIFE";
    select.addEventListener("change", () => {
      if (select.value) api.setParam("path", select.value);
    }, {signal});
  } catch (error) {
    if (signal.aborted) return;
    select.replaceChildren(new Option("Cannot list models", ""));
    select.title = error.message;
  }
}

function bindFields(field, api, signal, sequence) {
  bindModels(field("path"), api, signal);
  const timing = field("timing");
  const device = field("device");
  function enable(key, active, tip) {
    const current = field(key);
    if (!current) return;
    current.disabled = !active || api.isConnected(key);
    current.title = tip;
  }

  function update() {
    // An exposed field's controlling select may live inside the cluster.
    const multiplier = timing ? timing.selectedIndex === 0 : api.getParams().timing === "multiply";
    const cpu = device ? device.selectedIndex === 2 : api.getParams().device === "cpu";
    enable("batch", !cpu,
      "Maximum interpolated frames per CUDA pass. Auto uses up to 8 based on available VRAM. CPU uses 1.");
    enable("fps", sequence, "Input FPS for a sequence. Videos use their own FPS.");
    enable("multiplier", multiplier, "Multiply the frame rate by 2 to 8, up to 120 FPS.");
    enable("target", !multiplier, "Choose an output rate between the input rate and 120 FPS.");
    enable("resolution", true, "Lower the motion resolution to save memory. Output dimensions stay unchanged.");
    enable("cut", true, "Mean difference between frames. Lower values detect more cuts. Set 0 to interpolate all changes.");
    enable("keep_audio", true, "A connected audio track replaces the audio from the video.");
  }

  device?.addEventListener("change", update, {signal});
  timing?.addEventListener("change", update, {signal});
  update();
}

export function render(panel, api) {
  panel.hidden = true;
  const controller = new AbortController();
  const {signal} = controller;
  api.onDispose(() => controller.abort());
  queueMicrotask(() => {
    const node = panel.closest("article.node");
    if (!node || signal.aborted) return;
    const field = key => node.querySelector('[data-param="' + key + '"]');
    const input = api.getInputSource("images");
    bindPicker(node.querySelector(".media-file"), panel, api, signal, !!input);
    const video = input && api.getGraphSnapshot()?.nodes.find(n => n.id === input.id)
      ?.outputs.find(out => out.key === input.port)?.type === "video";
    bindFields(field, api, signal, !!input && !video);
  });
}

// The host renders exposed controls on the parent without calling the child's render().
// Only decorate rows explicitly bound to a RIFE child. No host functions are replaced.
const clusterCards = new WeakMap();

// Exposed fields have no host getInputSource(). Follow the wires on the
// originating tab across both boundaries, including sibling clusters.
function clusterSource(root, nodeId, reference) {
  const path = nodeId.split("/").slice(0, -1);
  const seen = new Set();
  while (reference) {
    const {node, port} = connection(reference);
    const key = qualifyNode(node, path) + "/" + port;
    if (seen.has(key)) return null;
    seen.add(key);
    const source = graphAt(root, path)?.nodes.find(item => item.id === node);
    if (!source) return null;
    if (source.type === "cluster_input") {
      if (!path.length) return null;
      const owner = path.pop();
      reference = graphAt(root, path)?.nodes.find(item => item.id === owner)?.inputs[node];
    } else if (source.type === "cluster") {
      path.push(node);
      reference = source.graph?.nodes.find(item => item.type === "cluster_output" && item.id === port)?.inputs.value;
    } else {
      return {source, port};
    }
  }
  return null;
}

function bindCluster(card) {
  if (clusterCards.has(card) || !card.matches?.("article.node[data-id]")) return;
  const host = nodeById(card.dataset.id);
  if (host?.type !== "cluster" || !card.querySelector(".exposed-field")) return;
  const tab = activeTab;
  const children = new Map();
  for (const binding of exposedClusterFields(host)) {
    const {target, key, alias} = binding;
    if (target.type !== "rife") continue;
    const row = card.querySelector('.exposed-field[data-field="' + CSS.escape(alias) + '"]');
    if (!row) continue;
    if (!children.has(target)) {
      const nodeId = qualifyNode(host.id) + "/" + alias.slice(0, alias.lastIndexOf("/"));
      children.set(target, {nodeId, rows: new Map()});
    }
    children.get(target).rows.set(key, row);
  }
  if (!children.size) return;
  const controller = new AbortController();
  clusterCards.set(card, controller);
  for (const [target, {nodeId, rows}] of children) {
    const field = key => rows.get(key)?.querySelector("[data-param]");
    const original = field("path");
    const isConnected = key => Object.hasOwn(target.inputs, key);
    const getInputSource = key => clusterSource(tab.root, nodeId, target.inputs[key]);
    const defaults = nodeDefinition(target).fields;
    const getParams = () => ({timing: defaults.timing.default, device: defaults.device.default,
      path: defaults.path.default, file: defaults.file.default, ...target.params});
    const api = {
      nodeId, cacheId: tab.root.cacheId, isConnected, getInputSource, getParams,
      setParam(key, value) {
        // Keep the host select's mapping, undo history and downstream invalidation.
        const index = defaults[key].options.findIndex(([path]) => path === value);
        if (index < 0 || !tabHasNode(tab, target)) return;
        original.selectedIndex = index;
        original.dispatchEvent(new Event("change", {bubbles: true}));
      },
      setParams({file, file_label}) {
        if (!tabHasNode(tab, target) || getInputSource("images")) return;
        const before = snapshot(tab);
        Object.assign(target.params, {file, file_label});
        recordChange(before, tab);
        if (activeTab === tab) {
          const parts = nodeId.split("/");
          const visible = parts[tab.path.length];
          if (tab.path.every((id, i) => parts[i] === id) && nodeById(visible)) {
            invalidateDownstream([visible]);
          }
          redraw();
          updateViewer(tab);
        }
      },
    };
    const input = getInputSource("images");
    const video = input && nodeDefinition(input.source)?.outputTypes?.[input.port] === "video";
    const media = rows.get("file")?.querySelector(".media-file");
    if (media) {
      const error = document.createElement("div");
      error.hidden = true;
      media.after(error);
      bindPicker(media, error, api, controller.signal, !!input);
    }
    bindFields(field, api, controller.signal, !!input && !video);
  }
}

function observeClusters() {
  const layer = document.getElementById("nodes");
  if (!layer || typeof nodeById !== "function" || typeof exposedClusterFields !== "function" ||
      typeof qualifyNode !== "function" || typeof nodeDefinition !== "function" ||
      typeof connection !== "function" || typeof graphAt !== "function" || typeof tabHasNode !== "function" ||
      typeof snapshot !== "function" || typeof recordChange !== "function" ||
      typeof invalidateDownstream !== "function" || typeof redraw !== "function" ||
      typeof updateViewer !== "function" || typeof activeTab === "undefined") return;
  const observer = new MutationObserver(records => {
    for (const record of records) {
      for (const card of record.removedNodes) {
        if (card.parentNode === layer) continue;
        clusterCards.get(card)?.abort();
        clusterCards.delete(card);
      }
      for (const card of record.addedNodes) if (card.parentNode === layer) bindCluster(card);
    }
  });
  observer.observe(layer, {childList: true});
  for (const card of layer.children) bindCluster(card);
}

observeClusters();
