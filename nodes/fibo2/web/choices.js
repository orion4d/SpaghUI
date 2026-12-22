// The two Qwen files are shared with Krea. The generic catalogue groups all
// precisions together. Narrow only the current workflow's FIBO selections.
// Keep the full catalogue, installed files, download queue and graph untouched.
const unsupported = /^qwen3vl_4b_(fp8_scaled|int4_convrot)\.safetensors$/i;

// The editor API already qualifies node IDs. The manager gives us the nested
// workflow, so flatten its links to the same "cluster/.../node" representation.
function indexWorkflow(graph, prefix = "", byId = new Map()) {
  for (const node of graph?.nodes ?? []) {
    const id = prefix + node.id;
    const inputs = {};
    for (const [port, ref] of Object.entries(node.inputs ?? {})) {
      if (!ref) continue;
      const link = typeof ref === "string" ? {node: ref, port: "out"} : ref;
      inputs[port] = {node: prefix + link.node, port: link.port ?? "out"};
    }
    const mode = window.nodeMode?.(node, graph.groups ?? []) ?? node.mode;
    byId.set(id, {id, type: node.type, inputs, mode, params: node.params ?? {}});
    if (node.type === "cluster" && !mode) {
      indexWorkflow(node.graph ?? node.params?.graph, id + "/", byId);
    }
  }
  return byId;
}

// A condition supplied by a computed socket is unknown until execution. Never
// execute a graph to refresh the editor. Keep the fallback dimensions editable.
const conditional = Symbol("conditional");

function resolve(byId, link, kind, encoders, seen = new Set()) {
  if (!link) return null;
  const node = byId.get(link.node);
  const mode = node?.effectiveMode ?? node?.mode;
  if (!node || mode === "mute") return null;
  const key = node.id + ":" + link.port;
  if (seen.has(key)) return null;
  seen.add(key);
  const follow = ref => resolve(byId, ref, kind, encoders, seen);
  if (mode === "bypass") {
    const ports = [...(node.ports ?? Object.keys(node.inputs).map(key => ({key})))].sort((a, b) =>
      Number(b.key === link.port) - Number(a.key === link.port));
    for (const port of ports) {
      if (port.type && port.type !== kind && port.type !== "any") continue;
      const source = follow(node.inputs[port.key]);
      if (source) return source;
    }
    return null;
  }
  if (node.type === "cluster") {
    const exit = byId.get(node.id + "/" + link.port);
    return exit?.type === "cluster_output" ? follow(exit.inputs.value) : null;
  }
  if (node.type === "cluster_input") {
    const split = node.id.lastIndexOf("/");
    const owner = byId.get(node.id.slice(0, split));
    return follow(owner?.inputs[node.id.slice(split + 1)]);
  }
  if (node.type === "pass_through") return follow(node.inputs.value);
  if (node.type === "switch") return follow(node.inputs[(node.params.selected ?? "A").toLowerCase()]);
  if (node.type === "boolean_switch" && link.port === "out_value") {
    let toggle = node.params.toggle ?? false;
    if (node.inputs.toggle) {
      const control = resolve(byId, node.inputs.toggle, "boolean", null, new Set(seen));
      if (control?.type === "primitive" && control.params.mode === "boolean") {
        toggle = control.params.boolean ?? false;
      } else if (control) {
        // Both loaders can feed FIBO. For images, do not assume which road is active.
        const a = follow(node.inputs.road_a);
        const b = follow(node.inputs.road_b);
        return a || b ? conditional : null;
      }
    }
    return follow(toggle ? node.inputs.road_b : node.inputs.road_a);
  }
  const output = node.outputs?.find(o => o.key === link.port);
  if (output?.type && ![kind, "any"].includes(output.type)) return null;
  if (node.type === "load_text_encoder") encoders?.add(node.id);
  return node;
}

export function referenceState(api) {
  const keys = Array.from({length: 16}, (_, i) => "image" + (i + 1)).filter(key => api.isConnected(key));
  if (!keys.length) return "none";
  const graph = api.getGraphSnapshot();
  // The graph snapshot includes port types and effective modes, but omits switch values.
  const byId = indexWorkflow(window.workflow?.());
  for (const node of graph?.nodes ?? []) {
    byId.set(node.id, {...node, params: byId.get(node.id)?.params ?? {}});
  }
  const owner = byId.get(api.nodeId);
  if (!owner) return "conditional";
  let state = "inactive";
  for (const key of keys) {
    const source = resolve(byId, owner.inputs[key], "image");
    if (source === conditional) state = "conditional";
    else if (source) return "active";
  }
  return state;
}

function encoderIds(graph) {
  const byId = indexWorkflow(graph);
  const ids = new Set();
  for (const node of byId.values()) {
    if (node.mode || !["fibo2_dev", "fibo2_edit_turbo"].includes(node.type)) continue;
    resolve(byId, node.inputs.encoder, "text_encoder", ids);
  }
  return ids;
}

function filterSelections(dialog) {
  const panels = dialog.querySelectorAll(".mm-selection");
  if (!panels.length || typeof window.workflow !== "function") return;
  const ids = encoderIds(window.workflow());
  for (const panel of panels) {
    const title = panel.querySelector(":scope > summary");
    const count = title?.querySelector(".mm-chip");
    const label = title?.lastElementChild?.textContent;
    if (!count || !label?.startsWith("Node ")) continue;
    const fibo = label.slice(5).split(", ").some(id => ids.has(id));
    if (!fibo) continue;
    const rows = [...panel.querySelectorAll(":scope > .mm-file")];
    const names = rows.map(row => row.querySelector(".mm-info > strong")?.textContent);
    if (!names.some(name => unsupported.test(name))) continue;
    let visible = 0;
    rows.forEach((row, i) => {
      if (!unsupported.test(names[i])) {
        visible++;
        return;
      }
      row.style.display = "none";
      // Keep a useful diagnosis without offering an incompatible download.
      if (i === 0 && !panel.querySelector(".fibo2-warning")) {
        const warning = document.createElement("div");
        warning.className = "mm-hint mm-warning fibo2-warning";
        warning.textContent = names[i] + " is incompatible with FIBO. Choose BF16 or INT8 ConvRot.";
        row.before(warning);
      }
    });
    const text = visible + (visible === 1 ? " file" : " choices");
    if (count.textContent !== text) count.textContent = text;
  }
}

// Model Manager is loaded asynchronously. Observe only its own dialog while
// open, including re-renders after a download or a selection change.
const observer = new MutationObserver(records => {
  const dialog = records[0]?.target.closest?.("#model-manager");
  if (dialog?.open) filterSelections(dialog);
});
function watch(dialog) {
  observer.disconnect();
  if (!dialog.open) return;
  filterSelections(dialog);
  observer.observe(dialog, {childList: true, subtree: true});
}
document.addEventListener("toggle", event => {
  if (event.target.id === "model-manager") watch(event.target);
}, true);
const current = document.querySelector("#model-manager[open]");
if (current) watch(current);
