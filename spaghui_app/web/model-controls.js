"use strict";

let backend = { rust: false, models: {} };

let checkpointLists = new WeakMap();
window.addEventListener("spaghui:model-paths-changed", () => {
  checkpointLists = new WeakMap();
  refreshBackend().catch(error => notice(error.message, true)).finally(() => {
    if (activeTab) redraw();
  });
});

function updateBackend(status) {
  if (!status.models) throw new Error("Restart the SpaghUI server.");
  if (Object.keys(backend.models).some(kind => backend.models[kind].directory !== status.models[kind]?.directory)) {
    revision++;
  }
  backend = status;

}

function modelInfo(kind) {
  return backend.models[kind] ?? { directory: "", files: [], error: null };
}

async function refreshBackend() {
  updateBackend(await (await request("/api/status")).json());
}

async function modelsRequest(route, payload) {
  const response = await request("/api/models/" + route, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
  });
  return response.json();
}

// Commit a confirmed Model Manager selection as a single native undo step.
function applyWorkflowModel(root, bindings, value) {
  if (!activeTab || workflow() !== root || !Array.isArray(bindings) || !bindings.length ||
      typeof value !== "string" || !value) return false;
  const byId = new Map([...graphNodes(root)].map(entry => [entry.id, entry.node]));
  const changes = new Map();
  for (const {node: id, type, field, row, before} of bindings) {
    const node = byId.get(id);
    if (!node || node.type !== type || node.mode === "mute" || node.mode === "bypass" ||
        node.inputs?.[field] || !node.params || (!Object.hasOwn(node.params, field) && !Object.hasOwn(nodeDefinition(node).fields || {}, field))) return false;
    const edits = changes.get(id) || new Map();
    if (row === null) {
      if ((node.params[field] ?? "") !== before) return false;
      edits.set(field, value);
    } else {
      if (type !== "model_only_lora_stack" || field !== "stack" || !Number.isInteger(row)) return false;
      const stack = JSON.parse(edits.get(field) ?? node.params[field] ?? "[]");
      const rows = Array.isArray(stack) ? stack : stack.rows;
      if (!Array.isArray(rows) || stack.stack_enabled === false) return false;
      if (!rows.length && row === 0 && before === "") rows.push({name: "", enabled: true, strength: 1});
      const entry = rows[row];
      if (!entry || entry.enabled === false || (entry.name ?? "") !== before) return false;
      if (entry.name !== value) delete entry.trigger_text;
      entry.name = value;
      edits.set(field, JSON.stringify(stack));
    }
    changes.set(id, edits);
  }
  // Validate every target before changing any of them, including repeated LoRA rows.
  const before = snapshot();
  const affected = new Set();
  for (const [id, edits] of changes) {
    const node = byId.get(id);
    for (const [field, next] of edits) node.params[field] = next;
    checkpointLists.delete(node);
    const parts = id.split("/");
    if (activeTab.path.every((part, i) => parts[i] === part) && parts.length > activeTab.path.length)
      affected.add(parts[activeTab.path.length]);
  }
  recordChange(before);
  invalidateDownstream([...affected]);
  redraw();
  updateViewer(activeTab);
  return true;
}

function getModelsFor(node) {
  const target = [...graphNodes(workflow())].find(entry => entry.node === node);
  if (!target) return;
  window.dispatchEvent(new CustomEvent("spaghui:get-models",
    {detail: {id: target.id, title: nodeDefinition(node).name}}));
}

function renderCheckpointPicker(node, host = node, caption = nodeDefinition(node).fields.path.label) {
  const tab = activeTab;
  const path = node.params.path ?? "";
  const kind = outputType(node, "out");
  const label = element("label", "checkpoint-picker");
  label.append(element("span", "", caption));
  const menu = element("select");
  menu.title = path;
  const fileName = path.split(/[\\/]/).pop();
  menu.append(element("option", "", fileName || `Choose ${caption.split(" · ").at(-1)}…`));
  menu.disabled = true;
  label.append(menu);
  const payload = { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind, path }) };
  const setPath = filename => {
    if (!tabHasNode(tab, node)) return;
    const before = snapshot(tab);
    node.params.path = filename;
    if (tab === activeTab && nodeById(host.id) === host) invalidateDownstream([host.id]);
    recordChange(before, tab);
    if (tab === activeTab) {
      redraw();
      updateViewer(tab);
    }
  };
  const browse = button("Browse…", async () => {
    try {
      const result = await (await request("/api/checkpoints/pick", payload)).json();
      if (result.path) setPath(result.path);
    } catch (error) { notice(error.message, true); }
  });
  label.append(browse);
  let listing = checkpointLists.get(node);
  if (listing?.path !== path) {
    const result = request("/api/checkpoints", payload).then(response => response.json());
    checkpointLists.set(node, listing = { path, result });
    result.catch(() => { if (checkpointLists.get(node)?.result === result) checkpointLists.delete(node); });
  }
  listing.result.then(({ directory, files, projectDefault, selected = fileName }) => {
    const entries = [...new Set(["", ...(selected ? [selected] : []), ...files])];
    menu.replaceChildren(...entries.map(name => {
      const option = element("option", "", name || (projectDefault ? `Choose ${caption.split(" · ").at(-1)}…` : "Use project models folder"));
      option.value = name;
      return option;
    }));
    menu.value = selected;
    menu.title = projectDefault ? directory : path;
    const get = new Option("Get models…", "");
    if (nodeDefinition(node).modelLoader) menu.append(get);
    menu.disabled = !files.length && !selected && !get.parentNode;
    menu.addEventListener("change", () => {
      if (menu.selectedOptions[0] === get) {
        menu.value = selected;
        getModelsFor(node);
        return;
      }
      const selected = menu.value;
      setPath(selected && !projectDefault ? `${directory}/${selected}` : selected);
    });
  }).catch(error => { menu.title = error.message; });
  return label;
}

function renderModelControls(panel, node, def) {
  const kind = node.type;
  const info = modelInfo(kind);
  const { label, extensions } = def.models;
  const folderField = element("label", "field", "Model directory");
  const folderPath = element("input");
  Object.assign(folderPath, {
    type: "text", value: info.directory, spellcheck: false, title: info.directory
  });
  folderField.append(folderPath);
  folderField.title = "Shared by all nodes of this type";
  const folderActions = element("div", "folder-actions");
  const saveFolder = async path => {
    updateBackend(await modelsRequest("directory", { kind, path }));
    const current = modelInfo(kind);
    notice(current.error ?? "Model directory saved.", Boolean(current.error));
  };
  const runFolderAction = async action => {
    folderPath.disabled = true;
    const controls = [...folderActions.children];
    for (const control of controls) control.disabled = true;
    try {
      await action();
      if (kind === "load_upscale_model") redraw();
      else if (selected === node.id) showProperties();
    } catch (error) {
      notice(error.message, true);
    } finally {
      folderPath.disabled = false;
      for (const control of controls) control.disabled = false;
    }
  };
  const apply = button("Apply", () => runFolderAction(() => saveFolder(folderPath.value)));
  folderPath.addEventListener("keydown", event => {
    if (event.key === "Enter") apply.click();
  });
  folderActions.append(button("Browse…", () => runFolderAction(async () => {
    const { path } = await modelsRequest("pick", { kind });
    if (path !== null) await saveFolder(path);
  })), apply, button("Default", () => runFolderAction(() => saveFolder(null))));
  panel.append(folderField, folderActions);
  if (info.error || !info.files.length) {
    const hint = `No compatible files (${extensions.join(", ")}) in this directory.`;
    panel.append(element("p", "hint", info.error ?? hint));
  }

  const field = element("label", "field", label);
  const menu = element("select");
  const options = [...new Set(["", node.params.engine || "", ...info.files])];
  for (const name of options) {
    const text = name && !info.files.includes(name) ? name + " (missing)" : name;
    const option = element("option", "", text || `Select ${label}`);
    option.value = name;
    menu.append(option);
  }
  menu.value = node.params.engine || "";
  menu.addEventListener("change", () => {
    const before = snapshot();
    node.params.engine = menu.value;
    recordChange(before);
    redraw();
  });
  field.append(menu);
  panel.append(field, button("Refresh list", async () => {
    try {
      await refreshBackend();
      if (kind === "load_upscale_model") redraw();
      else if (selected === node.id) showProperties();
      const error = modelInfo(kind).error;
      if (error) notice(error, true);
    } catch (error) {
      notice(error.message, true);
    }
  }));
}
