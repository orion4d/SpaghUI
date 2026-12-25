"use strict";

const fileUploads = new WeakMap();

function visibleNodeFields(node, def) {
  if (customFieldEditors.has(def.editor)) return [];
  const hidden = new Set(nodeWeb.get(node.type)?.hiddenFields ?? []);
  let fields = Object.entries(def.fields).filter(([key, spec]) => !spec.hidden && !hidden.has(key));
  if (def.editor === "primitive") {
    fields = fields.filter(([key]) => key === "mode" || key === node.params.mode);
  }
  if (def.editor === "math-expression") {
    const variables = new Set(String(node.params.expression).match(/\b[a-z]\b/g));
    fields = fields.filter(([key]) => key.length > 1 || "abc".includes(key) || variables.has(key) ||
      node.params[key] != null || node.inputs[key]);
  }
  return fields;
}

function renderFields(host, body) {
  const hostDef = nodeDefinition(host);
  if (hostDef.missing) return;
  if (hostDef.editor === "dynamic-splitter") {
    body.append(renderSplitterControls(host));
    return;
  }
  if (hostDef.editor === "lora-stack") {
    body.append(renderLoraStack(host));
    return;
  }
  const fields = visibleNodeFields(host, hostDef)
    .filter(([key]) => hostDef.editor !== "checkpoint" || key !== "path")
    .map(([key, spec]) => ({ target: host, key, spec, label: spec.label }));
  if (host.type === "cluster") fields.push(...[...exposedClusterFields(host)].filter(field => !missingNode(field.target)));
  if (!fields.length) return;
  const labels = new Map();
  for (const { label } of fields) labels.set(label, (labels.get(label) ?? 0) + 1);
  const controls = element("div", "node-fields");
  for (const { target: node, key, spec, label: caption, alias, graph, checkpoint } of fields) {
    const def = node === host ? hostDef : nodeDefinition(node);
    const params = node.type === "cluster" ? node.values : node.params;
    const label = alias && !checkpoint && labels.get(caption) > 1 ? def.name + " · " + caption : caption;
    const { kind = "number", default: fallback, minimum, maximum, step, options } = spec;
    const row = element("div", "node-field");
    const imageBatch = def.editor === "image-batch";
    const batchFolder = imageBatch && key === "path" && !alias;
    if (batchFolder) row.classList.add("image-batch-folder");
    if (alias) {
      row.classList.add("exposed-field");
      row.dataset.field = alias;
    }
    if (alias || (host.type !== "cluster" && canExposeField(node, key, spec))) {
      fieldExposureMenu(row, host, alias ?? key, label);
    }
    if (checkpoint) {
      row.append(renderCheckpointPicker(node, host, label));
      controls.append(row);
      continue;
    }
    const field = element(kind === "file" ? "div" : "label", "field-control");
    field.append(element("span", "", label));
    const value = () => Object.hasOwn(params, key) ? params[key] : fallback;
    if (kind === "file") {
      const tab = activeTab;
      const audio = def.editor === "load-audio";
      const picker = element("input");
      picker.type = "file";
      picker.accept = spec.accept ?? "";
      picker.hidden = true;
      const types = picker.accept.toLowerCase().split(",").map(type => type.trim());
      const video = !audio && types.every(type =>
        ["video/*", ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"].includes(type));
      const restricted = video && !types.includes("video/*");
      const nativeUrl = audio ? "/api/audio/pick" : video ? "/api/video/pick" : null;
      const caption = node.params[`${key}_label`] || (nativeUrl ? "Browse…" : "Choose…");
      const open = button(caption, () => nativeUrl ? importFile() : picker.click(), "file-select");
      open.title = caption;
      open.setAttribute("aria-label", `${label} · ${caption}`);
      const upload = nativeUrl && iconButton("Upload from browser", "M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5",
        () => picker.click(), "media-upload");
      function setBusy(busy) {
        open.disabled = busy || Boolean(node.inputs[key]);
        if (upload) upload.disabled = open.disabled;
      }
      async function importFile(file) {
        if (node.inputs[key] || !tabHasNode(tab, node)) return;
        const pending = fileUploads.get(node) ?? new Map();
        fileUploads.set(node, pending);
        if (pending.has(key)) return;
        const controls = new Map([[open, setBusy]]);
        pending.set(key, controls);
        const current = () => tabHasNode(tab, node) && !node.inputs[key];
        setBusy(true);
        try {
          if (restricted && file && !types.some(ext => file.name.toLowerCase().endsWith(ext))) {
            throw new Error(`Choose a video file with one of these extensions: ${types.join(", ")}.`);
          }
          const headers = restricted ? {"X-Video-Extensions": types.join(",")} : {};
          const response = file ? await request(audio ? "/api/audio" : "/api/files", {
            method: "POST", headers: {
              "Content-Type": "application/octet-stream", "X-File-Name": encodeURIComponent(file.name)
            }, body: file
          }) : await request(nativeUrl, {method: "POST", headers});
          const { key: uploaded, label = file?.name } = await response.json();
          if (!uploaded || !current()) return;
          const before = snapshot(tab);
          node.params[key] = uploaded;
          node.params[`${key}_label`] = label;
          if ((alias || audio) && tab === activeTab && nodeById(host.id) === host) invalidateDownstream([host.id]);
          recordChange(before, tab);
          if (tab === activeTab) {
            redraw();
            if (alias || audio) updateViewer(tab);
          }
        } catch (error) {
          if (current()) notice(error.message, true);
        } finally {
          pending.delete(key);
          for (const refresh of controls.values()) refresh(false);
        }
      }
      // A graph redraw recreates buttons while the native dialog may still be open.
      const inFlight = fileUploads.get(node)?.get(key);
      if (inFlight) {
        for (const button of inFlight.keys()) if (!button.isConnected) inFlight.delete(button);
        inFlight.set(open, setBusy);
      }
      setBusy(Boolean(inFlight));
      picker.addEventListener("change", () => {
        const file = picker.files[0];
        picker.value = "";
        if (file) importFile(file);
      });
      if (upload) {
        field.classList.add("media-file");
        const actions = element("div", "media-file-actions");
        actions.append(open, upload);
        field.append(actions, picker);
      } else {
        field.append(open, picker);
      }
      if (!alias && def.ports.some(([port]) => key === port)) row.append(renderPin(node, key, label, false));
      row.append(field);
      controls.append(row);
      continue;
    }
    let input;
    let read;
    let reset;
    if (kind === "select") {
      input = element("select");
      for (const [, title] of options) input.append(element("option", "", title));
      reset = () => { input.selectedIndex = options.findIndex(([option]) => Object.is(option, value())); };
      read = () => options[input.selectedIndex][0];
    } else if (kind === "boolean") {
      input = element("input");
      input.type = "checkbox";
      reset = () => { input.checked = Boolean(value()); };
      read = () => input.checked;
    } else if (kind === "number") {
      input = element("input");
      const optional = spec.optional ?? (def.optionalPorts ?? []).includes(key);
      Object.assign(input, { type: "number", min: minimum ?? "", max: maximum ?? "", step: step ?? "any",
        required: !optional });
      reset = () => { input.value = value() ?? ""; };
      read = () => input.value === "" ? null : input.valueAsNumber;
    } else {
      input = element(!spec.password &&
        (spec.multiline || (kind === "text" && String(value()).includes("\n"))) ? "textarea" : "input");
      if (spec.password) { input.type = "password"; input.autocomplete = "new-password"; }
      if (input.tagName === "TEXTAREA") {
        const largeEditor = ["text", "note"].includes(def.editor);
        input.rows = largeEditor ? 6 : 2;
        if (largeEditor) row.classList.add("large-editor");
      }
      if (Number.isInteger(spec.minimumLength)) input.minLength = spec.minimumLength;
      if (Number.isInteger(spec.maximumLength)) input.maxLength = spec.maximumLength;
      if (spec.minimumLength > 0 && !spec.optional) input.required = true;
      if (kind === "color") {
        input.pattern = "#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?";
        input.required = true;
        input.title = "Color in #RRGGBB or #RRGGBBAA format";
      }
      reset = () => { input.value = (kind === "color" ? colorHex(value()) : value()) ?? ""; };
      read = () => input.value;
    }
    reset();
    input.dataset.param = alias ?? key;
    const inactiveRatio = def.editor === "resolution-calc" && (
      (key === "aspect_ratio" && params.custom_ratio) || (key === "custom_aspect_ratio" && !params.custom_ratio));
    input.disabled = Boolean(node.inputs[key] || inactiveRatio ||
      imageBatch && (key === "image_number" && params.selection !== "single" || key === "path" && node.inputs.directory) ||
      node.type === "random_number" && key === "seed_mode" && node.inputs.seed);
    if (batchFolder) {
      input.spellcheck = false;
      input.title = node.inputs.directory ? "Controlled by the Directory input." : input.value;
    }
    if (alias && node.inputs[key]) input.title = "Controlled by a connection inside the cluster.";
    input.addEventListener("focus", () => select(host.id));
    if (!alias && def.editor === "note" && key === "note") {
      input.addEventListener("input", () => {
        renderNotePreview(body.querySelector(".note-preview"), node, input.value);
        drawWires();
      });
    }
    input.addEventListener("change", () => {
      if (!input.reportValidity()) {
        reset();
        return;
      }
      const before = snapshot();
      const previous = params[key];
      const updated = read();
      if (node.type === "cluster" && updated === null) delete params[key];
      else params[key] = updated;
      if (def.editor === "primitive" && key === "mode") {
        const invalid = (graph?.nodes ?? nodes).some(other => Object.entries(other.inputs).some(([port, reference]) => {
          const from = connection(reference);
          return from.node === node.id && (node.params.mode === "auto" || !compatible(node, from.port, other, port));
        }));
        if (invalid) {
          node.params[key] = previous;
          reset();
          notice("Disconnect incompatible inputs first.", true);
          return;
        }
      }
      if (alias) {
        invalidateDownstream([host.id]);
        updateViewer(activeTab);
      }
      recordChange(before);
      if (imageBatch && (key === "path" || key === "include_subfolders")) {
        if (batchFolder) input.title = input.value;
        updateImageBatchCount(node, nodeCard(host.id)?.querySelector(".image-batch-folder-actions"));
      }
      if ((def.editor === "primitive" && key === "mode") || (def.editor === "math-expression" && key === "expression")
          || (def.editor === "curves-pro" && key === "all_curves_json") ||
          (def.editor === "resolution-calc" && key === "custom_ratio") || (imageBatch && key === "selection")) {
        renderGraph();
      }
      if (!alias && def.editor === "note") {
        renderNotePreview(body.querySelector(".note-preview"), node);
        drawWires();
      }
    });
    if (!alias && def.ports.some(([port]) => key === port)) row.append(renderPin(node, key, label, false));
    field.append(input);
    row.append(field);
    if (batchFolder) row.append(renderImageBatchFolderActions(node));
    controls.append(row);
  }
  body.append(controls);
}
