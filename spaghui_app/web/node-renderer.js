"use strict";

function nodeActivation(node) {
  const active = !nodeMode(node);
  const inGroup = nodeInBypassedGroup(node);
  const label = inGroup ? "Controlled by the group" : active ? "Disable node" : "Enable node";
  const control = eyeButton(active, label, () => changeNodeModes([node], active ? "bypass" : null), "node-activation");
  control.disabled = inGroup || missingNode(node);
  return control;
}

function summary(node) {
  const def = definitions[node.type];
  if (def.editor === "asset") {
    if (node.params.asset === null) return "No image";
    return node.params.asset && node.params.asset !== "demo" ? node.params.label ?? "Imported image" : "Sample image";
  }
  if (def.models) return node.params.engine || `Select ${def.models.label}`;
  return "";
}

function seedActions(node) {
  const controls = element("div", "node-local-actions");
  const setSeed = value => {
    const before = snapshot();
    Object.assign(node.params, { seed: value, seed_mode: "fixed" });
    invalidateDownstream([node.id]);
    recordChange(before);
    redraw();
  };
  const random = button("Randomize once", () => {
    const [low, high] = crypto.getRandomValues(new Uint32Array(2));
    setSeed((high & 0x1fffff) * 2 ** 32 + low);
  });
  const last = activeTab.lastSeeds.get(qualifyNode(node.id));
  const reuse = button("Use last queued seed", () => setSeed(last));
  reuse.disabled = last === undefined;
  if (last !== undefined) reuse.title = String(last);
  controls.append(random, reuse);
  return controls;
}

function displayValue(value) {
  return typeof value === "string" ? value : JSON.stringify(value, null, 2);
}

function renderInlineDisplay(node) {
  const result = activeTab.previews.get(qualifyNode(node.id));
  const panel = element("div", "asset-panel");
  const field = element("textarea", "inline-display");
  field.readOnly = true;
  field.rows = 4;
  field.setAttribute("aria-label", "Node result");
  field.placeholder = result ? "Empty value" : "Run the workflow to show the result.";
  if (result) field.value = displayValue(result.value);
  panel.append(field);
  if (result?.size) panel.append(element("div", "asset-filename", result.size));
  return panel;
}

function renderGraph() {
  viewportResize.disconnect();
  renderGroups();
  for (const panel of nodesLayer.querySelectorAll(".node-extension")) {
    for (const dispose of nodeWebDisposers.get(panel) ?? []) dispose();
    nodeWebDisposers.delete(panel);
  }
  nodesLayer.replaceChildren();
  for (const node of nodes) {
    if (clusterPorts.has(node.type)) continue;
    const def = nodeDefinition(node);
    const mode = nodeMode(node);
    const card = element("article", selection.has(node.id) ? "node selected" : "node");
    card.dataset.id = node.id;
    card.dataset.category = def.category;
    if (mode) card.dataset.mode = mode;
    if (def.editor) card.dataset.editor = def.editor;
    if (def.missing) card.dataset.missing = "true";
    setBoxPosition(card, node.x, node.y);
    card.classList.toggle("collapsed", Boolean(node.collapsed));
    if (!node.collapsed) setNodeSize(card, node);
    const title = element("div", "node-title");
    const fold = button(node.collapsed ? "›" : "⌄", () => {
      const before = snapshot();
      node.collapsed = !node.collapsed;
      recordChange(before);
      renderGraph();
      nodesLayer.querySelector(`[data-id="${CSS.escape(node.id)}"] .node-fold`)?.focus();
    }, "node-fold");
    fold.setAttribute("aria-label", node.collapsed ? "Expand node" : "Collapse node");
    fold.setAttribute("aria-expanded", String(!node.collapsed));
    const caption = element("span", "node-caption", def.missing ? `${def.name} · Node missing` : def.name);
    title.append(fold, nodeActivation(node), caption);
    if (def.modelLoader) {
      const local = node.type === "tensorrt";
      title.append(iconButton(local ? "Choose TensorRT engine folder" : "Get models…",
        local ? "M3 6h7l2 2h9v12H3Z" : "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5", () => {
          if (local) {
            select(node.id);
            setPropertiesOpen(true, false);
            notice("Choose a local TensorRT engine built for your hardware in Properties.");
          } else {
            getModelsFor(node);
          }
        }, "node-cluster-open node-get-models"));
    }
    if (def.editor === "preview") title.append(renderPreviewExport(node));
    caption.title = "Double-click to rename the node";
    caption.tabIndex = 0;
    title.addEventListener("dblclick", event => {
      if (event.target.closest("button, input")) return;
      event.stopPropagation();
      beginNodeRename(node, caption);
    });
    caption.addEventListener("keydown", event => {
      if (event.key === "F2") beginNodeRename(node, caption);
    });
    if (node.type === "cluster") {
      const open = () => openCanvas([...activeTab.path, node.id]);
      title.append(iconButton("Open cluster", "M3 8V5h18v14H3v-3m0-4h10m-4-4 4 4-4 4", open, "node-cluster-open"));
      card.addEventListener("dblclick", event => {
        if (!event.target.closest("button, input, select, textarea")) open();
      });
    }
    title.title = def.description || def.name;
    const moveNode = event => {
      if (event.button !== 0 || event.target.closest("button, input, select, textarea, a, canvas")) return;
      if (selection.has(node.id)) selectNodes(selection, node.id);
      else select(node.id);
      const items = nodes.filter(other => selection.has(other.id) && !clusterPorts.has(other.type))
        .map(other => [other, nodeCard(other.id)]);
      const kind = event.altKey ? "duplicate" : "move";
      startDrag(event, { kind, items, primary: node.id, waitForMovement: true });
    };
    title.addEventListener("pointerdown", moveNode);
    card.addEventListener("pointerdown", event => {
      if (event.altKey && !title.contains(event.target)) moveNode(event);
    });
    card.addEventListener("contextmenu", event => openNodeContextMenu(event, node, caption));
    if (node.collapsed) {
      card.append(title);
      nodesLayer.append(card);
      continue;
    }
    const body = element("div", "node-body");
    if (def.missing) body.append(element("p", "manager-missing-hint", def.description));
    const extension = renderNodeWeb(node, def);
    for (const [key, name] of def.ports) {
      if (def.missing || extension?.replaceFields || !Object.hasOwn(def.fields, key)) body.append(renderPort(node, key, name));
    }
    if (def.editor === "checkpoint") {
      const picker = renderCheckpointPicker(node);
      fieldExposureMenu(picker, node, "path", def.fields.path.label);
      body.append(picker);
    }
    if (def.editor === "color-picker") body.append(renderColorPicker(node));
    else if (!extension?.replaceFields) renderFields(node, body);
    if (extension) body.append(extension.panel);
    if (def.editor === "note") {
      const notePreview = element("div", "note-preview");
      renderNotePreview(notePreview, node);
      body.append(notePreview);
    }
    if (def.editor === "asset") body.append(renderAsset(node));
    if (def.editor === "preview") body.append(renderInlinePreview(node));
    if (def.editor === "load-audio") body.append(renderAudioPlayer(node, true));
    if (def.editor === "listen-audio") body.append(renderAudioPlayer(node));
    if (node.type === "auto_cached_preview") body.append(renderPreviewCacheActions(node));
    if (def.editor === "seed") body.append(seedActions(node));
    if (def.editor === "image-compare") body.append(renderImageComparison(node));
    if (def.editor === "curves-pro") body.append(renderCurvesEditor(node));
    if (def.editor === "display") body.append(renderInlineDisplay(node));
    if (def.editor === "directory") {
      const actions = element("div", "node-local-actions");
      actions.append(button("Browse…", () => browseDirectory(node)));
      body.append(actions);
    }
    if (node.type === "load_upscale_model") {
      const controls = element("div", "upscale-loader");
      renderModelControls(controls, node, def);
      body.append(controls);
    } else if (def.models) body.append(element("div", "node-summary", summary(node)));
    const outputs = outputPorts(def);
    const port = Object.keys(def.outputTypes)[0];
    if (outputs.length) {
      const group = element("div", "node-outputs");
      for (const [key, name] of outputs) group.append(renderPort(node, key, name, true));
      body.append(group);
    } else if (port) {
      const group = element("div", "node-outputs");
      const actions = element("div", "node-footer-actions");
      actions.append(previewButton(node, port));
      group.append(actions);
      body.append(group);
    }
    card.addEventListener("click", event => {
      if (!event.altKey && !event.ctrlKey && !event.target.closest(".node-title, button, input, select, textarea")) select(node.id);
    });
    card.append(title, body);
    card.append(renderResizeHandle(node, card));
    nodesLayer.append(card);
  }
  renderClusterRails();
  updateAlignment();
  drawWires();
}

function redraw() {
  renderGraph();
  renderClusterPath();
  showProperties();
}
