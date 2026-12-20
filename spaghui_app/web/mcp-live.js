"use strict";

// Live access follows the server MCP setting. Each editor connection has its own ID.
const mcpLive = (() => {
  const indicator = document.getElementById("mcp-toolbar-state");
  const action = document.getElementById("mcp-live-action");
  const undo = document.getElementById("mcp-live-undo");
  const eventLabel = document.getElementById("mcp-live-event");
  const versions = new WeakMap(), edits = new WeakMap();
  let current = null, reconnect = null;

  function info(tab) {
    // A queued job may update a parameter without pushing an undo entry.
    const graph = JSON.stringify(workflow(tab));
    const active = tab === activeTab;
    const counter = active ? revision : tab.revision;
    let version = versions.get(tab);
    if (!version || version.graph !== graph || version.counter !== counter) {
      version = { graph, counter, token: crypto.randomUUID() };
      versions.set(tab, version);
    }
    return { tab_id: tab.clipboardId, label: tab.label, active, dirty: tab.snapshot !== graph,
      name: tab.saved?.name ?? null, folder: tab.saved?.folder ?? null,
      revision: version.token, cluster_path: tab.path.join("/"),
      selected: [...(active ? selection : tab.selection)].map(id => qualifyNode(id, tab.path)) };
  }

  function canUndo(tab) {
    const last = edits.get(tab);
    return last && last.entry === tab.undo.at(-1) && last.token === info(tab).revision;
  }

  function activity(text, error = false) {
    eventLabel.hidden = !current;
    eventLabel.textContent = eventLabel.title = text;
    eventLabel.classList.toggle("error", error);
    action.textContent = text;
  }

  function show(text) {
    activity(text);
    undo.hidden = !canUndo(activeTab);
    notice("MCP · " + text);
  }

  // Some node editors focus a field on hover to capture wheel scrolling.
  // Protect actual input until commit or blur, without retaining its contents.
  const editing = new WeakSet();
  function trackInput(event) {
    const field = event.target;
    if (field instanceof HTMLElement && field.closest("#board, #properties") &&
        (field.matches("input, textarea, select") || field.isContentEditable)) {
      editing.add(field);
    }
  }
  document.addEventListener("input", trackInput, true);
  document.addEventListener("compositionstart", trackInput, true);
  document.addEventListener("change", event => editing.delete(event.target), true);
  document.addEventListener("focusout", event => editing.delete(event.target), true);

  function ready(action) {
    const dialog = document.querySelector("dialog[open]:modal");
    if (dialog?.id === "model-manager") {
      throw new Error("Close the Model Manager in SpaghUI before continuing. Check the missing models.");
    }
    if (dialog) {
      const title = dialog.getAttribute("aria-label") || dialog.querySelector("h1, h2")?.textContent ||
        dialog.id || "SpaghUI";
      throw new Error("Close the open dialog in SpaghUI (" + title.trim().slice(0, 100) + ").");
    }
    if (drag) throw new Error("Release the pointer to finish dragging on the SpaghUI canvas.");
    if (wireDrag) throw new Error("Release the cable being dragged in SpaghUI.");
    // Native tab navigation discards a selected output port without changing any links.
    if (!["new_tab", "select_tab", "open_workflow", "focus_node"].includes(action)) {
      if (pending) throw new Error("An output port is selected. Click the empty canvas to cancel the pending connection.");
      // Until an import commits, the revision still describes the previous file.
      // Running would use that file and restoring history would detach the upload.
      for (const { node } of graphNodes(activeTab.root)) {
        if (assetUploads.has(node) || fileUploads.get(node)?.size) {
          throw new Error("Media import in progress. Wait for it to finish, then inspect the tab again.");
        }
      }
    }
    if (editing.has(document.activeElement)) {
      throw new Error("A field is being edited. Click the empty SpaghUI canvas to finish the edit.");
    }
  }

  async function revert(tab, guard = () => {}) {
    const check = () => {
      guard();
      if (activeTab !== tab) throw new Error("Active tab changed.");
      ready();
      if ([...queuedJobs.values()].some(job => job.tab === tab)) throw new Error("Wait for this tab's jobs to finish.");
      if (!canUndo(tab)) throw new Error("The latest change is not a reversible MCP edit.");
    };
    check();
    await applyHistory(true, check);
    edits.delete(tab);
    show("Edit undone in " + tab.label);
    return info(tab);
  }

  function ports(def, node = null) {
    return {
      input_ports: (def.ports ?? []).map(([key, label]) => ({ key, label,
        types: node ? inputTypes(node, key) : def.acceptedPortTypes?.[key] ?? [portType(def, key, false)],
        optional: Boolean(def.optionalPorts?.includes(key)) })),
      outputs: outputPorts(def).map(([key, label]) => ({ key, label,
        type: node ? outputType(node, key) : portType(def, key, true) }))
    };
  }

  function page(items, { offset = 0, limit = 100 }) {
    if (!Number.isInteger(offset) || offset < 0 || !Number.isInteger(limit) || limit < 1 || limit > 100) {
      throw new Error("Use offset >= 0 and a limit of 1 to 100.");
    }
    return items.slice(offset, offset + limit);
  }

  async function describe(cmd) {
    const type = cmd.type;
    if (typeof type !== "string" || !Object.hasOwn(definitions, type)) throw new Error("Unknown node type.");
    const def = definitions[type];
    const fields = Object.fromEntries(Object.entries(def.fields ?? {}).filter(
      ([key, spec]) => mcpCanSet(spec, key, def, { type })).map(([key, spec]) => [key, {
        kind: spec.kind ?? "number", label: spec.label, default: spec.default, options: spec.options,
        minimum: spec.minimum, maximum: spec.maximum, step: spec.step, optional: spec.optional,
        maximumLength: spec.maximumLength
      }]));
    const result = { type, name: def.name, ...ports(def), fields };
    const field = def.editor === "checkpoint" ? "path" : def.models ? "engine" :
      type === "ultimate_sd_upscale" ? "upscale_model" : null;
    if (field) {
      const models = await mcpCheckpointFiles(type);
      Object.assign(result, { model_field: field, models: page(models, cmd), total_models: models.length });
    }
    return result;
  }

  function inspect(tab, cmd) {
    const path = cmd.cluster_path ? cmd.cluster_path.split("/") : [];
    const scope = graphAt(workflow(tab), path);
    if (!scope) throw new Error("Cluster not found.");
    const items = [...graphNodes(scope, path)].filter(item => !cmd.node_id || item.id === cmd.node_id);
    if (cmd.node_id && !items.length) throw new Error("Node not found.");
    const rows = page(items, cmd).map(({ node, id, path, frames }) => {
      const def = nodeDefinition(node);
      const inputs = {};
      for (const [key, link] of Object.entries(node.inputs)) {
        const source = connection(link);
        if (source && mcpSafeKey(key)) inputs[key] = { node: qualifyNode(source.node, path), port: source.port };
      }
      const params = {}, omitted = [];
      const values = node.type === "cluster" ? { ...node.values, ...publicNodeParams(node) } : publicNodeParams(node);
      for (const [key, value] of Object.entries(values)) {
        const model = (key === "engine" && def.models) || (def.editor === "checkpoint" && key === "path") ||
          (node.type === "ultimate_sd_upscale" && key === "upscale_model");
        const spec = node.type === "cluster" && key === "title" ? definitions.cluster.fields.title : def.fields?.[key];
        if (missingNode(node) || (!model && !mcpCanSet(spec, key, def, node)) ||
            (model && value && !mcpRelativeModel(value)) ||
            (value !== null && !["string", "number", "boolean"].includes(typeof value)) ||
            (typeof value === "string" && value.length > 65536)) {
          omitted.push(key);
        } else params[key] = value;
      }
      const extra = {};
      if (!missingNode(node)) {
        try {
          if (node.type === "creaprompt_dynamic") extra.creaprompt = mcpCrea.summary(node);
          if (node.type === "h3_extender" || mcpExtender.isFinal(node)) {
            extra.extender = mcpExtender.summary(node);
            if (!extra.extender.final_decode) extra.clip_count = extra.extender.clip_count;
          }
        } catch (error) { extra.editor_warning = error.message; }
      }
      return { ...extra, id, type: node.type, name: def.name, cluster_path: path.join("/"),
        x: node.x, y: node.y, mode: nodeMode(node, frames) || "normal",
        params, omitted, inputs, ...ports(def, node) };
    });
    return { ...info(tab), total: items.length, nodes: rows };
  }

  function reveal(id, center = false) {
    const card = nodeCard(id);
    if (!card || clusterPorts.has(nodeById(id)?.type)) {
      if (center) fit();
      return;
    }
    const bounds = nodeBounds(nodeById(id));
    const box = card.getBoundingClientRect(), canvas = board.getBoundingClientRect();
    if (center || box.right < canvas.left || box.left > canvas.right ||
        box.bottom < canvas.top || box.top > canvas.bottom) {
      if (center) view.scale = Math.max(.2, Math.min(1, (board.clientWidth - 40) / bounds.width,
        (board.clientHeight - 40) / bounds.height));
      view.x = board.clientWidth / 2 - (bounds.x + bounds.width / 2) * view.scale;
      view.y = board.clientHeight / 2 - (bounds.y + bounds.height / 2) * view.scale;
      setTransform();
    }
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      card.animate([{ boxShadow: "0 0 0 5px #84efd5" }, { boxShadow: "0 0 0 10px transparent" }], 1100);
    }
  }

  async function execute(cmd, guard) {
    guard();
    if (!activeTab) throw new Error("The editor is still starting.");
    if (cmd.action === "list_tabs") {
      activity("Read open tabs");
      return { active_tab_id: activeTab.clipboardId, tabs: tabs.map(info) };
    }
    if (cmd.action === "describe_node") return describe(cmd);
    const tab = cmd.tab_id == null ? activeTab : tabs.find(item => item.clipboardId === cmd.tab_id);
    if (!tab) throw new Error("Tab not found. List tabs again.");
    if (cmd.action === "inspect_tab") {
      activity("Inspected " + tab.label);
      return inspect(tab, cmd);
    }
    const target = () => {
      const item = [...graphNodes(workflow(tab))].find(it => it.id === cmd.node_id);
      if (!item || missingNode(item.node)) throw new Error("Node not found or pack unavailable.");
      return item;
    };
    if (cmd.action === "inspect_creaprompt" || cmd.action === "inspect_extender") {
      const { node, id } = target();
      const result = cmd.action === "inspect_creaprompt" ? await mcpCrea.inspect(node, cmd, page, tab) :
        mcpExtender.inspect(node, cmd, page);
      guard();
      if (!tabs.includes(tab) || target().node !== node) throw new Error("Node changed. Inspect again.");
      activity("Inspected " + nodeDefinition(node).name);
      return { ...info(tab), node_id: id, ...result };
    }
    const check = () => { guard(); ready(cmd.action); };
    check();
    switch (cmd.action) {
      case "new_tab": {
        const label = cmd.label?.trim();
        if (label?.length > 100) throw new Error("Choose a shorter tab name.");
        addTab(label || undefined);
        show("Created " + activeTab.label);
        return info(activeTab);
      }
      case "open_workflow": {
        if (!cmd.name?.trim()) throw new Error("Missing workflow name.");
        await openSavedWorkflow(cmd.name, cmd.folder ?? "", false, () => {
          check();
          if (tab !== activeTab) throw new Error("Active tab changed. List tabs again.");
        });
        show("Opened " + activeTab.label);
        return info(activeTab);
      }
      case "select_tab":
        switchTab(tab);
        show("Selected " + tab.label);
        return info(tab);
      case "focus_node": {
        const item = [...graphNodes(workflow(tab))].find(item => item.id === cmd.node_id);
        if (!item) throw new Error("Node not found.");
        switchTab(tab);
        openCanvas(item.path, item.node.id);
        reveal(item.node.id, true);
        show("Focused " + nodeDefinition(item.node).name);
        return info(tab);
      }
    }
    if (tab !== activeTab || !cmd.tab_id) throw new Error("Select the target tab first.");
    if (cmd.revision !== info(tab).revision) throw new Error("Stale revision. Inspect the tab again.");
    if (cmd.action === "run_tab") {
      if (cmd.output != null && !cmd.target_node) throw new Error("Specify a target node for this output.");
      const job = await render(cmd.target_node ?? null, false, cmd.output ?? undefined, {}, current);
      if (current) activity("Queued " + tab.label + " · " + job.id.slice(0, 8));
      undo.hidden = !canUndo(activeTab);
      return { ...job, tab_id: cmd.tab_id };
    }
    const checkEdit = () => {
      check();
      if (tab !== activeTab || cmd.revision !== info(tab).revision) throw new Error("Stale revision. Inspect the tab again.");
      if ([...queuedJobs.values()].some(job => job.tab === tab)) {
        throw new Error("Wait for this tab's queued jobs to finish before editing.");
      }
    };
    checkEdit();
    if (cmd.action === "undo_edit") return revert(tab, checkEdit);
    if (cmd.action === "manage_creaprompt_preset") {
      const { node, id } = target();
      const result = await mcpCrea.manage(node, cmd, checkEdit);
      activity("CreaPrompt preset · " + cmd.operation + " · " + cmd.name);
      return { ...info(tab), node_id: id, ...result };
    }
    const project = cmd.action === "new_extender_project";
    const mode = cmd.action === "set_extender_mode";
    let operations = cmd.operations, path = cmd.cluster_path ?? "";
    if (mode || project) {
      const item = target();
      path = item.path.join("/");
      if (mode && !mcpExtender.isFinal(item.node)) {
        const result = await mcpModes.set(item, cmd, checkEdit);
        reveal(item.node.id);
        show("Extender · " + cmd.setting + " = " + cmd.value);
        return { ...info(tab), node_id: item.id, ...result, ...mcpExtender.summary(item.node) };
      }
      if (mode && (!mcpExtender.finalKeys.includes(cmd.setting) || typeof cmd.value !== "boolean" ||
          cmd.clip_number != null)) throw new Error("Select a Final Decode switch and a boolean value.");
      operations = project ? [] : [{ op: "set", id: item.id, params: { [cmd.setting]: cmd.value } }];
    } else if (cmd.action !== "edit_tab") throw new Error("Unknown MCP action.");
    const result = await mcpEditGraph(operations, path, checkEdit, project ? cmd : null);
    if (project) {
      edits.delete(tab);
      window.dispatchEvent(new CustomEvent("h3-extender-new-project", { detail: { owner_id: cmd.node_id } }));
      reveal(target().node.id);
      show("New Extender project · " + result.details[0].clip_count + " clip(s)");
      return { ...info(tab), node_id: cmd.node_id, changed: true, ...result.details[0] };
    }
    if (mode) Object.assign(result, { node_id: cmd.node_id, ...mcpExtender.summary(target().node) });
    const updated = info(tab);
    if (result.changed) {
      edits.set(tab, { token: updated.revision, entry: tab.undo.at(-1) });
      if (selected) reveal(selected);
      const last = operations.at(-1);
      const number = last.op === "clip_prompts" ? Number(Object.keys(last.prompts).at(-1)) :
        last.op === "extender_clip" ? result.details.at(-1)?.clip_number : null;
      if (number && selected) mcpExtender.revealClip(tab, selected, number);
      const names = [...new Set(operations.map(op => op.op))];
      const name = selectedNode() ? nodeDefinition(selectedNode()).name : tab.label;
      show("Edited " + name + " · " + names.join(", "));
    }
    return { ...updated, ...result };
  }

  async function post(route, data, keepalive = false) {
    const response = await fetch("/api/mcp/editor/" + route, {
      method: "POST", headers: { "Content-Type": "application/json", "X-SpaghUI-Editor": "1" },
      body: JSON.stringify(data), keepalive, signal: AbortSignal.timeout(10000)
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error ?? "Live connection failed.");
    return body;
  }

  async function poll(editor_id, refresh) {
    while (current === editor_id) {
      try {
        const { command_id, command, expires_at, closed } = await post("poll", {
          editor_id, focused: document.hasFocus(), visible: !document.hidden, title: activeTab?.label ?? ""
        });
        if (closed && current === editor_id) {
          stop();
          refresh();
          return;
        }
        if (!command_id || current !== editor_id) continue;
        const guard = () => {
          if (current !== editor_id || Date.now() >= expires_at) throw new Error("Live command expired.");
        };
        let reply;
        try {
          const result = await execute(command, guard);
          reply = { editor_id, command_id, result: { ...result, editor_id } };
          if (new Blob([JSON.stringify(reply)]).size > 4 * 1024 * 1024) {
            throw new Error("Response too large. Inspect fewer nodes or models.");
          }
        } catch (error) {
          reply = { editor_id, command_id, error: error.message || "Editor rejected the request." };
          if (current === editor_id) activity(reply.error, true);
        }
        if (current === editor_id) await post("reply", reply);
      } catch (error) {
        if (current !== editor_id) break;
        stop();
        indicator.textContent = "…";
        action.textContent = "Reconnecting to SpaghUI…";
        // Recheck the server setting before reconnecting. Never replay a command.
        reconnect = setTimeout(refresh, 2500);
      }
    }
  }

  function display() {
    document.getElementById("mcp-toggle").dataset.live = String(Boolean(current));
    if (current) indicator.textContent = "Live";
    else if (indicator.textContent === "Live") indicator.textContent = "Off";
    undo.hidden = !activeTab || !canUndo(activeTab);
  }

  function stop() {
    const editor_id = current;
    current = null;
    clearTimeout(reconnect);
    eventLabel.hidden = true;
    action.textContent = "";
    display();
    if (editor_id) {
      post("poll", { editor_id, closed: true }, true).catch(() => {});
    }
  }

  undo.addEventListener("click", async () => {
    try { await revert(activeTab); }
    catch (error) { notice(error.message, true); }
  });
  window.addEventListener("pagehide", stop);
  return {
    sync(enabled, refresh) {
      if (!enabled) return stop();
      clearTimeout(reconnect);
      if (!current) {
        current = crypto.randomUUID();
        activity("Live editor connected");
        poll(current, refresh);
      }
      display();
    },
    job(run, state, step) {
      if (current === run.live) {
        activity([run.tab.label, state, step].filter(Boolean).join(" · "), ["failed", "error"].includes(state));
      }
    }
  };
})();
