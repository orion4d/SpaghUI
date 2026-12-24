const managerButton = document.getElementById("custom-nodes-manager-open");
if (managerButton) initializeModelManager();

function initializeModelManager() {
  const css = document.createElement("link");
  css.rel = "stylesheet";
  css.href = "/model-manager.css";
  document.head.append(css);

  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const button = (label, fn, cls) => {
    const node = el("button", label, cls);
    node.type = "button";
    node.addEventListener("click", fn);
    return node;
  };
  const opt = (value, label = value) => {
    const node = el("option", label);
    node.value = value;
    return node;
  };
  const open = button("Models", show);
  open.id = "model-manager-open";
  open.setAttribute("aria-haspopup", "dialog");
  managerButton.after(open);
  const dialog = el("dialog");
  dialog.id = "model-manager";
  dialog.setAttribute("aria-labelledby", "model-manager-title");
  const heading = el("h2", "Model Manager");
  heading.id = "model-manager-title";
  const header = el("header");
  header.append(heading, button("×", () => dialog.close(), "mm-close"));
  const tabs = el("nav");
  tabs.setAttribute("aria-label", "Model manager views");
  const toolbar = el("div", undefined, "mm-toolbar");
  const search = el("input");
  search.type = "search";
  search.placeholder = "Search models or files…";
  search.setAttribute("aria-label", "Search models");
  const category = el("select");
  category.setAttribute("aria-label", "Model category");
  for (const name of ["All", "Image", "Video", "Upscale", "Segmentation"]) category.append(opt(name));
  const destination = el("select");
  destination.setAttribute("aria-label", "Download location");
  destination.append(opt("local", "Download to: Local"), opt("shared", "Download to: Shared"));
  const refresh = button("Refresh", () => { dirty = true; work(load); });
  toolbar.append(search, category, destination, refresh);
  const message = el("div", "", "mm-message");
  message.setAttribute("role", "status");
  // Keep failed submissions visible even if the next file queues successfully.
  const rejected = new Map();
  const failures = el("div", undefined, "mm-failures");
  failures.setAttribute("role", "alert");
  function submissionResult(key, name, error) {
    if (error) rejected.set(key, name + " · " + error);
    else rejected.delete(key);
    failures.replaceChildren();
    for (const [id, text] of rejected) {
      const row = el("div");
      row.append(el("span", text, "mm-warning"), button("Dismiss", () => submissionResult(id)));
      failures.append(row);
    }
  }
  const body = el("section", undefined, "mm-body");
  const footer = el("footer");
  footer.append(el("span", "Downloads continue in the background. Interrupted downloads can be resumed after restart.", "mm-hint"),
    button("Close", () => dialog.close()));
  dialog.append(header, tabs, toolbar, message, failures, body, footer);
  document.body.append(dialog);

  let catalog = null, inventory = null, queue = [], missing = [], tokenSet = false;
  let downloadWarning = "";
  let dispatchingPathsChange = false;
  let activeTab = "catalog", busy = false, polling = false, timer = null, previousComplete = null;
  let workflowCheck = 0, pendingLoad = false, dirty = true, updateManual = null;
  let refreshPending = false;
  let catalogRequest = null, statusRequest = null, revision = 0, snapshotId = "";
  let workflowNotes = [];
  // Bind actions to the actual open graph, never a tab name or a saved path.
  const selectionGraphs = new WeakMap(), downloadsByGraph = new WeakMap();
  const cards = new Map(), activeJobs = new Map();
  // Background polls advance queueState even while the dialog is closed.
  // Only a render can advance the state of the controls actually on screen.
  let renderedQueueState = null;
  const assetUpdates = new Map(), panels = new Map();
  const pendingDownloads = new Map();
  const removedDownloads = new Set();
  let inventoryRequest = 0, installedLimit = 200;
  const pendingCommands = new Map(), commandButtons = new Map();
  const pendingApplies = new Map(), pendingSizes = new Map();
  let clearRequested = false, tokenRevision = 0, updateAuth = null, applyEpoch = 0;
  function cancelApplies() {
    applyEpoch++;
    pendingApplies.clear();
  }
  let loader = null;
  function clearLoader() {
    if (!loader) return;
    loader = null;
    search.value = "";
    missing = null;
    ++workflowCheck;
  }
  dialog.onclose = () => { clearLoader(); cancelApplies(); };
  const jobKey = j => j.folder + "/" + (j.file || "").toLowerCase();
  const runningJob = j => ["queued", "downloading", "pausing", "cancelling"].includes(j.state);
  let openFamilies = new Set(), queueState = "";
  const openGroups = new Map();
  const foldedSelections = new Set();
  const tabButtons = new Map();
  for (const [id, label] of [["catalog", "Catalogue"], ["installed", "Installed"], ["queue", "Downloads"], ["workflow", "Current workflow"], ["manual", "Direct URL"]]) {
    const tab = button(label, () => {
      if (activeTab !== id || loader) { cancelApplies(); installedLimit = 200; }
      clearLoader();
      activeTab = id;
      // A slow library walk must not hide the controls for known transfers.
      if (id === "queue" && busy && catalog) render();
      message.textContent = "";
      work(load);
    });
    tabButtons.set(id, tab);
    tabs.append(tab);
  }
  let searchTimer;
  search.addEventListener("input", () => {
    if (typeof clearTimeout === "function") clearTimeout(searchTimer);
    installedLimit = 200;
    if (activeTab === "installed" && inventory?.files.length > 200) {
      searchTimer = setTimeout(() => { if (activeTab === "installed") render(); }, 120);
    } else render();
  });
  category.addEventListener("change", render);
  destination.addEventListener("change", () => { if (activeTab === "manual") updateManual?.(); else render(); });
  window.addEventListener("spaghui:get-models", event => {
    if (!event.detail?.id || !currentWorkflow()) return;
    cancelApplies();
    ++workflowCheck;
    loader = {id: String(event.detail.id), title: event.detail.title};
    activeTab = "workflow";
    missing = null;
    search.value = "";
    report("");
    show();
  });
  window.addEventListener("spaghui:maskpro-models", event => {
    clearLoader();
    cancelApplies();
    ++workflowCheck;
    activeTab = "catalog";
    category.value = "All";
    search.value = event.detail === "sam31" ? "sam3.1" : "BiRefNet";
    report("");
    show();
  });
  window.addEventListener("spaghui:workflow-opened", workflowOpened);
  window.addEventListener("spaghui:workflow-dropped", workflowOpened);
  function workflowOpened(event) {
    clearLoader();
    cancelApplies();
    foldedSelections.clear();
    const check = ++workflowCheck;
    // Invalidate any previous import before skipping. No catalogue or workflow request.
    const dropped = event.type === "spaghui:workflow-dropped";
    if (dropped && document.getElementById("setting-skip-model-check-on-drop")?.checked) return;
    const graph = currentWorkflow();
    if (!graph) return;
    checkOpenedWorkflow(graph, check, dropped).catch(error => {
      if (check !== workflowCheck || currentWorkflow() !== graph) return;
      const message = "Could not check workflow models: " + (error.message || String(error));
      if (typeof window.notice === "function") window.notice(message, true);
      else console.warn(message);
    });
  }
  window.addEventListener("spaghui:model-paths-changed", () => {
    if (dispatchingPathsChange) return;
    dirty = true;
    revision++;
    if (dialog.open) work(load);
  });
  const fmt = n => !Number.isFinite(n) ? "—" : n >= 1024**3 ? (n / 1024**3).toFixed(2) + " GiB" :
    n >= 1024**2 ? (n / 1024**2).toFixed(1) + " MiB" : (n / 1024).toFixed(1) + " KiB";
  const duration = seconds => !Number.isFinite(seconds) ? "—" :
    seconds >= 60 ? Math.floor(seconds/60) + "m " + Math.floor(seconds%60) + "s" : Math.ceil(seconds) + "s";
  const report = (text, error = false) => {
    message.textContent = text;
    message.classList.toggle("mm-error", error);
  };
  async function api(endpoint, payload) {
    const response = await fetch("/api/model-manager/" + endpoint, payload === undefined ? {} :
      {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
    const failure = "Model manager request failed" +
      (response.status ? " (HTTP " + response.status + (response.statusText ? " " + response.statusText : "") + ")" : "");
    let data;
    try { data = await response.json(); }
    catch {
      throw new Error(response.ok ? "Model manager returned an invalid response. Refresh and retry." : failure);
    }
    if (!response.ok) throw new Error(data?.error || failure);
    return data;
  }
  async function work(fn) {
    if (busy) {
      if (fn === load) pendingLoad = true;
      return;
    }
    busy = true;
    updateAuth?.();
    try { await fn(); }
    catch (error) { report(error.message || String(error), true); }
    finally {
      busy = false;
      updateAuth?.();
      if (clearRequested) await work(clearToken);
      else if (pendingLoad) { pendingLoad = false; await work(load); }
      else submitNext();
    }
  }
  // Serialize confirmed requests, including clicks made while a previous
  // enqueue is awaiting its status response. The server owns the download queue.
  function submitNext() {
    if (busy) return;
    if (clearRequested) { work(clearToken); return; }
    if (pendingApplies.size) {
      work(applySelections);
      return;
    }
    if (pendingSizes.size) {
      work(lookupSize);
      return;
    }
    if (!pendingDownloads.size) return;
    const [key, submit] = pendingDownloads.entries().next().value;
    work(async () => {
      try { await submit(); }
      finally { pendingDownloads.delete(key); }
    });
  }
  // A queue action does not depend on the result of a catalogue scan or
  // enqueue. Keep actions ordered, with one outstanding command per job.
  let sendingCommands = false;
  async function sendCommands() {
    if (sendingCommands) return;
    sendingCommands = true;
    try {
      while (pendingCommands.size) {
        const [id, {action, file, retry}] = pendingCommands.entries().next().value;
        const key = "command:" + id;
        try {
          await api("action", {id, action, ...(action === "resume" ? {retry} : {})});
          submissionResult(key);
        } catch (error) {
          submissionResult(key, file, error.message || String(error));
        }
        try { await updateQueue(true, busy); }
        catch (error) { report(error.message || String(error), true); }
        finally {
          pendingCommands.delete(id);
          const committing = queue.some(job => job.id === id && job.phase === "publishing");
          for (const control of commandButtons.get(id) || []) control.disabled = committing;
          schedule();
        }
      }
    } finally { sendingCommands = false; }
  }
  function show() {
    if (!dialog.open) {
      body.replaceChildren(el("p", "Loading models…", "mm-hint"));
      body.scrollTop = 0;
      // The active graph can also change without any job changing state.
      if (activeTab === "queue") {
        renderedQueueState = null;
        body.replaceChildren(el("p", "Loading downloads…", "mm-hint"));
      }
      dialog.showModal();
    }
    dirty = true;
    work(load);
    schedule();
  }
  async function readCatalog() {
    if (!catalogRequest) {
      const current = revision;
      catalogRequest = api("catalog").then(data => {
        catalog = data;
        dirty = current !== revision;
        return data;
      }).finally(() => { catalogRequest = null; });
    }
    return catalogRequest;
  }
  async function readInventory() {
    const id = ++inventoryRequest;
    const data = await api("installed");
    if (id === inventoryRequest) inventory = data;
  }
  async function load(keepPosition = false) {
    const view = activeTab;
    await updateQueue(false, true);
    if (view !== activeTab) return;
    const generation = revision;
    if (!catalog || dirty && !["installed", "queue"].includes(view)) await readCatalog();
    if (view !== activeTab) return;
    if (view === "installed") await readInventory();
    if (view === "workflow") await refreshWorkflow();
    if (view === activeTab) {
      if (view === "manual" && updateManual) updateManual();
      else if (view !== "queue" || renderedQueueState !== queueState) render(keepPosition);
      else for (const job of queue) cards.get(job.id)?.(job);
      if (generation === revision && (!dirty || !["catalog","workflow"].includes(view))) refreshPending = false;
    }
  }
  function currentWorkflow() {
    try { return typeof window.workflow === "function" ? window.workflow() : null; }
    catch (_) { return null; }
  }
  async function checkOpenedWorkflow(graph, check, dropped) {
    const isCurrent = () => check === workflowCheck && currentWorkflow() === graph;
    // Reuse the catalogue's loader mapping. No hash, download or external lookup.
    const cached = Boolean(catalog);
    const manifest = catalog ?? await readCatalog();
    if (!isCurrent()) return;

    const nodes = collectNodes(graph, manifest);
    if (!nodes.length) {
      if (dialog.open && activeTab === "workflow") { missing = []; workflowNotes = [...nodes.notes]; render(); }
      return;
    }
    const snapshot = JSON.stringify(nodes);
    const result = await api("workflow", {nodes});
    // A previous import or an edited model selection must not open a stale dialog.
    if (!isCurrent() || JSON.stringify(collectNodes(graph, manifest)) !== snapshot) return;
    // A different-sized local variant is present. Keep the warning and loader
    // actions available without interrupting a drop for that reason alone.
    const needsAttention = result.missing.some(item => !dropped || !item.size_mismatch);
    const shouldSkipUpdate = () => !needsAttention && !(dialog.open && activeTab === "workflow");
    if (shouldSkipUpdate()) return;
    if (cached || dirty) await readCatalog();
    if (shouldSkipUpdate()) return;
    if (!isCurrent() || JSON.stringify(collectNodes(graph, manifest)) !== snapshot) return;
    missing = result.missing;
    for (const item of missing) selectionGraphs.set(item, graph);
    workflowNotes = [...(result.notes || []), ...nodes.notes];
    activeTab = "workflow";
    report("");
    if (!dialog.open) dialog.showModal();
    render();
    schedule();
    await updateQueue();
  }
  async function refreshWorkflow(view = "workflow") {
    const graph = currentWorkflow(), check = workflowCheck;
    if (!graph) { missing = null; workflowNotes = []; return; }
    const inspect = loader?.id;
    const nodes = collectNodes(graph, catalog, inspect);
    const result = await api("workflow", {nodes, inspect});
    if (check !== workflowCheck || activeTab !== view) return;
    if (JSON.stringify(nodes) !== JSON.stringify(collectNodes(currentWorkflow(), catalog, inspect))) {
      work(load);
      return;
    }
    missing = result.missing;
    for (const item of missing) selectionGraphs.set(item, graph);
    workflowNotes = [...(result.notes || []), ...nodes.notes];
  }
  function collectNodes(graph, manifest = catalog, target = null) {
    // Limit payload to loader parameters, never upload media or graph contents.
    const all = [];
    // Metadata only, never serialize node contents or computed selections.
    const notes = new Set();
    Object.defineProperty(all, "notes", {value:notes});
    function visit(g, depth = 0, prefix = "") {
      if (depth > 8 || !Array.isArray(g?.nodes)) return;
      const enabled = g.nodes.filter(n => n && n.mode !== "mute" && n.mode !== "bypass" &&
        !(typeof window.isGroupMember === "function" &&
          g.groups?.some(group => group.bypassed === true && window.isGroupMember(group, n))));
      let needed = null;
      // Traverse bypassed nodes as relays without checking their own models.
      // Clusters can have implicit edges, so retain the conservative scan there.
      if (!target && typeof window.nodeDefinition === "function" && !depth &&
          enabled.every(n => !n.graph && !n.params?.graph && n.type !== "cluster")) {
        const defs = enabled.map(n => window.nodeDefinition(n));
        if (defs.some(d => !d || d.missing)) notes.add("Partial check · some node definitions are unavailable.");
        else {
          const todo = enabled.filter((n,i) => defs[i].runTarget || (defs[i].terminal && Object.keys(n.inputs || {}).length))
            .map(node => ({node, port:null}));
          if (todo.length) {
            needed = new Set();
            const byId = new Map(g.nodes.filter(n => n && n.mode !== "mute").map(n => [n.id, n]));
            const active = new Set(enabled);
            const definitions = new Map(enabled.map((n,i) => [n, defs[i]]));
            const ports = new Map();
            function outputType(node, port) {
              if (!definitions.has(node)) definitions.set(node, window.nodeDefinition(node));
              const def = definitions.get(node);
              if (!def || def.missing || def.editor === "primitive") return;
              return def.outputTypes?.[port];
            }
            while (todo.length) {
              const {node, port} = todo.pop();
              let expected;
              if (active.has(node)) {
                if (needed.has(node.id)) continue;
                needed.add(node.id);
              } else {
                // A bypass may feed several outputs of different types.
                if (!ports.has(node)) ports.set(node, new Set());
                if (ports.get(node).has(port)) continue;
                ports.get(node).add(port);
                expected = outputType(node, port);
              }
              for (const edge of Object.values(node.inputs || {})) {
                const source = byId.get(typeof edge === "string" ? edge : edge?.node);
                if (!source) continue;
                const output = typeof edge === "string" ? "out" : edge?.port;
                // Mirror fetch_output. Keep possible fallbacks for dynamic or
                // unknown types and for unavailable inputs of the same type.
                if (expected && expected !== "any") {
                  const type = outputType(source, output);
                  if (type && type !== "any" && type !== expected) continue;
                }
                todo.push({node:source, port:output});
              }
            }
          }
        }
      }
      for (const n of enabled) {
        if (!target && needed && !needed.has(n.id)) continue;
        const params = {};
        const fields = Object.keys(manifest?.workflow_fields?.[n.type] || {});
        if (n.type === "model_only_lora_stack") fields.push("stack");
        for (const key of fields) if (typeof n.params?.[key] === "string") params[key] = n.params[key];
        const id = prefix + n.id;
        if (fields.length && (!target || target === id)) {
          const connected = fields.concat(n.type === "qwen_model_loader" ? ["directory"] : []).filter(k => n.inputs?.[k]);
          all.push({id, type: n.type, params, ...(connected.length ? {connected} : {})});
        }
        if (n.graph) visit(n.graph, depth + 1, id + "/");
        if (n.params?.graph) visit(n.params.graph, depth + 1, id + "/");
      }
    }
    visit(graph);
    return all;
  }
  async function updateQueue(refreshView = true, loading = false) {
    // Serialize status requests so a delayed poll cannot undo a user action.
    while (statusRequest) await statusRequest.catch(() => {});
    const tokenAtRequest = tokenRevision;
    const next = api(snapshotId ? "status?since=" + snapshotId : "status");
    statusRequest = next;
    let status;
    try { status = await next; }
    finally { if (statusRequest === next) statusRequest = null; }
    if (tokenAtRequest === tokenRevision) {
      tokenSet = status.token_set;
      updateAuth?.();
    }
    const previousWarning = downloadWarning;
    downloadWarning = [status.state_error, status.recovery_notice].filter(Boolean).join(" ");
    snapshotId = status.snapshot || "";
    if (status.delta) {
      const current = new Map(status.jobs.map(j => [j.id, j]));
      queue = queue.map(j => current.get(j.id) || j);
    } else queue = status.jobs;
    if (!status.delta) {
      const tracked = downloadsByGraph.get(currentWorkflow());
      if (tracked?.size) {
        const live = new Set(queue.filter(j => j.state !== "cancelled").map(j => j.id));
        for (const id of tracked.keys()) if (!live.has(id)) tracked.delete(id);
      }
    }
    const complete = status.delta ? previousComplete : queue.filter(x => x.state === "complete").map(x => x.id).join(",");
    const changed = previousComplete !== null && previousComplete !== complete;
    previousComplete = complete;
    const affected = new Set(activeJobs.keys());
    const previousReplacements = !status.delta && [...activeJobs.values()].filter(j => j.replace);
    activeJobs.clear();
    for (const j of queue) if (!["complete", "cancelled"].includes(j.state)) activeJobs.set(jobKey(j), j);
    const running = queue.filter(runningJob).length;
    open.textContent = running ? "Models (" + running + ")" : "Models";
    tabButtons.get("queue").textContent = running ? "Downloads (" + running + ")" : "Downloads";
    queueState = downloadWarning + snapshotId + JSON.stringify((snapshotId ? [...activeJobs.values()] : queue)
      .map(j => [j.id, j.state, j.error, j.retry]));
    // A cancelled replacement drops its saved, path-specific size hint.
    if (changed || (previousReplacements && previousReplacements.some(j => activeJobs.get(jobKey(j))?.id !== j.id))) {
      dirty = true;
      revision++;
      refreshPending = true;
    }
    if (changed) {
      // The canvas notification is independent of the current view's HTTP requests.
      notifyModelPathsChanged();
    }
    const refresh = refreshPending && dialog.open && !loading;
    const generation = revision, view = activeTab;
    if (refresh) {
      if (["catalog", "workflow"].includes(view)) await readCatalog();
      if (view === "installed") await readInventory();
      if (view === "workflow" && activeTab === view) await refreshWorkflow();
      if (view !== activeTab || generation !== revision) return running > 0;
    }
    if (refreshView && dialog.open && (!pendingLoad || activeTab === "queue")) {
      if (["catalog", "workflow"].includes(activeTab)) {
        if (refresh || previousWarning !== downloadWarning) render(true);
        else {
          // A single file may occur in multiple expanded selections.
          for (const key of activeJobs.keys()) affected.add(key);
          for (const key of affected) {
            for (const update of assetUpdates.get(key) || []) update(activeJobs.get(key));
          }
        }
      } else if (activeTab === "queue" && renderedQueueState === queueState) {
        for (const job of queue) if (cards.has(job.id)) cards.get(job.id)(job);
      } else if (activeTab === "queue" || refresh && activeTab !== "manual") render();
      if (refresh && (!dirty || !["catalog","workflow"].includes(view))) refreshPending = false;
    }
    return running > 0;
  }
  function schedule() {
    if (timer !== null) {
      if (!queue.some(runningJob) || typeof clearTimeout !== "function") return;
      clearTimeout(timer);
    }
    timer = setTimeout(async () => {
      timer = null;
      if (polling || (busy && activeTab !== "queue")) { schedule(); return; }
      polling = true;
      let running = queue.some(j => ["queued", "downloading", "pausing", "cancelling"].includes(j.state));
      try { running = await updateQueue(true, busy); }
      catch (error) { if (dialog.open) report(error.message, true); }
      finally { polling = false; }
      if (dialog.open || running) schedule();
    }, queue.some(runningJob) ? (dialog.open ? 1000 : 3000) : 5000);
  }
  function render(keepPosition = false) {
    // Capture the actual panels, including search results and toggles whose
    // events have not yet fired, before rebuilding after installation.
    const expanded = new Map();
    const scrollTop = body.scrollTop;
    if (keepPosition === true) {
      for (const [key, panel] of panels) expanded.set(key, panel.open);
    }
    panels.clear();
    assetUpdates.clear();
    for (const [id, tab] of tabButtons) tab.setAttribute("aria-pressed", String(id === activeTab));
    search.hidden = !["catalog", "installed"].includes(activeTab) && !(activeTab === "workflow" && loader);
    category.hidden = activeTab !== "catalog";
    destination.hidden = !["catalog", "manual", "workflow"].includes(activeTab);
    cards.clear();
    commandButtons.clear();
    renderedQueueState = null;
    updateManual = updateAuth = null;
    body.replaceChildren();
    if (!catalog) { body.append(el("p", "Loading catalogue…", "mm-hint")); return; }
    if (downloadWarning) body.append(el("p", downloadWarning, "mm-warning"));
    if (activeTab === "catalog") renderCatalog(expanded);
    else if (activeTab === "installed") renderInstalled();
    else if (activeTab === "queue") {
      renderQueue();
      renderedQueueState = queueState;
    } else if (activeTab === "workflow") renderWorkflow(expanded);
    else renderManual();
    if (keepPosition === true) body.scrollTop = scrollTop;
  }
  const normalize = text => text.toLowerCase().replace(/[._\/+-]+/g, " ").trim().replace(/\s+/g, " ");
  function matcher() {
    const raw = search.value.toLowerCase().trim();
    if (!raw) return () => true;
    if (raw.startsWith("depth_anything/") && raw.endsWith("/")) return text => text.toLowerCase().includes(raw);
    if (/\.(safetensors|gguf|pth|pt)$/.test(raw)) return text => text.toLowerCase().includes(raw);
    const words = normalize(raw).split(" ");
    return text => {
      const haystack = normalize(text);
      return words.every(word => haystack.includes(word));
    };
  }
  function stateBadge(state) {
    if (state === "installed") return el("span", "Installed", "mm-chip mm-ok");
    return el("span", ({conflict:"Size mismatch", unreadable:"Unreadable", unsupported:"Unsupported format"})[state] || "Unverified", "mm-chip mm-warning");
  }
  function sizeButton(a) {
    const control = button("Size", () => {
      if (pendingSizes.has(a.id)) return;
      pendingSizes.set(a.id, a.file);
      control.disabled = true;
      submitNext();
    });
    control.disabled = pendingSizes.has(a.id);
    return control;
  }
  async function lookupSize() {
    const [id, file] = pendingSizes.entries().next().value;
    const key = "size:" + id;
    try {
      const data = await api("size", {asset:id});
      submissionResult(key, file, data.bytes ? "" : "The source did not provide a size.");
      if (data.bytes) {
        dirty = refreshPending = true;
        revision++;
      }
    } catch (error) {
      submissionResult(key, file, error.message || String(error));
    } finally {
      pendingSizes.delete(id);
    }
    // Refresh all rows once, even if the last lookup failed.
    if (!pendingSizes.size && dialog.open && ["catalog", "workflow"].includes(activeTab)) {
      try { await load(true); }
      catch (error) {
        if (dialog.open && ["catalog", "workflow"].includes(activeTab)) render(true);
        throw error;
      }
    }
  }
  function empty(text) { body.append(el("p", text, "mm-empty")); }
  function applyButton(item, asset, path, verifiedDownload = false) {
    const graph = selectionGraphs.get(item);
    const view = activeTab;
    const check = workflowCheck;
    const apply = async epoch => {
      const isCurrent = () => epoch === applyEpoch && dialog.open && graph && currentWorkflow() === graph &&
        check === workflowCheck && activeTab === view;
      if (!isCurrent()) throw new Error("The workflow changed. Refresh Current workflow.");
      const nodes = collectNodes(graph, catalog, item.inspect), original = JSON.stringify(nodes);
      const lines = item.bindings.map(b => b.node + " · " + b.field +
        (b.row === null ? "" : " [" + (b.row + 1) + "]") + " · " + (b.before || "Automatic"));
      const warning = !verifiedDownload && asset.local.state === "unverified" ?
        "\n\nReference size unavailable. Check this file before applying." : "";
      if (!window.confirm("Change the following loader selections?\n\n" + lines.join("\n") +
          "\n\nUse this file:\n" + path + warning + "\n\nSampling settings will stay unchanged.")) return;
      const choice = {asset: asset.id, bindings: item.bindings, path};
      const {selection} = await api("workflow", {nodes, choice, inspect: item.inspect});
      if (!isCurrent() || JSON.stringify(collectNodes(graph, catalog, item.inspect)) !== original || !selection ||
          JSON.stringify(selection.bindings) !== JSON.stringify(item.bindings) ||
          !window.applyWorkflowModel(graph, item.bindings, selection.value)) {
        throw new Error("Selection changed. Refresh Current workflow and try again.");
      }
      const tracked = downloadsByGraph.get(graph);
      if (tracked) for (const [id, request] of tracked) {
        if (JSON.stringify(request.bindings) === JSON.stringify(item.bindings)) tracked.delete(id);
      }
      report("Applied " + selection.value + " · " + item.nodes.length +
        (item.nodes.length === 1 ? " node" : " nodes") + ". Undo on the canvas with Ctrl+Z.");
      return {view, isCurrent};
    };
    return button("Apply to workflow", () => {
      const key = JSON.stringify([asset.id, item.bindings]);
      if (pendingApplies.has(key)) return;
      const epoch = applyEpoch;
      pendingApplies.set(key, () => apply(epoch));
      if (busy) report("Waiting for the current request before confirming this selection…");
      submitNext();
    }, "mm-apply");
  }
  async function applySelections() {
    // Stay on the originating tab until every click has had its own
    // confirmation and fresh server check, including clicks during refresh.
    let applied;
    do {
      while (pendingApplies.size) {
        const [key, apply] = pendingApplies.entries().next().value;
        try {
          const result = await apply();
          if (result) applied = result;
        } catch (error) {
          report(error.message || String(error), true);
        } finally {
          if (pendingApplies.get(key) === apply) pendingApplies.delete(key);
        }
      }
      if (!applied?.isCurrent()) return;
      try {
        if (dirty) await readCatalog();
        if (!applied.isCurrent()) return;
        await refreshWorkflow(applied.view);
      } catch (error) {
        if (applied.isCurrent()) {
          renderedQueueState = null;
          report("Selection applied. Refresh failed. " + error.message, true);
        }
        return;
      }
      if (!applied.isCurrent()) return;
    } while (pendingApplies.size);
    activeTab = "workflow";
    render();
  }
  const downloadPhases = {connecting:"Connecting…", verifying:"Verifying file…", publishing:"Installing…"};
  function downloadCaption(job) {
    if (job.state !== "downloading") return job.state[0].toUpperCase() + job.state.slice(1);
    if (downloadPhases[job.phase]) return downloadPhases[job.phase];
    if (!(job.total > 0)) return "Downloading…";
    const percent = Math.floor(100 * (job.received || 0) / job.total);
    return "Downloading · " + Math.max(0, Math.min(100, percent)) + "%";
  }
  function matchingPaths(info, local, existingPath, existingLabel) {
    const paths = local.matching_paths;
    if (!paths?.length) return;
    const message = local.priority_path
      ? "Priority applies when the loader uses only the filename."
      : "Select a full path in the loader. The filename alone is not enough.";
    info.append(el("div", paths.length + " matching paths · " + message, "mm-hint"));
    const list = el("div", undefined, "mm-paths mm-hint");
    for (const path of paths) {
      const first = path === local.priority_path;
      const label = first ? "Priority" : path === local.alternative?.path ? "Alternative" :
        local.priority_path ? "Other path" : "Path";
      const line = path === existingPath ? existingLabel + " · " + path : path;
      list.append(el("strong", label, first ? "mm-priority" : ""), el("span", line));
    }
    info.append(list);
  }
  function conflictMessage(info, asset, target, replacing, blocked, job, item) {
    // When two files conflict, describe the exact one the user could replace.
    const file = replacing?.local || asset.local;
    const alternative = asset.local.alternative;
    const hint = text => info.append(el("div", text, "mm-hint"));
    const warn = text => info.append(el("div", text, "mm-hint mm-warning"));
    const known = Number.isFinite(file.bytes) && Number.isFinite(asset.bytes);
    const differs = known && file.bytes !== asset.bytes;
    // Two different files can round to the same GiB value.
    const exact = differs && fmt(file.bytes) === fmt(asset.bytes);
    const size = n => !Number.isFinite(n) ? "size unknown" :
      exact || n < 1024 ? n.toLocaleString() + (n === 1 ? " byte" : " bytes") : fmt(n);
    const location = destination.value === "shared" ? "Shared" : "Local";
    const other = destination.value === "shared" ? "local" : "shared";
    const otherLabel = other === "shared" ? "Shared" : "Local";
    const otherTarget = asset.destinations[other];
    const canSwitch = !replacing && otherTarget?.existing?.replacement &&
      otherTarget.path === file.path && otherTarget.path !== target?.path;

    if (file.state === "unreadable") warn("SpaghUI cannot read the existing file.");
    else if (file.bytes === 0) warn("The existing file is empty.");
    else if (differs) warn("A file with the same name has a different size.");
    else warn("The existing file failed the size or header check.");

    const label = replacing ? location : canSwitch ? otherLabel : "";
    const existing = "Existing file" + (label ? " (" + label + ")" : "") + " · " + size(file.bytes);
    const listed = path => asset.local.matching_paths?.includes(path);
    matchingPaths(info, asset.local, file.path, existing);
    if (!listed(file.path)) hint(existing + " · " + file.path);
    if (replacing) {
      hint("Catalogue file · " + size(asset.bytes));
      if (!job) hint("Download will ask for confirmation before replacing this file.");
      if (file.path !== asset.local.path && !listed(asset.local.path)) warn("The loader still checks this file first · " + asset.local.path);
    } else if (!alternative && target && !blocked) {
      const free = Number.isFinite(target.free) ? " · " + fmt(target.free) + " free" : "";
      hint("New file (" + location + ") · " + size(asset.bytes) + " · " + target.path + free);
      hint("Download keeps both files." + (canSwitch ? " To replace the existing file, select " + otherLabel + "." : ""));
    } else {
      hint("Catalogue file · " + size(asset.bytes));
      if (blocked && !alternative) warn("Cannot safely replace the destination file. Check Installed.");
      if (canSwitch) hint("To replace the existing file, select " + otherLabel + ".");
    }
    if (alternative) {
      if (listed(alternative.path)) {
        if (asset.local.priority_path) hint("The loader checks the problem file first.");
      } else {
        hint("The loader checks the problem file first. Another copy is available · " + alternative.path);
      }
      if (item?.bindings?.length && !job && typeof window.applyWorkflowModel === "function") {
        info.append(applyButton(item, {...asset, local: alternative}, alternative.path));
      } else {
        hint("Select this copy in the loader or use Current workflow.");
      }
    }
  }
  function assetRow(a, compact = false, catalogueView = false, item = null) {
    const row = el("div", undefined, "mm-file");
    const info = el("div", undefined, "mm-info");
    const name = el("strong", a.file);
    if (item?.fixed_layout) {
      // Qwen's directory loader has no per-file picker. A nested model is
      // still installed in the catalogue but cannot satisfy this selection.
      const target = a.destinations[destination.value];
      const other = a.local.alternative?.path || a.local.path;
      if (item.required_path && item.required_path !== target?.path) {
        info.append(name, el("div", "Required file · " + item.required_path, "mm-hint mm-warning"));
        if (other) info.append(el("div", "Found · " + other, "mm-hint"));
        info.append(el("div", "Select the matching download location, put the file at the required path or change Models root in the loader.", "mm-hint"));
        row.append(info);
        return row;
      }
      if (other && other !== target?.path && !["conflict","unreadable"].includes(a.local.state)) {
        info.append(el("div", "Copy outside the required location · " + other, "mm-hint"));
        a = {...a, local: {state: "missing"}};
      } else if (a.local.alternative) {
        a = {...a, local: {...a.local, alternative: null}};
      }
    }
    const conflict = ["conflict", "unreadable"].includes(a.local.state);
    const detail = el("div", (catalog.folders[a.folder] || a.folder) +
      (conflict ? "" : " · " + fmt(a.bytes ?? a.local.bytes)), "mm-hint");
    if (a.format) detail.textContent += " · " + a.format;
    info.append(name, detail);
    if (!compact && a.source) {
      const link = el("a", catalogueView ? a.source.replace("https://huggingface.co/", "") : "Source / licence");
      link.href = a.source;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      info.append(link, el("span", " · " + (a.license || "See publisher terms"), "mm-hint"));
    }
    if (a.folder === "loras") {
      const target = a.file.match(/(?:^|[-_])(\d+b)(?=[-_.])/i)?.[1];
      if (target) detail.textContent += " · " + target.toUpperCase();
    }
    if (a.note) info.append(el("div", a.note, "mm-hint mm-warning"));
    const state = a.local.state;
    const job = activeJobs.get(jobKey(a));
    if (["installed","unverified"].includes(state)) {
      if (a.local.matching_paths?.length) matchingPaths(info, a.local);
      else if (!catalogueView || compact || a.local.nested || a.local.matches > 1 || state !== "installed") info.append(el("div", a.local.path, "mm-hint"));
      row.append(info, stateBadge(state));
      if (state === "unverified" && !a.bytes && a.url) row.append(sizeButton(a));
      if (item?.bindings?.length && a.local.path && !job &&
          typeof window.applyWorkflowModel === "function") {
        row.append(applyButton(item, a, a.local.path));
      }
      return row;
    }
    const target = a.destinations[destination.value];
    const existing = target?.existing ??
      (target && a.local.replacement?.path === target.path ? a.local : null);
    const replacing = existing?.replacement ? {...a, local: existing} : null;
    const blocked = existing && existing.state !== "missing" && !replacing;
    if (conflict) {
      conflictMessage(info, a, target, replacing, blocked, job, item);
      if (a.local.alternative && !replacing) {
        row.append(info, stateBadge(state));
        return row;
      }
    }
    if (!target) info.append(el("div", destination.value === "shared" ? "Shared folder unavailable. Check Model paths or select Local." : "Destination unavailable.", "mm-hint mm-warning"));
    if (target && !conflict && !catalogueView) info.append(el("div", target.path + " · " + fmt(target.free) + " free", "mm-hint"));
    if (a.gated) info.append(el("div", "Hugging Face access required · configure a token in Direct URL", "mm-hint mm-warning"));
    if (a.sha256 && !catalogueView) info.append(el("div", "SHA-256 checked during download", "mm-hint"));
    row.append(info);
    const key = jobKey(a);
    const actions = el("div", undefined, "mm-file-actions");
    row.append(actions);
    let badge;
    function update(job) {
      if (job) {
        if (!badge) {
          badge = el("span", "", "mm-chip");
          actions.replaceChildren(badge);
        }
        const label = downloadCaption(job);
        if (badge.textContent !== label) badge.textContent = label;
        return;
      }
      if (badge === null) return;
      badge = null;
      actions.replaceChildren();
      if (!a.url) {
        actions.append(el("span", "Source needed", "mm-chip mm-warning"));
        return;
      }
      if (!a.bytes) actions.append(sizeButton(a));
      const download = button("Download", () => enqueue(
        {asset: a.id, ...(item?.fixed_layout ? {fixed_layout: true} : {})}, replacing, target?.path, item));
      download.disabled = !target || Boolean(blocked);
      actions.append(download);
    }
    if (!assetUpdates.has(key)) assetUpdates.set(key, []);
    assetUpdates.get(key).push(update);
    update(job);
    return row;
  }
  // Group curated remote entries by their actual loader destination. A file
  // shared by multiple workflow presets appears only once per family.
  const catalogueGroups = [
    {id: "checkpoints", title: "Checkpoints", folders: ["diffusion_models", "checkpoints", "BiRefNet"]},
    {id: "encoders", title: "Text encoders", folders: ["text_encoders"]},
    {id: "vae", title: "VAEs", folders: ["vae"]},
    {id: "loras", title: "LoRAs", folders: ["loras"]},
    {id: "upscale", title: "Upscalers", folders: ["latent_upscale_models", "upscale_models"]},
  ];

  function renderCatalog(expanded = new Map()) {
    const matches = matcher();
    const query = search.value.trim().toLowerCase();
    const searching = Boolean(query);
    if (catalog.catalog_error) {
      body.append(el("p", catalog.catalog_error, "mm-warning"));
    }
    body.append(el("p", "Hugging Face catalogue", "mm-hint"));
    let visible = 0;
    for (const family of catalog.families) {
      if (category.value !== "All" && category.value !== family.category) continue;
      // The HF Small checkpoint is shared with the ControlNet preprocessor.
      if (query === "depth_anything/v2/" && family.id === "controlnet") continue;
      const all = [...new Set(family.assets)].map(id => catalog.assets[id]);
      const familyMatch = matches(family.title + " " + family.category);
      const groups = [...catalogueGroups, {id: "other", title: "Other components", folders: []}]
        .map(g => ({
          ...g, files: all.filter(a => {
            const group = catalogueGroups.find(x => x.folders.includes(a.folder))?.id || "other";
            return group === g.id && (familyMatch || matches([g.title, a.file, a.format, a.publisher, a.workflow_group, g.id === "encoders" && /\d+b\b/i.test(query) ? "" : family.title].join(" ")));
          })
        })).filter(g => g.files.length);
      if (!groups.length) continue;
      visible++;
      const detail = el("details", undefined, "mm-family");
      panels.set("family:" + family.id, detail);
      detail.open = expanded.get("family:" + family.id) ?? (searching || openFamilies.has(family.id));
      detail.addEventListener("toggle", () => {
        if (!detail.isConnected || searching) return;
        if (detail.open) {
          openFamilies.add(family.id);
        } else {
          openFamilies.delete(family.id);
          // Closing a family resets its sections, including on the next open.
          for (const group of groups) openGroups.delete(family.id + ":" + group.id);
          for (const panel of detail.querySelectorAll(".mm-catalog-group")) panel.open = false;
        }
      });
      const summary = el("summary");
      const total = groups.reduce((n,g) => n + g.files.length, 0);
      summary.append(el("strong", family.title), el("span", family.category, "mm-chip"),
        el("span", total + (total === 1 ? " file" : " files"), "mm-hint"));
      detail.append(summary);
      const content = el("div", undefined, "mm-catalog-groups");
      for (const group of groups) {
        const panel = el("details", undefined, "mm-catalog-group mm-group-" + group.id);
        const key = family.id + ":" + group.id;
        // All sections start collapsed. Search reveals matching sections;
        // preserve manually expanded sections only while their family is open.
        panels.set("group:" + key, panel);
        panel.open = expanded.get("group:" + key) ?? (searching || (detail.open && openGroups.get(key) === true));
        panel.addEventListener("toggle", () => {
          populate();
          if (panel.isConnected && !searching) openGroups.set(key, panel.open);
        });
        const head = el("summary");
        const missing = group.files.filter(a => {
          const target = a.destinations[destination.value];
          if (a.local.alternative) return Boolean(target?.existing?.replacement);
          return target && !["installed","unverified"].includes(a.local.state) &&
            (!target.existing || target.existing.state === "missing" || target.existing.replacement);
        }).length;
        head.append(el("strong", group.title), el("span", String(group.files.length), "mm-chip"),
          el("span", missing ? missing + " available to download" : group.files.some(a => a.local.state !== "installed") ? "Check files" : "All installed", "mm-hint"));
        panel.append(head);
        if (group.id === "loras") panel.append(el("p", "Official adapters · choose the matching checkpoint.", "mm-hint"));
        const files = el("div", undefined, "mm-catalog-files");
        let populated = false;
        function populate() {
          if (populated || !panel.open || panels.get("group:" + key) !== panel) return;
          populated = true;
          for (const a of group.files) files.append(assetRow(a, false, true));
        }
        populate();
        panel.append(files);
        content.append(panel);
      }
      detail.append(content);
      body.append(detail);
    }
    if (!visible) empty("No matching catalogue models.");
  }
  function notifyModelPathsChanged() {
    dispatchingPathsChange = true;
    try { window.dispatchEvent(new Event("spaghui:model-paths-changed")); }
    finally { dispatchingPathsChange = false; }
  }
  function removeButton(a) {
    const control = button("Remove", () => {
      if (control.disabled || activeTab !== "installed" || !dialog.open || !inventory?.files.includes(a)) return;
      if (busy) { report("Wait for the current operation to finish, then try again."); return; }
      const {folder, file, path, remove_ticket} = a;
      if (!window.confirm("Permanently delete this file?\n\n" + path)) return;
      control.disabled = true;
      work(async () => {
        try {
          const result = await api("remove", {folder, file, path, remove_ticket, confirmed:true});
          if (result.removed !== path) throw new Error("Removal could not be confirmed. Refresh Installed.");
          // Invalidate any older scan. Keep the current search, page and scroll position.
          inventoryRequest++;
          if (inventory) inventory.files = inventory.files.filter(entry => entry.path !== path);
          for (const job of queue) {
            if (job.state === "complete" && job.target === path) removedDownloads.add(job.id);
          }
          dirty = true;
          revision++;
          notifyModelPathsChanged();
          if (dialog.open && activeTab === "installed") {
            report("");
            render(true);
            // Deleting a hard link changes the remaining links' timestamps.
            // Refresh their signed actions without rescanning ordinary removals.
            if (a.link_group || result.refresh) {
              await readInventory();
              if (dialog.open && activeTab === "installed") {
                render(true);
                if (result.refresh) report("The original was removed. The path changed during removal. Check the refreshed list.", true);
              }
            }
          }
        } finally { control.disabled = false; }
      });
    }, "mm-remove");
    control.setAttribute("aria-label", "Remove " + a.path);
    if (!a.remove_ticket) {
      control.disabled = true;
      control.title = "Only regular files in configured model folders can be removed.";
    }
    return control;
  }
  function renderInstalled() {
    if (!inventory) { empty("Loading installed models…"); return; }
    const matches = matcher();
    const files = inventory.files.filter(a => matches(a.folder + " " + a.file + " " + a.path));
    const links = new Set();
    let bytes = 0;
    for (const file of files) {
      if (file.link_group && links.has(file.link_group)) continue;
      if (file.link_group) links.add(file.link_group);
      bytes += file.bytes || 0;
    }
    body.append(el("p", files.length + " local/shared files · " + fmt(bytes), "mm-hint"));
    if (!files.length) empty("No matching installed model files.");
    let offset = 0;
    function appendPage() {
      const end = Math.min(installedLimit, files.length);
      for (; offset < end; offset++) {
        const a = files[offset];
        const row = el("div", undefined, "mm-file mm-stock");
        const info = el("div", undefined, "mm-info");
        info.append(el("strong", a.file), el("div", a.folder + " · " + fmt(a.bytes), "mm-hint"), el("div", a.path, "mm-hint"));
        row.append(info);
        if (a.state !== "installed" && !(a.personal && a.state === "unverified")) row.append(stateBadge(a.state));
        row.append(removeButton(a));
        body.append(row);
      }
      if (offset < files.length) {
        const more = button("Show more (" + (files.length - offset) + ")", () => {
          more.remove();
          installedLimit += 200;
          appendPage();
        });
        body.append(more);
      }
    }
    appendPage();
  }
  function matchesSelection(item, loaders) {
    return item.bindings.every(binding => {
      const node = loaders.get(binding.node);
      if (!node || node.type !== binding.type || node.connected?.includes(binding.field)) return false;
      const value = node.params[binding.field];
      if (binding.row === null) return (value ?? "") === binding.before;
      try {
        const stack = JSON.parse(value);
        const row = (Array.isArray(stack) ? stack : stack.rows)?.[binding.row];
        const rows = Array.isArray(stack) ? stack : stack.rows;
        if (!rows?.length && binding.row === 0 && binding.before === "") return stack.stack_enabled !== false;
        return stack.stack_enabled !== false && !!row && row.enabled !== false && (row.name ?? "") === binding.before;
      } catch { return false; }
    });
  }
  function renderQueue() {
    if (!queue.length) { empty("No downloads yet."); return; }
    const graph = currentWorkflow(), tracked = downloadsByGraph.get(graph);
    const loaders = tracked?.size ? new Map(collectNodes(graph).map(node => [node.id, node])) : null;
    for (const target of new Set(Array.from(tracked?.values() || [], item => item.inspect))) {
      if (target && !loaders.has(target)) {
        for (const node of collectNodes(graph, catalog, target)) loaders.set(node.id, node);
      }
    }
    for (const j of queue.slice().reverse()) {
      const card = el("article", undefined, "mm-job");
      const top = el("div", undefined, "mm-job-top");
      top.append(el("strong", j.file), el("span", j.state, "mm-chip " + (j.state === "complete" ? "mm-ok" : j.state === "error" ? "mm-warning" : "")));
      card.append(top, el("div", j.target, "mm-hint"));
      if (j.replace && !["complete", "cancelled"].includes(j.state)) card.append(el("div", "Existing file will be replaced only after verification.", "mm-hint mm-warning"));
      const progress = el("progress");
      progress.setAttribute("aria-label", "Download progress");
      const summary = el("div", "", "mm-hint");
      card.append(progress, summary);
      const controls = [];
      let committing = false;
      const update = job => {
        committing = job.state === "downloading" && job.phase === "publishing";
        for (const control of controls) control.disabled = committing || pendingCommands.has(job.id);
        progress.max = job.total || 1;
        if (job.total || job.state !== "downloading") progress.value = job.received || 0;
        const phase = job.state === "downloading" ? job.phase : "";
        const caption = downloadPhases[phase];
        const eta = job.state === "downloading" && job.speed && job.total > job.received;
        summary.textContent = caption || fmt(job.received) + " / " + fmt(job.total) +
          (eta ? " · " + fmt(job.speed) + "/s · " + duration((job.total-job.received)/job.speed) + " left" : "");
      };
      update(j);
      if (runningJob(j)) cards.set(j.id, update);
      if (j.error) card.append(el("p", j.error, "mm-warning"));
      const actions = el("div", undefined, "mm-job-actions");
      commandButtons.set(j.id, controls);
      function command(action, label) {
        const control = button(label, () => {
          if (committing || pendingCommands.has(j.id)) return;
          if (action === "cancel" && !window.confirm("Cancel this download and discard its partial file?")) return;
          if (action === "resume" && j.retry === "restart" && !window.confirm("The partial file cannot be reused. Download the file again from the beginning?")) return;
          pendingCommands.set(j.id, {action, file:j.file, retry:j.retry ?? null});
          for (const other of controls) other.disabled = true;
          sendCommands();
        });
        control.disabled = committing || pendingCommands.has(j.id);
        controls.push(control);
        actions.append(control);
      }
      if (["queued","downloading"].includes(j.state)) command("pause","Pause");
      if (["paused","error"].includes(j.state)) command("resume", j.retry === "restart" ? "Restart download" : j.retry === "publish" ? "Retry installation" : "Resume");
      if (["queued","downloading","paused","error","pausing"].includes(j.state)) command("cancel","Cancel");
      const request = tracked?.get(j.id);
      if (j.state === "complete" && !removedDownloads.has(j.id) && request && matchesSelection(request, loaders) && catalog.assets[j.asset] &&
          typeof window.applyWorkflowModel === "function") {
        actions.append(applyButton(request, catalog.assets[j.asset], j.target, true));
      }
      if (["complete","cancelled"].includes(j.state)) command("forget","Clear");
      card.append(actions);
      body.append(card);
    }
  }
  function renderWorkflow(expanded = new Map()) {
    if (missing === null) { empty("Open a workflow first."); return; }
    if (catalog.catalog_error) body.append(el("p", catalog.catalog_error, "mm-warning"));
    for (const note of workflowNotes) body.append(el("p", note, "mm-hint mm-warning"));
    if (loader) {
      body.append(el("h3", loader.title || "Get models"));
      if (!missing.length) {
        empty("No editable selection. Check the upstream node, or enable this node or stack.");
        return;
      }
      body.append(el("p", "Download a file, then choose Apply to workflow. Check that the model family and settings match the workflow.", "mm-hint"));
      const matches = matcher();
      const families = new Map();
      for (const family of catalog.families) {
        for (const id of family.assets) families.set(id, (families.get(id) || "") + " " + family.title);
      }
      for (const item of missing) {
        const binding = item.bindings?.[0];
        const prefix = binding?.row != null ? "Row " + (binding.row + 1) + " · " : "";
        body.append(el("strong", prefix + item.file));
        if (item.reason) body.append(el("p", item.reason, "mm-hint"));
        const options = [item.asset, ...(item.alternatives || [])].map(id => catalog.assets[id])
          .filter(a => a && matches([a.file, a.format, a.workflow_group, a.source, a.publisher, families.get(a.id)].join(" ")));
        if (!options.length) body.append(el("p", "No catalogue match. Try another search, Browse or Direct URL.", "mm-hint"));
        for (const asset of options) body.append(assetRow(asset, false, false, item));
      }
      return;
    }
    if (!missing.length) { empty("No missing files detected in the supported loader fields."); return; }
    const issues = missing.filter(item => !item.size_mismatch);
    const warnings = missing.filter(item => item.size_mismatch);
    const summary = [];
    if (issues.length) summary.push(issues.length + (issues.length === 1 ? " selection needs attention" : " selections need attention"));
    if (warnings.length) summary.push(warnings.length + (warnings.length === 1 ? " file differs in size" : " files differ in size"));
    body.append(el("p", summary.join(" · ") + ".", "mm-hint"));
    if (issues.length) body.append(el("p", issues.every(item => item.depth_family)
      ? "Download the requested file to keep the current selection. For a different file or path, choose Apply to workflow after installation."
      : "Choose one variant per selection. Use Apply to workflow to update the loader after download.", "mm-hint"));
    for (const m of [...issues, ...warnings]) {
      const requested = m.asset && catalog.assets[m.asset];
      const others = (m.alternatives || []).map(id => catalog.assets[id]).filter(Boolean);
      const first = requested || others[0];
      if (!first) {
        const row = el("div", undefined, "mm-file");
        row.append(el("strong", m.file), el("span", "Node " + m.node + " · " + m.folder + " · " + (m.reason || "Not in catalogue"), "mm-hint"));
        body.append(row);
        continue;
      }
      const group = catalogueGroups.find(g => g.folders.includes(m.folder));
      const panel = el("details", undefined, "mm-selection mm-catalog-group mm-group-" + (group?.id || "other"));
      const key = JSON.stringify([m.node, m.folder, m.file]);
      panels.set("selection:" + key, panel);
      panel.open = expanded.get("selection:" + key) ?? !foldedSelections.has(key);
      panel.addEventListener("toggle", () => {
        if (!panel.isConnected) return;
        if (panel.open) foldedSelections.delete(key);
        else foldedSelections.add(key);
      });
      const head = el("summary");
      const count = others.length + (requested ? 1 : 0);
      head.append(el("strong", [group?.title || m.folder, requested || m.depth_family ? first.workflow_group : ""].filter(Boolean).join(" · ")),
        el("span", count + (count === 1 ? " file" : " choices"), "mm-chip"),
        el("span", "Node " + m.node, "mm-hint"));
      panel.append(head);
      if (m.reason) panel.append(el("p", m.reason, "mm-hint mm-warning"));
      if (requested) {
        panel.append(el("div", m.file === requested.file ? "Requested by workflow" : "Requested by workflow · " + m.file, "mm-hint"),
          assetRow(requested, !m.depth_family, false, m));
        if (!m.fixed_layout && !m.bindings?.length && ["installed","unverified"].includes(requested.local.state)) panel.append(el("p", "Reselect the installed file in this loader.", "mm-hint mm-warning"));
      } else {
        panel.append(el("p", m.file === "No file selected" ? m.file : "Requested file unavailable in catalogue · " + m.file, "mm-hint mm-warning"));
      }
      if (others.length && (m.depth_family || others.length > 8)) {
        const choices = el("details", undefined, "mm-depth-variants");
        const variantKey = "depth:" + key;
        panels.set(variantKey, choices);
        choices.open = expanded.get(variantKey) ?? (!requested && others.length <= 8);
        choices.append(el("summary", (m.depth_family ? "Other " + m.depth_family + " models" : "Browse catalogue choices") + " (" + others.length + ")"));
        for (const asset of others) choices.append(assetRow(asset, false, false, m));
        panel.append(choices);
      } else if (others.length) {
        panel.append(el("div", "Alternatives" + (m.folder === "diffusion_models" ? " · Different editions may require different sampling settings." : ""), "mm-hint"));
        const edition = a => a.file.toLowerCase().match(/(?:^|[-_. ])(base|raw|sharp|turbo|fastwan(?:fullattn)?|distilled)(?=$|[-_. ])/i)?.[1] || "";
        const different = a => m.folder === "diffusion_models" && edition(a) !== edition(first);
        for (const asset of others.filter(a => !different(a))) panel.append(assetRow(asset, true, true, m));
        if (others.some(different)) {
          panel.append(el("p", "Other editions · check sampling settings before switching.", "mm-hint mm-warning"));
          for (const asset of others.filter(different)) panel.append(assetRow(asset, true, true, m));
        }
      }
      body.append(panel);
    }
  }
  async function changeToken(value) {
    try {
      const data = await api("token", {token: value});
      tokenRevision++;
      tokenSet = data.token_set;
      submissionResult("token");
      report(tokenSet ? "Token configured for this server session." : "Token cleared.");
    } catch (error) {
      submissionResult("token", "Hugging Face", error.message || String(error));
    }
  }
  async function clearToken() {
    try { await changeToken(""); }
    finally { clearRequested = false; }
  }
  function renderManual() {
    const form = el("form", undefined, "mm-form");
    const field = (text, input) => { const label = el("label", text); label.append(input); form.append(label); };
    const source = el("input"); source.type = "url"; source.required = true; source.placeholder = "https://huggingface.co/…/resolve/main/model.safetensors";
    const file = el("input"); file.required = true; file.placeholder = "model.safetensors";
    const folder = el("select");
    for (const [key,label] of Object.entries(catalog.folders)) folder.append(opt(key,label));
    field("Direct HTTPS file URL", source);
    field("Model filename", file);
    field("Model folder", folder);
    let automatic = "";
    function fillName() {
      if (file.value && file.value !== automatic) return;
      try { automatic = decodeURIComponent(new URL(source.value).pathname.split("/").pop()); }
      catch (_) { automatic = ""; }
      file.value = automatic;
    }
    source.addEventListener("change", fillName);
    source.addEventListener("input", fillName);
    const dl = el("button", "Queue download"); dl.type = "submit";
    const hint = el("div", "", "mm-hint mm-warning");
    form.append(dl, hint);
    updateManual = () => {
      dl.disabled = destination.value === "shared" && !catalog.shared?.[folder.value];
      hint.textContent = dl.disabled ? "Shared folder unavailable. Check Model paths or select Local." : "";
    };
    folder.addEventListener("change", updateManual);
    updateManual();
    form.addEventListener("submit", e => {
      e.preventDefault();
      if (dl.disabled) return;
      enqueue({manual: {url: source.value.trim(), file: file.value.trim(), folder: folder.value}});
    });
    body.append(el("p", "Use a trusted direct safetensors URL. Model files are never executed by the downloader. Review the publisher's licence before use.", "mm-hint"), form);
    const auth = el("div", undefined, "mm-auth");
    auth.append(el("h3", "Hugging Face access"));
    const token = el("input");
    token.type = "password";
    token.setAttribute("aria-label", "Hugging Face read token");
    token.autocomplete = "off";
    const set = button("Set token", () => {
      // Only read the secret when it can be sent immediately.
      if (busy || clearRequested) return;
      work(async () => {
        const request = changeToken(token.value.trim());
        token.value = "";
        await request;
      });
    });
    const clear = button("Clear token", () => {
      token.value = "";
      clearRequested = true;
      updateAuth?.();
      submitNext();
    });
    updateAuth = () => {
      set.disabled = busy || clearRequested;
      clear.disabled = clearRequested;
      token.placeholder = tokenSet ? "Token configured (session only)" : "Optional read token";
    };
    updateAuth();
    auth.append(token, set, clear, el("p", "For gated repositories, accept the publisher terms on Hugging Face first. Tokens are never written to disk.", "mm-hint"));
    body.append(auth);
  }
  function enqueue(payload, replacing = null, target = "", item = null) {
    const view = activeTab, location = destination.value;
    const key = jobKey(payload.manual || catalog.assets[payload.asset]);
    if (pendingDownloads.has(key)) return;
    if (payload.manual) {
      const root = catalog.download_roots?.[payload.manual.folder]?.[location];
      if (root) {
        const separator = root.includes("\\") ? "\\" : "/";
        target = root.replace(/[\\/]+$/, "") + separator + payload.manual.file.replace(/[\\/]/g, separator);
      }
    }
    if (replacing) {
      const approval = replacing.local.replacement;
      if (!approval) return;
      const expected = replacing.bytes;
      const message = "A file with this name already exists:\n" + approval.path +
        "\n\nExisting: " + replacing.local.bytes.toLocaleString() + " bytes" +
        "\nNew download: " + (Number.isFinite(expected) ? expected.toLocaleString() + " bytes" : "size unknown") +
        "\n\nReplace this file? The old file will be kept until the new download is complete and verified.";
      if (!window.confirm(message)) return;
      target = approval.path;
      payload = {...payload, replace: approval};
    } else {
      const path = target || (payload.manual ? payload.manual.folder + "/" + payload.manual.file : catalog.assets[payload.asset].file);
      if (!window.confirm("Download to " + location + " models?\n" + path + "\n\nExisting files will not be overwritten. Review model licences before downloading.")) return;
    }
    if (target) payload = {...payload, confirmed_target: target};
    pendingDownloads.set(key, async () => {
      const name = (payload.manual || catalog.assets[payload.asset]).file;
      let data;
      try { data = await api("enqueue", {...payload, destination: location}); }
      catch (error) {
        submissionResult(key, name, error.message || String(error));
        return;
      }
      submissionResult(key, name, data.unavailable.join(", "));
      report(data.added + " queued · " + data.skipped.length + " skipped" +
        (data.unavailable.length ? " · Unavailable: " + data.unavailable.join(", ") : ""));
      if (data.added) {
        const graph = item && selectionGraphs.get(item);
        // An exact download already satisfies a bare filename. Keep the shortcut
        // for alternatives and paths which still need a loader change.
        if (graph && item.bindings?.length && data.job_ids?.length === 1 &&
            (item.asset !== payload.asset || item.file !== catalog.assets[payload.asset].file ||
             item.folder === "BiRefNet" ||
             (location === "shared" && catalog.assets[payload.asset].local.state === "conflict"))) {
          if (!downloadsByGraph.has(graph)) downloadsByGraph.set(graph, new Map());
          downloadsByGraph.get(graph).set(data.job_ids[0], item);
        }
        schedule();
        await updateQueue();
        if (view === "manual" && activeTab === view && dialog.open) {
          activeTab = "queue";
          render();
        }
        schedule();
      } else {
        dirty = true;
        await load(true);
      }
    });
    submitNext();
  }
}
