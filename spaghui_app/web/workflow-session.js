"use strict";

const sessionKey = "spaghui.workflow-session";
const restartSessionKey = "spaghui.restart-session";
let sessionReady = false;
let sessionRecovery = false;
let lastSessionJSON = null;

function schemaType(node) {
  let type = node.type;
  // Match restoreWorkflow's legacy resize migration before discarding params.
  if (typeof type === "string" && type.startsWith("resize_") && !Object.hasOwn(definitions, type) &&
      definitions.resize_advanced && node.params &&
      Object.keys(definitions.resize_advanced.fields).every(key => Object.hasOwn(node.params, key))) {
    type = "resize_advanced";
  }
  return type;
}

function hasUnknownSchema(graph) {
  return graph.nodes.some(node => {
    const type = schemaType(node);
    return (!Object.hasOwn(definitions, type) && !Object.hasOwn(knownSchemas, type)) ||
      (type === "cluster" && hasUnknownSchema(node.graph));
  });
}

function publicNodeParams(node) {
  const type = schemaType(node);
  if (Object.hasOwn(definitions, type)) {
    const fields = definitions[type].fields ?? {};
    return Object.fromEntries(Object.entries(node.params ?? {}).filter(([key]) => !fields[key]?.password));
  }
  const fields = Object.hasOwn(knownSchemas, type) ? knownSchemas[type] : {};
  return Object.fromEntries(Object.entries(node.params ?? {}).filter(([key]) =>
    Object.hasOwn(fields, key) && fields[key] === false));
}

function cleanSessionGraph(graph) {
  const copy = structuredClone(graph);
  for (const node of copy.nodes) {
    node.params = publicNodeParams(node);
    if (node.graph) node.graph = cleanSessionGraph(node.graph);
  }
  return copy;
}

function cleanStoredSession(raw) {
  // Sanitize legacy storage before restoration or exposing a recovery download.
  const state = JSON.parse(raw);
  if (!Array.isArray(state?.tabs)) throw new Error("Invalid saved session.");
  for (const item of state.tabs) {
    item.protectedOriginal = item.protectedOriginal === true || hasUnknownSchema(item.graph);
    item.graph = cleanSessionGraph(item.graph);
  }
  return JSON.stringify(state);
}

function sessionJSON() {
  if (activeTab) storeCanvas(activeTab);
  return JSON.stringify({
    version: 1, tabNumber, active: tabs.indexOf(activeTab),
    tabs: tabs.map(tab => {
      const graph = workflow(tab);
      const clean = cleanSessionGraph(graph);
      const serialized = JSON.stringify(graph);
      return { label: tab.label, graph: clean, saved: tab.saved,
        dirty: serialized !== tab.snapshot,
        protectedOriginal: tab.protectedOriginal === true || hasUnknownSchema(graph),
        path: tab.path, views: [...tab.views] };
    }),
  });
}

function sessionStatus(message, error = false) {
  const status = byId("session-status");
  status.textContent = message;
  status.classList.toggle("error", error);
}

function persistSession() {
  if (!sessionReady || sessionRecovery || !activeTab) return false;
  try {
    const raw = sessionJSON();
    if (raw !== lastSessionJSON) {
      localStorage.setItem(sessionKey, raw);
      lastSessionJSON = raw;
    }
    if (byId("session-status").textContent !== "Open workflows are saved in this browser.")
      sessionStatus("Open workflows are saved in this browser.");
    return true;
  } catch {
    const message = "Session autosave failed. Browser storage may be full or unavailable. Export your workflows before leaving.";
    if (byId("session-status").textContent !== message) notice(message, true);
    sessionStatus(message, true);
    return false;
  }
}

function saveUpdateSession() {
  if (sessionRecovery) throw new Error("Resolve the preserved session in Settings before restarting.");
  // Keep the existing one-shot handoff for updates, including downgrades.
  try { sessionStorage.setItem(restartSessionKey, sessionJSON()); }
  catch { throw new Error("Browser session storage is full. Export your workflows before restarting."); }
}

function validSessionView(value) {
  return value && [value.x, value.y, value.scale].every(Number.isFinite) &&
    value.scale >= .2 && value.scale <= 2.25;
}

function preserveFailedSession(raw) {
  sessionRecovery = true;
  const recovery = byId("session-recovery");
  const link = element("a", "", "Download preserved workflow session");
  let url = null;
  try {
    url = URL.createObjectURL(new Blob([cleanStoredSession(raw)], { type: "application/json" }));
    link.href = url;
    link.download = "SpaghUI-preserved-session.json";
  } catch {
    link.textContent = "Invalid session; a safe recovery download is unavailable.";
  }
  recovery.replaceChildren(link, button("Replace preserved session", () => {
    if (!window.confirm("Replace the preserved session with the current open workflows? Download it first if you need it.")) return;
    sessionRecovery = false;
    if (!persistSession()) { sessionRecovery = true; return; }
    try { sessionStorage.removeItem(restartSessionKey); } catch {}
    if (url) URL.revokeObjectURL(url);
    recovery.replaceChildren();
    recovery.hidden = true;
  }));
  recovery.hidden = false;
  const message = "Could not restore the preserved session. Autosave is paused; recover or replace it in Settings.";
  sessionStatus(message, true);
  notice(message, true);
}

function restoreSession() {
  let raw = null, restart = false;
  // Scrub both durable and restart copies, even when only one is selected.
  // Malformed legacy data is not re-exported as an unfiltered recovery file.
  for (const [storageName, key, handoff] of [["sessionStorage", restartSessionKey, true],
      ["localStorage", sessionKey, false]]) {
    try {
      const storage = window[storageName];
      const saved = storage.getItem(key);
      if (saved === null) continue;
      let clean;
      try { clean = cleanStoredSession(saved); }
      catch {
        if (raw === null) { raw = saved; restart = handoff; }
        continue;
      }
      if (raw === null) { raw = clean; restart = handoff; }
      if (clean !== saved) {
        try { storage.setItem(key, clean); }
        catch { storage.removeItem(key); } // Never keep a known unsafe legacy copy.
      }
    } catch {} // Storage can be disabled or full.
  }
  if (raw === null) return false;
  try {
    const state = JSON.parse(raw);
    if ((state.version !== undefined && state.version !== 1) ||
        !Array.isArray(state.tabs) || !state.tabs.length) throw new Error("Invalid saved session.");
    // Validate every workflow before creating tabs, so a missing node cannot silently
    // replace an intact saved session with only a subset of its workflows.
    const restored = state.tabs.map(item => ({ item, graph: restoreWorkflow(item.graph) }));
    for (const { item, graph } of restored) {
      const tab = addTab(String(item.label || "Workflow"), graph);
      tab.saved = item.saved;
      tab.protectedOriginal = item.protectedOriginal === true || hasUnknownSchema(graph);
      // Older restart snapshots did not preserve the dirty flag.
      if (item.dirty !== false) tab.snapshot = "";
      const savedViews = new Map((Array.isArray(item.views) ? item.views : []).filter(entry =>
        Array.isArray(entry) && typeof entry[0] === "string" && validSessionView(entry[1]) &&
        graphAt(graph, entry[0] ? entry[0].split("/") : [])));
      tab.views = savedViews;
      if (savedViews.has("")) {
        view = { ...savedViews.get("") };
        setTransform();
        drawWires();
      }
      if (Array.isArray(item.path) && item.path.every(id => typeof id === "string") &&
          item.path.length && graphAt(graph, item.path)) openCanvas(item.path);
      storeCanvas(tab);
      const numbered = /^Workflow (\d+)$/.exec(tab.label);
      if (numbered) tabNumber = Math.max(tabNumber, Number(numbered[1]));
    }
    if (Number.isSafeInteger(state.tabNumber) && state.tabNumber >= 0) tabNumber = Math.max(tabNumber, state.tabNumber);
    if (tabs[state.active]) switchTab(tabs[state.active]);
    // Only retire the update handoff after the durable copy succeeds.
    sessionReady = true;
    if (persistSession() && restart) {
      try { sessionStorage.removeItem(restartSessionKey); } catch {}
    }
    renderTabs();
    if (tabs.some(tab => tab.protectedOriginal)) notice(unknownSchemaMessage, true);
    return true;
  } catch {
    preserveFailedSession(raw);
    return tabs.length > 0;
  }
}

function initializeSessionPersistence() {
  if (!restoreSession()) addTab();
  sessionReady = true;
  persistSession();
  // Capture changes even if a custom editor does not use recordChange(). Avoid
  // redundant storage writes when the graph and viewport have not changed.
  setInterval(() => { if (!document.hidden) persistSession(); }, 2000);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) persistSession();
  });
  window.addEventListener("pagehide", () => {
    // Native inputs normally commit on change/blur, including an edited prompt.
    if (document.activeElement?.matches("[data-param]")) document.activeElement.blur();
    persistSession();
  });
}
