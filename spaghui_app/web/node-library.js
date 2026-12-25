"use strict";

const collapsedCategories = new Set();
const searchCategoryState = new Map();
let paletteQuerySignature = "";
let paletteSearchRevision = 0;
let menuSearchRevision = 0;
let nodeSearchMode = "contains";
try {
  const saved = localStorage.getItem("spaghui.node-search-mode");
  if (["contains", "prefix", "regex"].includes(saved)) nodeSearchMode = saved;
} catch {}
const nodeSearchTasks = new Map();
let nodeSearchWorkerURL;

function normalizeNodeSearch(value) {
  return String(value ?? "").normalize("NFKD").replace(/\p{M}/gu, "").toLocaleLowerCase("en")
    .replace(/[_-]+/g, " ").replace(/\s+/gu, " ").trim();
}

function compileNodeSearch(query, mode = "contains") {
  const raw = String(query ?? "").trim();
  if (!raw) return { matches: () => true };
  if (mode === "regex") {
    try {
      const literal = raw.match(/^\/([\s\S]*)\/([a-z]*)$/i);
      const expression = new RegExp(literal ? literal[1] : raw, literal ? literal[2] || "i" : "i");
      return { matches: (type, def) => [def.name, def.category, def.group ?? "", type].some(value => {
        expression.lastIndex = 0;
        return expression.test(value);
      }) };
    } catch (error) {
      return { error: "Invalid regular expression: " + error.message.replace(/^Invalid regular expression:\s*/, ""), matches: () => false };
    }
  }
  const text = normalizeNodeSearch(raw);
  if (mode === "prefix") {
    return { matches: (type, def) =>
      normalizeNodeSearch(def.name).replace(/^[^\p{L}\p{N}]+/u, "").startsWith(text) };
  }
  const words = text.split(" ");
  return { matches: (type, def) => {
    const value = normalizeNodeSearch([def.name, def.category, def.group ?? "", type].join(" "));
    return words.every(word => value.includes(word));
  } };
}

function cancelNodeSearch(slot) {
  nodeSearchTasks.get(slot)?.();
}
async function filterCatalog(query, mode = nodeSearchMode, slot = "palette") {
  cancelNodeSearch(slot);
  const available = catalog.filter(([type]) => nodeAvailable(type));
  if (mode !== "regex" || !query.trim()) {
    const filter = compileNodeSearch(query, mode);
    return { entries: available.filter(([type, def]) => filter.matches(type, def)), error: filter.error };
  }
  return regexNodeSearch(available, query, slot);
}

function regexNodeSearch(entries, query, slot) {
  cancelNodeSearch(slot);
  return new Promise(resolve => {
    let worker, timer, finished = false;
    const finish = result => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      worker?.terminate();
      if (nodeSearchTasks.get(slot) === cancel) nodeSearchTasks.delete(slot);
      resolve(result);
    };
    const cancel = () => finish({ entries: [], cancelled: true });
    nodeSearchTasks.set(slot, cancel);
    try {
      if (!nodeSearchWorkerURL) {
        const source = normalizeNodeSearch.toString() + "\n" + compileNodeSearch.toString() +
          "\nself.onmessage = ({data}) => { const filter = compileNodeSearch(data.query, 'regex');" +
          "self.postMessage({ error: filter.error, ids: data.entries.filter(([type, def]) => filter.matches(type, def)).map(([type]) => type) }); };";
        nodeSearchWorkerURL = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
      }
      worker = new Worker(nodeSearchWorkerURL);
      worker.onmessage = ({ data }) => {
        const matched = new Set(data.ids);
        finish({ entries: entries.filter(([type]) => matched.has(type)), error: data.error });
      };
      worker.onerror = event => {
        event.preventDefault();
        finish({ entries: [], error: "Could not evaluate this regular expression." });
      };
      timer = setTimeout(() => finish({ entries: [], error: "This regular expression took too long. Try a simpler pattern." }), 300);
      worker.postMessage({ query, entries: entries.map(([type, def]) =>
        [type, { name: def.name, category: def.category, group: def.group ?? "" }]) });
    } catch {
      finish({ entries: [], error: "Regex search is unavailable in this browser." });
    }
  });
}

function showNodeSearchStatus(input, status, query, result) {
  input.setAttribute("aria-invalid", String(Boolean(result.error)));
  status.classList.toggle("error", Boolean(result.error));
  status.hidden = !query.trim() && !result.error;
  status.textContent = result.error || (result.entries.length === 1 ? "1 node" : result.entries.length + " nodes");
}

function syncNodeSearchControls() {
  const placeholders = { contains: "Search nodes...", prefix: "Name starts with...", regex: "Regex, e.g. ^Load.*" };
  byId("library-search").placeholder = placeholders[nodeSearchMode];
  search.placeholder = menuWire && nodeSearchMode === "contains" ? "Search compatible nodes..." : placeholders[nodeSearchMode];
  for (const control of document.querySelectorAll("[data-node-search-mode]")) {
    control.setAttribute("aria-pressed", String(control.dataset.nodeSearchMode === nodeSearchMode));
  }
}
function initializeNodeSearch() {
  syncNodeSearchControls();
  for (const control of document.querySelectorAll("[data-node-search-mode]")) {
    control.disabled = false;
    control.addEventListener("click", () => {
      nodeSearchMode = control.dataset.nodeSearchMode;
      try { localStorage.setItem("spaghui.node-search-mode", nodeSearchMode); } catch {}
      syncNodeSearchControls();
      updatePalette();
      if (!nodeMenu.hidden) updateNodeMenu();
      control.closest(".node-search-controls").querySelector("input").focus();
    });
  }
  for (const row of document.querySelectorAll(".node-search-modes")) {
    row.addEventListener("keydown", event => {
      if (event.key === " " || event.key === "Enter") event.stopPropagation();
    });
  }
  byId("toggle-categories").addEventListener("click", toggleCatalogCategories);
}

function updateCatalogToggle() {
  const groups = [...byId("palette").querySelectorAll(".catalog-group")];
  const expand = groups.some(group => !group.open);
  const control = byId("toggle-categories");
  const label = expand ? "Expand all categories" : "Collapse all categories";
  control.disabled = !groups.length;
  control.title = label;
  control.setAttribute("aria-label", label);
  control.setAttribute("aria-expanded", String(!expand && groups.length > 0));
  control.querySelector("path").setAttribute("d", expand
    ? "M6 9l6-6 6 6M6 15l6 6 6-6" : "M6 3l6 6 6-6M6 21l6-6 6 6");
}
function toggleCatalogCategories() {
  const groups = [...byId("palette").querySelectorAll(".catalog-group")];
  if (!groups.length) return;
  const expand = groups.some(group => !group.open);
  for (const category of new Set(catalog.map(([, def]) => def.category))) {
    if (expand) collapsedCategories.delete(category); else collapsedCategories.add(category);
    if (byId("library-search").value.trim()) searchCategoryState.set(category, expand);
  }
  for (const group of groups) group.open = expand;
  updateCatalogToggle();
}

async function updatePalette() {
  const revision = ++paletteSearchRevision;
  const query = byId("library-search").value.trim();
  const signature = JSON.stringify([nodeSearchMode, query]);
  if (signature !== paletteQuerySignature) {
    searchCategoryState.clear();
    paletteQuerySignature = signature;
  }
  const container = byId("palette");
  if (nodeSearchMode === "regex" && query) {
    container.replaceChildren(element("p", "hint", "Searching..."));
    byId("toggle-categories").disabled = true;
  }
  const result = await filterCatalog(query, nodeSearchMode, "palette");
  if (revision !== paletteSearchRevision || result.cancelled) return;
  showNodeSearchStatus(byId("library-search"), byId("library-search-status"), query, result);
  container.replaceChildren();
  let group, category, subsection;
  for (const [type, def] of result.entries) {
    if (category !== def.category) {
      category = def.category; subsection = null;
      group = element("details", "catalog-group");
      group.open = query ? searchCategoryState.get(category) ?? true : !collapsedCategories.has(category);
      const section = group, name = category;
      section.addEventListener("toggle", () => {
        if (!section.isConnected || signature !== paletteQuerySignature) return;
        if (query) searchCategoryState.set(name, section.open);
        else if (section.open) collapsedCategories.delete(name); else collapsedCategories.add(name);
        updateCatalogToggle();
      });
      group.append(element("summary", "", category));
      container.append(group);
    }
    if (def.group && subsection !== def.group) {
      subsection = def.group;
      group.append(element("h3", "catalog-subsection", subsection));
    }
    const entry = element("div", "catalog-entry");
    entry.draggable = true; entry.dataset.type = type;
    entry.title = `Drag ${def.name} onto the canvas`;
    entry.addEventListener("dragstart", event => {
      event.dataTransfer.setData(nodeMime, type); event.dataTransfer.effectAllowed = "copy";
    });
    entry.addEventListener("dragend", () => highlightDrop(null));
    entry.append(element("span", "catalog-icon", def.icon), element("span", "catalog-name", def.name));
    group.append(entry);
  }
  if (!group && !result.error) container.append(element("p", "hint", "No nodes found."));
  updateCatalogToggle();
}

function closeNodeMenu() {
  nodeMenu.hidden = true;
  menuSearchRevision++;
  cancelNodeSearch("menu");
  if (menuWire) {
    menuWire = null;
    drawWires();
  }
}

function matchingPort(type, draft) {
  const params = Object.fromEntries(Object.entries(definitions[type].fields).map(([key, spec]) => [key, spec.default]));
  const sample = { type, params };
  const def = nodeDefinition(sample);
  if (draft.from) {
    const source = nodeById(draft.from.node);
    if (!source) return null;
    const kind = outputType(source, draft.from.port);
    const ports = def.ports.filter(([port]) =>
      compatible(source, draft.from.port, sample, port) &&
      (source.type !== "primitive" || kind !== "any" || primitiveMode(sample, port)));
    return ports.find(([port]) => portType(def, port, false) === kind)?.[0] ?? ports[0]?.[0] ?? null;
  }
  const target = nodeById(draft.to.node);
  if (!target || (type === "primitive" && !primitiveMode(target, draft.to.port))) return null;
  const kind = portType(nodeDefinition(target), draft.to.port, false);
  const ports = outputPorts(def).filter(([port]) => compatible(sample, port, target, draft.to.port));
  return ports.find(([port]) => outputType(sample, port) === kind)?.[0] ?? ports[0]?.[0] ?? null;
}

async function updateNodeMenu() {
  const revision = ++menuSearchRevision;
  const draft = menuWire;
  const query = search.value;
  const matches = byId("node-matches");
  matches.replaceChildren();
  const filtered = await filterCatalog(query, nodeSearchMode, "menu");
  if (revision !== menuSearchRevision || draft !== menuWire || filtered.cancelled) return;
  for (const [type, def] of filtered.entries) {
    const port = menuWire ? matchingPort(type, menuWire) : null;
    if (menuWire && port === null) continue;
    const result = button("", () => {
      addNode(type, menuPosition, menuWire, port);
      closeNodeMenu();
    }, "node-match");
    result.append(element("span", "catalog-icon", def.icon), element("span", "", def.name),
                  element("small", "", def.category));
    matches.append(result);
  }
  showNodeSearchStatus(search, byId("node-search-status"), query, { error: filtered.error, entries: matches.children });
  if (!matches.children.length && !filtered.error) matches.append(element("p", "hint", "No nodes found."));
}

function openNodeMenu(x, y, insertion = position(x, y), draft = null) {
  if (!catalog.length) return;
  menuWire = draft;
  menuPosition = insertion;
  search.value = "";
  syncNodeSearchControls();
  search.placeholder = nodeSearchMode !== "contains" ? search.placeholder : draft ? "Search compatible nodes…" : "Search nodes…";
  updateNodeMenu();
  nodeMenu.hidden = false;
  nodeMenu.style.left = `${Math.max(8, Math.min(x, window.innerWidth - nodeMenu.offsetWidth - 8))}px`;
  nodeMenu.style.top = `${Math.max(8, Math.min(y, window.innerHeight - nodeMenu.offsetHeight - 8))}px`;
  search.focus();
}
