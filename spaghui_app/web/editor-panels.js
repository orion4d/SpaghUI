"use strict";

const dockPanels = {
  nodes: ["Nodes", "library-content", "M4 12h4m8 0h4M11 7h5a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-3m0 2H8a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2h3"],
  workflows: ["Workflows", "workflows-content", "M6 8v8m2-10h8m2 2v8m-2 2h-4M4 4h4v4H4zm12 0h4v4h-4zM4 16h4v4H4zm12 0h4v4h-4zm-6 2h2"],
  console: ["Console", "console-content", "M4 4h16v16H4zm3 5 3 3-3 3m6 0h4"],
  settings: ["Settings", "settings-content", "M5 4v16m7-16v16m7-16v16M3 8h4m3 7h4m3-5h4"],
};
const dockPanelKey = "spaghui.dock-panel";
const propertiesOpenKey = "spaghui.properties-open";
let dockPanel = "nodes";

function setDockPanel(panel, remember = true, refresh = true) {
  const width = board.clientWidth;
  const height = board.clientHeight;
  const main = document.querySelector("main");
  dockPanel = panel;
  byId("toggle-categories").hidden = panel !== "nodes";
  if (panel !== "workflows") closeWorkflowMenu();
  library.hidden = !panel;
  main.classList.toggle("library-collapsed", !panel);
  main.classList.toggle("console-open", panel === "console");
  for (const [key, [title, content]] of Object.entries(dockPanels)) {
    const open = panel === key;
    byId(content).hidden = !open;
    byId(`panel-${key}`)?.setAttribute("aria-expanded", String(open));
    if (open) byId("panel-heading").textContent = title;
  }
  view.x += (board.clientWidth - width) / 2;
  view.y += (board.clientHeight - height) / 2;
  setTransform();
  if (remember) {
    try { localStorage.setItem(dockPanelKey, panel ?? "closed"); } catch {}
  }
  if (refresh) refreshDockPanel();
}

function refreshDockPanel() {
  if (dockPanel === "workflows") refreshSavedWorkflows();
  if (dockPanel === "console") refreshConsole();
  if (dockPanel === "settings") window.SpaghUIUpdates?.refresh();
}

function initializeSettings() {
  const key = "orion4d.display-settings";
  let settings = {};
  try { settings = JSON.parse(localStorage.getItem(key)) ?? {}; } catch {}
  const skipCheck = element("input");
  skipCheck.type = "checkbox";
  skipCheck.id = "setting-skip-model-check-on-drop";
  const label = element("label");
  label.append(skipCheck, " Skip model checks when dropping a workflow");
  label.title = "You can still check the current workflow from Models.";
  byId("session-status").before(label);
  const controls = [
    ["skip-model-check-on-drop", () => {}],
    ["grid", visible => board.classList.toggle("grid-hidden", !visible)],
    ["snap-grid", () => {}],
    ["resources", visible => { document.querySelector(".resource-gauges").hidden = !visible; }],
    ["follow", follow => {
      const output = byId("console-output");
      if (follow) output.scrollTop = output.scrollHeight;
    }],
  ];
  for (const [name, apply] of controls) {
    const field = byId(`setting-${name}`);
    if (typeof settings[name] === "boolean") field.checked = settings[name];
    apply(field.checked);
    field.addEventListener("change", () => {
      apply(field.checked);
      settings = { ...settings, [name]: field.checked };
      try { localStorage.setItem(key, JSON.stringify(settings)); } catch {}
    });
  }
}

function setPropertiesOpen(open, remember = true) {
  const width = board.clientWidth;
  byId("side-content").hidden = !open;
  document.querySelector("main").classList.toggle("side-collapsed", !open);
  const toggle = byId("toggle-properties");
  toggle.setAttribute("aria-expanded", String(open));
  toggle.setAttribute("aria-label", open ? "Collapse properties" : "Expand properties");
  toggle.textContent = open ? "›" : "‹";
  view.x += (board.clientWidth - width) / 2;
  setTransform();
  if (remember) {
    try { localStorage.setItem(propertiesOpenKey, String(open)); } catch {}
  }
}

function initializePanelLayout(refresh = true) {
  // Restore the layout before restoring workflow views, so their saved
  // coordinates are not shifted by the panel setters during startup.
  let panel, properties;
  try {
    panel = localStorage.getItem(dockPanelKey);
    properties = localStorage.getItem(propertiesOpenKey);
  } catch {}
  if (panel === "closed") setDockPanel(null, false, refresh);
  else if (Object.hasOwn(dockPanels, panel) && panel !== dockPanel) setDockPanel(panel, false, refresh);
  if (properties === "false") setPropertiesOpen(false, false);
  else if (properties === "true" && byId("side-content").hidden) setPropertiesOpen(true, false);
}

function initializePanelRail() {
  const rail = byId("panel-rail");
  for (const [key, [title, content, icon]] of Object.entries(dockPanels)) {
    const control = iconButton(title, icon, () => setDockPanel(dockPanel === key ? null : key), "panel-toggle");
    control.id = `panel-${key}`;
    control.dataset.panel = key;
    control.setAttribute("aria-controls", content);
    control.setAttribute("aria-expanded", String(dockPanel === key));
    control.append(element("span", "", title));
    rail.append(control);
  }
}

function initializePanelControls() {
  byId("toggle-library").onclick = () => {
    const previous = dockPanel;
    setDockPanel(null);
    byId(`panel-${previous}`)?.focus();
  };
  byId("toggle-properties").onclick = () => setPropertiesOpen(byId("side-content").hidden);
}
