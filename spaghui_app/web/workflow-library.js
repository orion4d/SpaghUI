"use strict";

const workflowMime = "application/x-orion4d-workflow";
let workflowMenu = null;
let savedWorkflows = [];
let workflowFolders = [];
let workflowFolder = "";
let workflowListing = 0;

function parentWorkflowFolder() {
  return workflowFolder ? workflowFolder.split("/").slice(0, -1).join("/") : null;
}

function draggedWorkflow(transfer) {
  try {
    const file = JSON.parse(transfer.getData(workflowMime));
    if (typeof file?.name === "string" && typeof file.folder === "string") return file;
  } catch {
    // Data from another drag source may not have a valid workflow reference.
  }
  return null;
}

function allowWorkflowMove(target, destinationFolder) {
  target.addEventListener("dragover", event => {
    if (!event.dataTransfer.types.includes(workflowMime) || destinationFolder() === null) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    target.classList.add("workflow-drop-target");
  });
  target.addEventListener("dragleave", event => {
    if (!target.contains(event.relatedTarget)) target.classList.remove("workflow-drop-target");
  });
  target.addEventListener("drop", event => {
    target.classList.remove("workflow-drop-target");
    if (!event.dataTransfer.types.includes(workflowMime)) return;
    event.preventDefault();
    const workflow = draggedWorkflow(event.dataTransfer);
    const destination = destinationFolder();
    if (workflow && destination !== null && workflow.folder !== destination) {
      manageSavedWorkflow("move", workflow.name, { folder: workflow.folder, destination });
    }
  });
}

function closeWorkflowMenu() {
  workflowMenu?.remove();
  workflowMenu = null;
}

function openWorkflowMenu(event, name, folder, rename) {
  closeWorkflowMenu();
  const menu = element("div", "workflow-menu");
  menu.setAttribute("role", "group");
  menu.setAttribute("aria-label", `Actions for ${name}`);
  menu.append(
    button("Rename", () => { closeWorkflowMenu(); rename(); }),
    button("Duplicate", () => { closeWorkflowMenu(); manageSavedWorkflow("copy", name, { folder }); }),
    button("Delete", () => { closeWorkflowMenu(); manageSavedWorkflow("delete", name, { folder }); }),
  );
  workflowMenu = menu;
  placeContextMenu(event, menu);
}

function renderSavedWorkflows() {
  closeWorkflowMenu();
  const query = byId("workflow-search").value.trim().toLocaleLowerCase();
  const names = savedWorkflows.filter(name => name.toLocaleLowerCase().includes(query));
  const list = byId("saved-workflows");
  const folder = workflowFolder;
  byId("workflow-folder").textContent = `workflow/${folder}`;
  byId("workflow-folder-up").disabled = !folder;
  const rows = workflowFolders.filter(name => name.toLocaleLowerCase().includes(query)).map(name => {
    const row = element("div", "workflow-library-row");
    const path = [folder, name].filter(Boolean).join("/");
    const item = button("▸ " + name, () => refreshSavedWorkflows(path), "saved-workflow");
    item.title = `Open ${name} or drop a workflow here`;
    allowWorkflowMove(item, () => path);
    const remove = button("×", () => manageSavedWorkflow("delete-folder", name, { folder }));
    remove.title = remove.ariaLabel = "Delete folder " + name;
    row.append(item, remove);
    return row;
  });
  rows.push(...names.map(name => {
    const row = element("div", "workflow-library-row");
    const item = element("button", "saved-workflow workflow-file", name);
    item.type = "button";
    item.draggable = true;
    item.title = `${name}\nDrag onto the canvas to open. Double-click to rename.`;
    const rename = () => editGraphLabel(item, name, 125, newName => manageSavedWorkflow("rename", name, { folder, newName }));
    item.addEventListener("dblclick", rename);
    item.addEventListener("contextmenu", event => openWorkflowMenu(event, name, folder, rename));
    item.addEventListener("keydown", event => {
      if (event.key === "F2") { event.preventDefault(); rename(); }
      if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) openWorkflowMenu(event, name, folder, rename);
    });
    item.addEventListener("dragstart", event => {
      closeWorkflowMenu();
      event.dataTransfer.setData(workflowMime, JSON.stringify({ name, folder }));
      event.dataTransfer.effectAllowed = "copyMove";
    });
    item.addEventListener("dragend", () => {
      highlightDrop(null);
      for (const target of document.querySelectorAll(".workflow-drop-target")) target.classList.remove("workflow-drop-target");
    });
    row.append(item);
    return row;
  }));
  list.replaceChildren(...(rows.length ? rows : [element("p", "hint", query ? "No matching workflows." : "No saved workflows.")]));
}

async function refreshSavedWorkflows(folder = workflowFolder) {
  const refresh = byId("refresh-workflows");
  const sequence = ++workflowListing;
  refresh.disabled = true;
  try {
    const response = await request("/api/workflows?" + new URLSearchParams({ folder }));
    const data = await response.json();
    if (sequence !== workflowListing) return;
    workflowFolder = data.folder;
    workflowFolders = data.folders;
    savedWorkflows = data.workflows;
    renderSavedWorkflows();
  } catch (error) {
    notice(error.message, true);
  } finally {
    if (sequence === workflowListing) refresh.disabled = false;
  }
}

async function manageSavedWorkflow(action, name = "", { folder = workflowFolder, newName, destination } = {}) {
  const payload = { action, folder, name, newName, destination };
  if (action === "create-folder") {
    payload.name = window.prompt("New folder name");
    if (payload.name === null) return;
  } else if (action === "copy") {
    payload.newName = window.prompt("Name of the copied workflow", name + " copy");
    if (payload.newName === null) return;
  } else if ((action === "delete" || action === "delete-folder") && !window.confirm(action === "delete-folder"
    ? `Delete folder “${name}” and everything inside it?` : `Delete workflow “${name}”?`)) return;
  try {
    const response = await request("/api/workflows/manage", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    const result = await response.json();
    const deletedFolder = [folder, name].filter(Boolean).join("/");
    for (const tab of tabs) {
      if (!tab.saved) continue;
      const matches = tab.saved.folder === folder && tab.saved.name === name;
      if (matches && action === "rename") tab.label = result.name;
      if (matches && (action === "rename" || action === "move")) tab.saved = { ...tab.saved, ...result };
      if ((matches && action === "delete") || (action === "delete-folder" &&
          (tab.saved.folder === deletedFolder || tab.saved.folder.startsWith(deletedFolder + "/")))) tab.saved = null;
    }
    renderTabs();
    await refreshSavedWorkflows();
    notice(action === "move" ? `Moved “${name}” to workflow/${result.folder}.` : "Workflow library updated.");
  } catch (error) { notice(error.message, true); }
}

async function openSavedWorkflow(name, folder, dropped = false, guard = null) {
  const existing = tabs.find(tab => tab.saved?.name === name && tab.saved.folder === folder);
  if (existing) {
    switchTab(existing);
    if (dropped) window.dispatchEvent(new Event("spaghui:workflow-dropped"));
    else window.dispatchEvent(new Event("spaghui:workflow-opened"));
    return;
  }
  try {
    const response = await request(`/api/workflows?${new URLSearchParams({ name, folder })}`);
    const entry = await response.json();
    if (guard) guard();
    const opened = tabs.find(tab => tab.saved?.name === entry.name && tab.saved.folder === entry.folder);
    if (opened) {
      switchTab(opened);
      if (dropped) window.dispatchEvent(new Event("spaghui:workflow-dropped"));
      else window.dispatchEvent(new Event("spaghui:workflow-opened"));
    }
    else showWorkflow(entry.workflow, entry.name, entry.version, entry.folder, dropped);
  } catch (error) {
    if (guard) throw error;
    notice(error.message, true);
  }
}
