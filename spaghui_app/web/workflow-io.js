"use strict";

const saveDialog = document.getElementById("save-dialog");
const workflowName = document.getElementById("workflow-name");
let saveTab = null;
let saveConflict = null;

async function openWorkflowFile(file, dropped = false) {
  if (!file) return;
  if (workflowImageFile(file)) return openWorkflowImage(file, dropped);
  if (file.size > 512 * 1024) throw new Error("Workflow file size is limited to 512 KB.");
  const bytes = await file.arrayBuffer();
  const label = file.name.replace(/\.json$/i, "");
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const version = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("");
  showWorkflow(JSON.parse(new TextDecoder().decode(bytes)), label, version, "", dropped);
}

const workflowImageFile = file => /\.(png|jpe?g|webp|tiff?)$/i.test(file.name);

function showWorkflow(data, label, version = null, folder = "", dropped = false) {
  const restored = restoreWorkflow(data);
  restored.cacheId ??= version ?? crypto.randomUUID().replaceAll("-", "");
  let tab;
  if (!activeTab.path.length && !nodes.length && !groups.length && revision === 0 && tabs.length === 1 && !activeRun) {
    tab = activeTab;
    activeTab.label = label;
    activeTab.snapshot = JSON.stringify(restored);
    activeTab.root = activeTab.canvas = restored;
    ({ nodes, groups } = restored);
    revision++;
    renderTabs();
    redraw();
    fit();
    restoreCachedPreviews(tab);
  } else tab = addTab(label, restored);
  if (version) tab.saved = { name: label.normalize("NFC"), version, folder };
  tab.protectedOriginal = hasUnknownSchema(restored);
  renderTabs();
  if (tab.protectedOriginal) notice(unknownSchemaMessage, true);
  else notice(`Opened workflow ${label}.`);
  if (dropped) window.dispatchEvent(new Event("spaghui:workflow-dropped"));
  else window.dispatchEvent(new Event("spaghui:workflow-opened"));
}

async function openWorkflowImage(file, dropped = false) {
  const response = await request("/api/workflows/image", {
    method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file
  });
  const { workflow: embedded } = await response.json();
  showWorkflow(embedded, file.name.replace(/\.[^.]+$/, ""), null, "", dropped);
}

function openSaveDialog() {
  if (activeTab.protectedOriginal || hasUnknownSchema(workflow())) {
    notice(unknownSchemaMessage, true);
    return;
  }
  saveTab = activeTab;
  workflowName.value = saveTab.label;
  byId("workflow-destination").value = saveTab.saved?.folder ?? workflowFolder;
  resetSaveDialog();
  saveDialog.showModal();
  workflowName.select();
}

function resetSaveDialog() {
  saveConflict = null;
  byId("save-confirm").textContent = "Save";
  const folder = byId("workflow-destination").value.trim();
  byId("save-feedback").textContent = `Destination · workflow/${folder}`;
}

function initializeWorkflowSaveDialog() {
  byId("save-form").addEventListener("submit", async event => {
    event.preventDefault();
    const submit = byId("save-confirm");
    if (submit.disabled) return;
    const tab = saveTab;
    const graph = workflow(tab);
    if (tab.protectedOriginal || hasUnknownSchema(graph)) {
      byId("save-feedback").textContent = unknownSchemaMessage;
      return;
    }
    const snapshot = JSON.stringify(graph);
    const name = workflowName.value;
    const destination = byId("workflow-destination");
    const folder = destination.value.trim();
    const enteredName = name.trim().replace(/\.json$/i, "").trimEnd().normalize("NFC");
    const expected = saveConflict?.version ?? (tab.saved?.name === enteredName && tab.saved.folder === folder ? tab.saved.version : undefined);
    submit.disabled = byId("save-cancel").disabled = workflowName.disabled = destination.disabled = true;
    try {
      const response = await fetch("/api/workflows", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, folder, workflow: cleanSessionGraph(graph), expected })
      });
      const result = await response.json();
      if (response.status === 409) {
        saveConflict = result;
        submit.textContent = "Replace";
        byId("save-feedback").textContent = `“${result.name}.json” already exists. Replace it or choose a different name.`;
        return;
      }
      if (!response.ok) throw new Error(result.error || "Unable to save.");
      tab.label = result.name;
      tab.saved = result;
      tab.snapshot = snapshot;
      saveDialog.close();
      renderTabs();
      if (dockPanel === "workflows") refreshSavedWorkflows();
      notice(`Saved workflow to ${result.path}.`);
    } catch (error) {
      byId("save-feedback").textContent = error.message;
    } finally {
      submit.disabled = byId("save-cancel").disabled = workflowName.disabled = destination.disabled = false;
    }
  });
  workflowName.addEventListener("input", resetSaveDialog);
  byId("workflow-destination").addEventListener("input", resetSaveDialog);
  byId("save-cancel").onclick = () => saveDialog.close();
  saveDialog.addEventListener("cancel", event => { if (byId("save-confirm").disabled) event.preventDefault(); });
}

function download(blob, name) {
  const link = element("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
}

function dataURL(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

async function captureWorkflowCanvas() {
  const { clientWidth: width, clientHeight: height } = board;
  if (!width || !height) throw new Error("Open the workflow canvas before exporting.");
  const copied = board.cloneNode(true);
  copied.style.cssText = `position:relative;width:${width}px;height:${height}px;margin:0`;
  const wrapper = element("div");
  const root = getComputedStyle(document.documentElement);
  wrapper.style.font = root.font;
  wrapper.style.color = root.color;
  for (const property of root) {
    if (property.startsWith("--")) wrapper.style.setProperty(property, root.getPropertyValue(property));
  }
  const style = element("style");
  style.textContent = [...document.styleSheets].flatMap(sheet => [...sheet.cssRules].map(rule => rule.cssText)).join("\n");
  wrapper.append(style, copied);
  const originals = board.querySelectorAll("img, canvas, input, select, textarea");
  const clones = copied.querySelectorAll("img, canvas, input, select, textarea");
  const imageSources = [];
  for (const [index, source] of [...originals].entries()) {
    const target = clones[index];
    if (source instanceof HTMLImageElement) {
      const url = source.currentSrc || source.src;
      if (!url || !source.naturalWidth) { target.remove(); continue; }
      imageSources.push([target, url]);
    } else if (source instanceof HTMLCanvasElement) {
      const image = element("img");
      image.className = target.className;
      image.width = source.clientWidth;
      image.height = source.clientHeight;
      image.src = source.toDataURL();
      target.replaceWith(image);
    } else if (source instanceof HTMLInputElement) {
      if (source.type !== "password" && source.type !== "file") target.setAttribute("value", source.value);
      else target.removeAttribute("value");
      target.toggleAttribute("checked", source.checked);
    } else if (source instanceof HTMLTextAreaElement) {
      target.textContent = source.value;
    } else {
      for (const [position, option] of [...target.options].entries()) {
        option.toggleAttribute("selected", source.options[position].selected);
      }
    }
  }
  const images = new Map();
  for (const [target, url] of imageSources) {
    if (!images.has(url)) images.set(url, await dataURL(await (await fetch(url)).blob()));
    target.src = images.get(url);
  }
  copied.querySelectorAll(".wire.pending, #marquee, .duplicate-ghost").forEach(item => item.remove());
  const content = new XMLSerializer().serializeToString(wrapper);
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><foreignObject width="100%" height="100%">${content}</foreignObject></svg>`;
  const image = new Image();
  image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  await image.decode();
  const canvas = element("canvas");
  const scale = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(24_000_000 / (width * height)));
  canvas.width = Math.floor(width * scale);
  canvas.height = Math.floor(height * scale);
  canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/png").split(",")[1];
}

async function exportWorkflow(png) {
  const tab = activeTab;
  const graph = cleanSessionGraph(workflow(tab));
  const sanitizedCopy = tab.protectedOriginal || hasUnknownSchema(graph);
  byId("workflow-export").hidePopover();
  const button = byId("export-workflow");
  button.disabled = true;
  try {
    const image = png ? await captureWorkflowCanvas() : undefined;
    const response = await request(`/api/workflows/export${png ? "-image" : ""}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ workflow: graph, image }),
    });
    download(await response.blob(), `${tab.label.replace(/[<>:"/\\|?*]/g, "_")}${sanitizedCopy ? "-sanitized" : ""}.${png ? "png" : "json"}`);
    notice(sanitizedCopy ? "Sanitized copy exported. Original unchanged." : png ? "Canvas PNG exported." : "Workflow JSON exported.");
  } catch (error) { notice(error.message, true); }
  finally { button.disabled = false; }
}
