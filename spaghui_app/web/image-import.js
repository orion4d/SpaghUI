"use strict";

const imagePicker = document.getElementById("image-file");
const assetUploads = new WeakMap();
const thumbnails = new WeakMap();
let imagePickerNode = null;
let imageMenu = null;

function pickImage(node) {
  importImage(node, null);
}

async function browseDirectory(node) {
  const tab = activeTab;
  try {
    const response = await request("/api/directory/pick", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: node.params.path, kind: node.type })
    });
    const { path } = await response.json();
    if (!path || !tabHasNode(tab, node)) return;
    const before = snapshot(tab);
    node.params.path = path;
    recordChange(before, tab);
    if (tab === activeTab) redraw();
  } catch (error) {
    notice(error.message, true);
  }
}

const imageBatchCounts = new WeakMap();

function imageBatchCountKey(node) {
  return JSON.stringify([node.params.path, node.params.include_subfolders,
    node.inputs.directory ? revision : null]);
}

function updateImageBatchCount(node, actions) {
  if (!actions) return;
  const state = imageBatchCounts.get(node);
  const current = state?.key === imageBatchCountKey(node) ? state : null;
  actions.querySelector(".image-batch-count-button").disabled = Boolean(current?.busy);
  actions.querySelector("output").textContent = current?.busy ? "Counting…"
    : current?.count === undefined ? "" : `${current.count} ${current.count === 1 ? "image" : "images"}`;
}

function renderImageBatchFolderActions(node) {
  const actions = element("div", "image-batch-folder-actions");
  const browse = button("Browse…", () => browseDirectory(node));
  browse.disabled = Boolean(node.inputs.directory);
  const count = iconButton("Count images", "M10 3 6 21m12-18-4 18M4 9h17M2 15h17", async () => {
    const tab = activeTab;
    const state = { key: imageBatchCountKey(node), busy: true };
    imageBatchCounts.set(node, state);
    updateImageBatchCount(node, actions);
    try {
      const response = await request("/api/image-batch/count", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workflow: workflow(), target: qualifyNode(node.id) }),
      });
      state.count = (await response.json()).count;
    } catch (error) {
      if (tab === activeTab && imageBatchCounts.get(node) === state && state.key === imageBatchCountKey(node)) {
        notice(error.message, true);
      }
    } finally {
      state.busy = false;
      if (tab === activeTab && nodeById(node.id) === node) {
        updateImageBatchCount(node, nodeCard(node.id)?.querySelector(".image-batch-folder-actions"));
      }
    }
  }, "image-batch-count-button");
  actions.append(browse, element("output"), count);
  updateImageBatchCount(node, actions);
  return actions;
}

async function importImage(node, file, tab = activeTab) {
  if (!file && assetUploads.has(node)) return;
  const token = {};
  assetUploads.set(node, token);
  const isCurrent = () => tabHasNode(tab, node) &&
    assetUploads.get(node) === token;
  if (file) notice(`Importing ${file.name}…`);
  try {
    const response = await request(file ? "/api/assets" : "/api/assets/pick", file ? {
      method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file
    } : { method: "POST" });
    const { asset, label = file?.name, directory } = await response.json();
    if (!asset || !isCurrent()) return;
    const before = snapshot(tab);
    Object.assign(node.params, { asset, label });
    if (directory) node.params.directory = directory;
    else delete node.params.directory;
    recordChange(before, tab);
    if (tab === activeTab) redraw();
    notice(`Imported ${label}.`);
  } catch (error) {
    if (isCurrent()) notice(error.message, true);
  } finally {
    if (assetUploads.get(node) === token) assetUploads.delete(node);
  }
}

imagePicker.addEventListener("change", () => {
  const file = imagePicker.files[0];
  if (file && imagePickerNode) importImage(imagePickerNode.node, file, imagePickerNode.tab);
  imagePicker.value = "";
  imagePickerNode = null;
});

function closeImageMenu() {
  imageMenu?.remove();
  imageMenu = null;
}

function openMaskPro(source, editor) {
  if (nodeById(source.id) !== source) return;
  if (!editor) {
    if (nodes.length >= 100) {
      notice("A workflow can contain up to 100 nodes.", true);
      return;
    }
    const before = snapshot();
    const bounds = nodeBounds(source);
    const x = snapCoordinate(bounds.x + bounds.width + 54);
    let y = snapCoordinate(bounds.y);
    // Keep the new card beside the source, below any nodes already in its way.
    const occupied = nodes.filter(item => !clusterPorts.has(item.type)).map(nodeBounds)
      .filter(box => box.x < x + 330 && box.x + box.width > x - 20)
      .sort((a, b) => a.y - b.y);
    for (const box of occupied) {
      if (box.y < y + 540 && box.y + box.height > y - 20) y = snapCoordinate(box.y + box.height + 36);
    }
    editor = newNode("orion4d_maskpro", x, y);
    editor.width = 310;
    editor.params.preview_mode = "rgba";
    editor.inputs = { image: source.id, mask: { node: source.id, port: "out_mask" } };
    nodes.push(editor);
    recordChange(before);
    redraw();
  } else if (editor.collapsed) {
    const before = snapshot();
    delete editor.collapsed;
    recordChange(before);
    redraw();
  }
  select(editor.id);
  // Keep the click synchronous so the browser allows the editor popup.
  const edit = nodeCard(editor.id)?.querySelector('[data-action="edit-mask"]');
  if (edit) edit.click();
  else notice("The MaskPro editor is unavailable.", true);
}

function openImageMenu(event, url, source) {
  event.preventDefault();
  closeImageMenu();
  closeNodeMenu();
  const menu = element("div", "node-menu image-menu");
  const copy = button("Copy Image", async () => {
    try {
      try {
        if (!navigator.clipboard?.write || !window.ClipboardItem) throw new Error();
        const png = request(url).then(response => response.blob());
        await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]);
      } catch {
        const asset = url === "/demo.png" ? "demo" : url.split("/")[3];
        await request(`/api/assets/${asset}/clipboard`, { method: "POST" });
      }
      notice("Image copied.");
    } catch (error) {
      notice(`Could not copy image · ${error.message}`, true);
    }
  });
  const open = element("a", "", "Open");
  open.href = url;
  open.target = "_blank";
  open.rel = "noopener";
  menu.append(copy, open);
  if (source.type === "source" && nodeWeb.has("orion4d_maskpro")) {
    const linked = nodes.filter(node => {
      const input = connection(node.inputs.image);
      return node.type === "orion4d_maskpro" && input?.node === source.id && input.port === "out";
    });
    if (linked.length <= 1) {
      menu.append(button("Open in MaskPro", () => openMaskPro(source, linked[0])));
    } else {
      linked.forEach((node, i) => menu.append(button(`Open in MaskPro ${i + 1}${node.title ? " · " + node.title : ""}`,
        () => openMaskPro(source, node))));
    }
  }
  menu.addEventListener("click", () => setTimeout(closeImageMenu, 0));
  document.body.append(menu);
  imageMenu = menu;
  setBoxPosition(menu, Math.min(event.clientX, innerWidth - menu.offsetWidth - 6),
    Math.min(event.clientY, innerHeight - menu.offsetHeight - 6));
  copy.focus();
}

function renderAsset(node) {
  const asset = node.params.asset;
  const imported = Boolean(asset && asset !== "demo");
  const src = imported ? `/api/assets/${encodeURIComponent(asset)}/preview` : "/demo.png";
  const label = summary(node);
  const panel = element("div", "asset-panel");
  const open = button("", () => { select(node.id); pickImage(node); }, "asset-preview");
  open.setAttribute("aria-label", `Import Image · ${label}`);
  open.title = "Drop an image or click to browse";
  let img = thumbnails.get(node);
  if (!img) {
    img = element("img");
    img.draggable = false;
    img.addEventListener("error", () => img.classList.add("unavailable"));
    img.addEventListener("load", () => img.classList.remove("unavailable"));
    thumbnails.set(node, img);
  }
  img.alt = label;
  open.append(element("span", "asset-fallback", asset === null ? "Drop an image" : "Preview unavailable"));
  if (asset !== null) {
    if (img.getAttribute("src") !== src) img.src = src;
    open.append(img);
    open.addEventListener("contextmenu", event => {
      if (img.naturalWidth) openImageMenu(event, imported ? `/api/assets/${encodeURIComponent(asset)}/image` : src, node);
    });
  }
  const filename = element("div", "asset-filename", label);
  filename.title = label;
  panel.append(open, filename, button("Upload from browser", () => {
    imagePickerNode = { node, tab: activeTab };
    imagePicker.click();
  }, "asset-hint browser-image-picker"));
  return panel;
}
