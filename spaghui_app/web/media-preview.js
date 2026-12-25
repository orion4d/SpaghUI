"use strict";

function renderInlinePreview(node) {
  const panel = element("div", "asset-panel");
  const tab = activeTab;
  const id = qualifyNode(node.id);
  const preview = tab.previews.get(id);
  const state = previewViews.get(node) ?? { zoom: 1, x: .5, y: .5 };
  previewViews.set(node, state);
  if (preview?.batch) {
    renderPreviewBatch(panel, tab, id, preview.batch, state);
    return panel;
  }
  if (preview?.url) {
    // The full-size image keeps the same address from one run to the next: the browser would
    // reuse the first one it loaded. The preview's own blob id makes the address unique.
    const original = preview.cached
      ? `${previewURL(tab, id, "image")}?v=${encodeURIComponent(preview.url.slice(preview.url.lastIndexOf("/") + 1))}`
      : null;
    const { frame, zoom } = zoomablePreview(preview.url, original, "Rendered image", state);
    const controls = element("div", "preview-controls");
    controls.append(zoom);
    if (preview.size) controls.append(element("div", "asset-filename", preview.size));
    panel.append(frame, controls);
  } else {
    const frame = element("div", "asset-preview inline-preview");
    frame.append(element("span", "asset-fallback",
      preview?.empty ? "The image batch is empty." : "Run the workflow to show the image."));
    panel.append(frame);
  }
  return panel;
}

function renderAudioPlayer(node, imported = false) {
  const panel = element("div", "asset-panel");
  const preview = imported
    ? { url: node.params.file ? `/api/audio/${encodeURIComponent(node.params.file)}/preview` : "" }
    : activeTab.previews.get(qualifyNode(node.id));
  if (!preview?.url) {
    if (!imported && node.inputs.audio) panel.append(button("Load preview", () => render(node.id)));
    else panel.append(element("span", "asset-hint", imported ? "Choose an audio file." : "Connect an audio output."));
    return panel;
  }
  const audio = element("audio", "node-audio");
  audio.controls = true;
  audio.preload = "metadata";
  audio.setAttribute("aria-label", imported ? "Play the imported audio" : "Play the audio result");
  const status = element("span", "asset-hint", preview.size ?? "");
  status.setAttribute("role", "status");
  status.hidden = !preview.size;
  audio.addEventListener("error", async () => {
    status.hidden = false;
    status.textContent = "Could not play this audio.";
    if (imported) {
      try { await request(preview.url, { headers: { Range: "bytes=0-0" } }); }
      catch (error) { status.textContent = error.message; }
    }
  }, { once: true });
  audio.src = preview.url;
  panel.append(audio, status);
  return panel;
}

function renderPreviewBatch(panel, tab, id, batch, state) {
  const pageSize = 9;
  let frame;
  const display = element("div", "batch-display");
  const controls = element("div", "batch-controls");
  const counter = element("span", "batch-counter");
  counter.setAttribute("aria-live", "polite");
  const go = direction => {
    const step = batch.grid ? pageSize : 1;
    const first = Math.floor(batch.index / step) * step;
    batch.index = Math.max(0, Math.min(batch.length - 1, first + direction * step));
    draw();
  };
  const previous = button("‹", () => go(-1));
  const next = button("›", () => go(1));
  const mode = button("", () => { batch.grid = !batch.grid; draw(); });
  controls.append(previous, counter, next, mode);
  panel.append(display, controls);
  batchNavigators.set(panel, direction => go(direction));
  display.addEventListener("dblclick", event => {
    if (event.target.closest(".preview-controls")) return;
    openPreviewFullscreen(previewURL(tab, id, "image", { ...batch }), `Image ${batch.index + 1} of ${batch.length}`,
      direction => {
        const index = Math.max(0, Math.min(batch.length - 1, batch.index + direction));
        if (index === batch.index) return null;
        batch.index = index;
        batch.grid = false;
        draw();
        return previewURL(tab, id, "image", { ...batch });
      });
  });
  panel.addEventListener("keydown", event => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    event.stopPropagation();
    if (event.key === "ArrowLeft" && !previous.disabled) go(-1);
    if (event.key === "ArrowRight" && !next.disabled) go(1);
  });

  function draw() {
    const first = Math.floor(batch.index / pageSize) * pageSize;
    const end = Math.min(first + pageSize, batch.length);
    if (frame) viewportResize.unobserve(frame);
    if (batch.grid) {
      frame = element("div", "asset-preview inline-preview");
      const grid = element("div", "batch-tiles");
      for (let index = first; index < end; index++) {
        const thumb = button("", () => {
          batch.index = index;
          batch.grid = false;
          draw();
          mode.focus();
        });
        thumb.setAttribute("aria-label", `View image ${index + 1} of ${batch.length}`);
        thumb.setAttribute("aria-current", String(index === batch.index));
        const image = element("img");
        image.src = previewURL(tab, id, "tile", { ...batch, index });
        image.alt = "";
        thumb.append(image);
        grid.append(thumb);
      }
      frame.append(grid);
      display.replaceChildren(frame);
      counter.textContent = `${first + 1}–${end} / ${batch.total ?? batch.length}`;
    } else {
      const item = { ...batch };
      const view = zoomablePreview(previewURL(tab, id, "thumbnail", item), previewURL(tab, id, "image", item),
        `Image ${item.index + 1} of ${item.length}`, state);
      frame = view.frame;
      const zoomRow = element("div", "preview-controls");
      zoomRow.append(view.zoom);
      display.replaceChildren(frame, zoomRow);
      counter.textContent = `${batch.index + 1} / ${batch.total ?? batch.length}`;
    }
    previous.disabled = batch.grid ? first === 0 : batch.index === 0;
    next.disabled = batch.grid ? end === batch.length : batch.index === batch.length - 1;
    previous.setAttribute("aria-label", batch.grid ? "Previous page" : "Previous image");
    next.setAttribute("aria-label", batch.grid ? "Next page" : "Next image");
    mode.textContent = batch.grid ? "Single" : "Grid";
    mode.setAttribute("aria-label", batch.grid ? "View selected image" : "Show thumbnail grid");
  }
  draw();
}

const previewViews = new WeakMap();
const batchNavigators = new WeakMap();

// Full-screen view of a preview image. ← → change image in a batch; Esc or double-click closes.
function openPreviewFullscreen(url, alt, navigate) {
  const overlay = element("div", "preview-fullscreen");
  const image = element("img");
  image.alt = alt;
  image.draggable = false;
  image.src = url;
  overlay.append(image);
  overlay.tabIndex = -1;
  overlay.title = "Double-click or press Esc to close";
  const close = () => {
    if (document.fullscreenElement === overlay) document.exitFullscreen().catch(() => {});
    overlay.remove();
  };
  overlay.addEventListener("dblclick", close);
  overlay.addEventListener("fullscreenchange", () => { if (document.fullscreenElement !== overlay) overlay.remove(); });
  overlay.addEventListener("keydown", event => {
    event.stopPropagation();
    if (event.key === "Escape") {
      event.preventDefault();
      close();
    } else if (navigate && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      event.preventDefault();
      const next = navigate(event.key === "ArrowLeft" ? -1 : 1);
      if (next) image.src = next;
    }
  });
  document.body.append(overlay);
  overlay.focus();
  overlay.requestFullscreen?.().catch(() => {});
}
const comparerViews = new WeakMap();
const viewportLayouts = new WeakMap();
const viewportResize = new ResizeObserver(entries => {
  for (const { target } of entries) viewportLayouts.get(target)?.();
});

function wheelZoomFactor(event, pageHeight) {
  const unit = event.deltaMode === 1 ? 32 : event.deltaMode === 2 ? pageHeight : 1;
  const amount = -.0009 * event.deltaY * unit;
  return Math.exp(Math.max(-.105, Math.min(.105, amount)));
}

function imageViewport(frame, state, getImages, { label, align, loadOriginal } = {}) {
  frame.classList.add("image-viewport");
  frame.title = "Scroll to zoom. Use the Hand tool or hold Shift and drag to pan.";
  const controls = element("div", "image-zoom");
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", label);
  const minus = button("−", () => zoomAt(1 / 1.25));
  const plus = button("＋", () => zoomAt(1.25));
  minus.title = minus.ariaLabel = "Zoom out";
  plus.title = plus.ariaLabel = "Zoom in";
  const level = element("span", "image-zoom-scale", "100%");
  level.title = "Zoom relative to fit";
  const fit = button("Fit", () => {
    Object.assign(state, { zoom: 1, x: .5, y: .5 });
    layout();
  });
  fit.title = "Reset zoom and center the view";
  const hand = iconButton("Hand tool", "M18 11V7a1.5 1.5 0 0 0-3 0v4m0-4V5a1.5 1.5 0 0 0-3 0v6m0-6V4a1.5 1.5 0 0 0-3 0v9l-2-2a1.8 1.8 0 0 0-2.6 2.5l4.3 5.2A6 6 0 0 0 13.3 21H15a6 6 0 0 0 6-6v-4a1.5 1.5 0 0 0-3 0", () => {
    state.hand = !state.hand;
    layout();
  }, "image-hand");
  hand.title = "Hand tool · Drag to pan the image";
  controls.append(minus, level, plus, fit, hand);

  function geometry() {
    const images = getImages();
    const viewportWidth = frame.clientWidth;
    const viewportHeight = frame.clientHeight;
    if (images.some(image => !image.naturalWidth) || !viewportWidth || !viewportHeight) return null;
    let width = Math.max(...images.map(image => image.naturalWidth));
    let height = Math.max(...images.map(image => image.naturalHeight));
    const aligned = align?.();
    if (aligned) {
      const reference = images.reduce((largest, image) => image.naturalWidth * image.naturalHeight >
        largest.naturalWidth * largest.naturalHeight ? image : largest);
      ({ naturalWidth: width, naturalHeight: height } = reference);
    }
    const fitted = Math.min(viewportWidth / width, viewportHeight / height);
    return { images, aligned, width, height, viewportWidth, viewportHeight, fitted, maxZoom: Math.max(8, 2 / fitted) };
  }

  function layout() {
    const bounds = geometry();
    frame.classList.toggle("has-image-geometry", Boolean(bounds));
    hand.setAttribute("aria-pressed", String(Boolean(state.hand)));
    hand.disabled = !bounds;
    if (!bounds) {
      frame.classList.remove("hand-pan");
      minus.disabled = plus.disabled = fit.disabled = true;
      return;
    }
    const { images, aligned, width, height, viewportWidth, viewportHeight, fitted, maxZoom } = bounds;
    state.zoom = Math.min(state.zoom, maxZoom);
    minus.disabled = fit.disabled = state.zoom === 1;
    plus.disabled = state.zoom >= maxZoom;
    const scale = fitted * state.zoom;
    const marginX = Math.min(.5, viewportWidth / (2 * width * scale));
    const marginY = Math.min(.5, viewportHeight / (2 * height * scale));
    frame.classList.toggle("hand-pan", Boolean(state.hand) && (marginX < .5 || marginY < .5));
    state.x = Math.max(marginX, Math.min(1 - marginX, state.x));
    state.y = Math.max(marginY, Math.min(1 - marginY, state.y));
    for (const image of images) {
      const fitScale = aligned ? Math.min(width / image.naturalWidth, height / image.naturalHeight) : 1;
      const w = image.naturalWidth * scale * fitScale;
      const h = image.naturalHeight * scale * fitScale;
      Object.assign(image.style, { width: w + "px", height: h + "px",
        left: (viewportWidth - w) / 2 + (.5 - state.x) * width * scale + "px",
        top: (viewportHeight - h) / 2 + (.5 - state.y) * height * scale + "px" });
    }
    level.textContent = Math.round(state.zoom * 100) + "%";
    if (state.zoom > 1) loadOriginal?.();
  }

  function zoomAt(factor, x = .5, y = .5) {
    const bounds = geometry();
    if (!bounds) return;
    const next = Math.max(1, Math.min(bounds.maxZoom, state.zoom * factor));
    const delta = (1 / state.zoom - 1 / next) / bounds.fitted;
    state.x += (x - .5) * bounds.viewportWidth * delta / bounds.width;
    state.y += (y - .5) * bounds.viewportHeight * delta / bounds.height;
    state.zoom = next;
    layout();
  }

  frame.addEventListener("wheel", event => {
    event.preventDefault();
    event.stopPropagation();
    const rect = frame.getBoundingClientRect();
    zoomAt(wheelZoomFactor(event, rect.height),
      (event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height);
  }, { passive: false });

  let pan = null;
  frame.addEventListener("pointerdown", event => {
    const wantsPan = event.button === 1 || (event.button === 0 && (state.hand || event.shiftKey));
    if (pan || !wantsPan || state.zoom <= 1 || spaceDown || eyedropper || event.altKey || event.ctrlKey) return;
    const bounds = geometry();
    if (!bounds) return;
    event.preventDefault();
    event.stopPropagation();
    const rect = frame.getBoundingClientRect();
    const scale = bounds.fitted * state.zoom;
    pan = { id: event.pointerId, left: event.clientX, top: event.clientY, x: state.x, y: state.y,
      perX: bounds.viewportWidth / (rect.width * bounds.width * scale),
      perY: bounds.viewportHeight / (rect.height * bounds.height * scale) };
    frame.setPointerCapture(event.pointerId);
    frame.classList.add("panning");
  }, true);
  frame.addEventListener("pointermove", event => {
    if (event.pointerId !== pan?.id) return;
    state.x = pan.x - (event.clientX - pan.left) * pan.perX;
    state.y = pan.y - (event.clientY - pan.top) * pan.perY;
    layout();
  });
  frame.addEventListener("lostpointercapture", () => { pan = null; frame.classList.remove("panning"); });
  viewportLayouts.set(frame, layout);
  viewportResize.observe(frame);
  layout();
  return { controls, layout };
}

function zoomablePreview(source, original, alt, state) {
  const frame = element("div", "asset-preview inline-preview");
  let image = element("img");
  image.alt = alt;
  image.draggable = false;
  frame.append(image);
  const fullscreen = original ?? source;
  frame.addEventListener("dblclick", () => {
    if (!frame.closest(".batch-display")) openPreviewFullscreen(fullscreen, alt);
  });

  const viewport = imageViewport(frame, state, () => [image], {
    label: "Preview zoom",
    loadOriginal() {
      if (!original) return;
      const full = element("img");
      full.alt = alt;
      full.draggable = false;
      full.addEventListener("load", () => {
        if (!frame.isConnected) return;
        image.replaceWith(full);
        image = full;
        viewport.layout();
      }, { once: true });
      full.src = original;
      original = null;
    },
  });
  image.addEventListener("load", viewport.layout);
  image.src = source;
  return { frame, zoom: viewport.controls };
}

function comparisonImageUrl(image) {
  return typeof image === "string" ? `data:image/png;base64,${image}` : URL.createObjectURL(image);
}

function releasePreview(preview) {
  if (preview?.url) URL.revokeObjectURL(preview.url);
  for (const url of preview?.comparison ?? []) {
    if (url.startsWith("blob:")) URL.revokeObjectURL(url);
  }
}

function renderImageComparison(node) {
  const result = activeTab.previews.get(qualifyNode(node.id))?.comparison;
  const panel = element("div", "asset-panel");
  const frame = element("div", "asset-preview comparer-stage");
  panel.append(frame);
  if (!result) {
    if (node.inputs.image_a && node.inputs.image_b) {
      const run = button("Run comparison", () => render(node.id));
      run.disabled = Boolean(nodeMode(node));
      frame.append(run);
    } else {
      frame.append(element("span", "asset-fallback", "Connect Image A and Image B."));
    }
    return panel;
  }
  const state = comparerViews.get(node) ?? { split: 50, mode: "slide", swap: false, showB: false,
    zoom: 1, x: .5, y: .5 };
  comparerViews.set(node, state);
  const layers = [];
  const images = [];
  for (const index of result.keys()) {
    const layer = element("div", "comparer-layer");
    const image = element("img");
    image.alt = index ? "Image B" : "Image A";
    image.draggable = false;
    images.push(image);
    layers.push(layer);
    layer.append(image);
    frame.append(layer);
  }
  const slider = element("input", "comparer-slider");
  slider.type = "range";
  slider.max = "100";
  slider.value = state.split;
  slider.setAttribute("aria-label", "Divider between images A and B");
  const divider = element("span", "comparer-divider");
  const toggle = button("", () => {
    state.showB = !state.showB;
    update();
  }, "comparer-toggle");
  const mode = button("", () => {
    state.mode = state.mode === "slide" ? "toggle" : "slide";
    update();
  });
  const swap = button("Swap A and B", () => {
    state.swap = !state.swap;
    update();
  });
  const controls = element("div", "comparer-controls");
  const status = element("span", "asset-hint");
  const viewport = imageViewport(frame, state, () => images, {
    label: "Comparison zoom", align: () => node.alignImages === true,
  });
  const align = button("Match size", () => {
    const before = snapshot();
    if (node.alignImages) delete node.alignImages;
    else node.alignImages = true;
    align.setAttribute("aria-pressed", String(node.alignImages === true));
    viewport.layout();
    recordChange(before);
  });
  align.title = "Align the images to a common size while preserving their aspect ratios";
  align.setAttribute("aria-pressed", String(node.alignImages === true));
  controls.append(mode, swap, align, viewport.controls, status);
  for (const [index, image] of images.entries()) {
    image.addEventListener("load", viewport.layout);
    image.src = result[index];
  }

  function update() {
    const wipe = state.mode === "slide";
    const showing = state.showB !== state.swap;
    frame.style.setProperty("--split", `${wipe ? state.split : state.showB ? 0 : 100}%`);
    slider.hidden = divider.hidden = !wipe;
    toggle.hidden = wipe;
    mode.textContent = wipe ? "Slider" : "Toggle";
    mode.setAttribute("aria-label", wipe ? "Switch to toggle mode" : "Switch to slider mode");
    toggle.setAttribute("aria-label", showing ? "Show image A" : "Show image B");
    for (const [index, layer] of layers.entries()) {
      layer.classList.toggle("comparer-a", Boolean(index) === state.swap);
      layer.classList.toggle("comparer-b", Boolean(index) !== state.swap);
    }
    status.textContent = wipe ? (state.swap ? "B / A" : "A / B") : (showing ? "Image B" : "Image A");
  }
  slider.addEventListener("input", () => {
    state.split = Number(slider.value);
    update();
  });
  update();
  frame.append(divider, slider, toggle);
  panel.append(controls);
  return panel;
}

function renderPreviewExport(node) {
  const action = iconButton("Export this preview as PNG", "M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
    () => render(node.id, true, "out"), "node-export");
  action.disabled = !activeTab.previews.get(qualifyNode(node.id))?.url;
  return action;
}

function previewURL(tab, id, variant, item) {
  const path = `/api/previews/${tab.root.cacheId}/${id}/${variant}`;
  return item ? `${path}?${new URLSearchParams({ index: item.index,
    ...(item.revision ? { revision: item.revision } : {}) })}` : path;
}

function batchFrom(response) {
  const length = Number(response.headers.get("X-Series-Length"));
  const revision = response.headers.get("X-Preview-Revision");
  const total = Number(response.headers.get("X-Series-Total")) || length;
  const index = Number(response.headers.get("X-Preview-Index")) || 0;
  if (revision && Number.isSafeInteger(length) && length > 0 && total > 1) {
    return { length, total, revision, index, grid: true };
  }
}

async function readCachedPreview(tab, id, { save = false, view = false, latest = false, port = "out" } = {}) {
  const cacheId = tab.root.cacheId;
  const isMask = port === "out_mask";
  const variant = save ? (isMask ? "mask" : "image") : (isMask ? "mask-thumbnail" : "thumbnail");
  const previous = tab.previews.get(id);
  const item = latest ? { index: -1 } : !isMask && (save || view) && previous?.batch ? { ...previous.batch } : null;
  const response = await request(previewURL(tab, id, variant, item));
  const image = await response.blob();
  if (!tabs.includes(tab) || tab.root.cacheId !== cacheId) return;
  if (save) {
    const name = item ? `spaghui-preview-${item.index + 1}.png`
      : isMask ? "spaghui-mask.png" : "spaghui-preview.png";
    download(image, name);
    notice("Cached PNG exported.");
    return;
  }
  if (tab.previews.get(id) !== previous) return;
  const dimensions = response.headers.get("X-Image-Size")?.replace("x", "×");
  const batch = batchFrom(response);
  if (batch && latest) batch.grid = false;
  const size = batch ? `${dimensions} · ${batch.index + 1} / ${batch.total}` : dimensions;
  if (!isMask && (!batch || batch.revision !== previous?.batch?.revision ||
      batch.length !== previous?.batch?.length || latest)) {
    releasePreview(previous);
    tab.previews.set(id, { url: URL.createObjectURL(image), size, batch, cached: true });
  }
  if (view) {
    if (tab.viewer?.url) URL.revokeObjectURL(tab.viewer.url);
    tab.viewer = { node: id, port, url: URL.createObjectURL(image), size, image: true };
  }
}

async function restoreCachedPreviews(tab, targets = null) {
  const cacheId = tab.root.cacheId;
  const restore = async () => {
    if (!tabs.includes(tab) || tab.root.cacheId !== cacheId) return;
    const entries = [...graphNodes(tab.root)].filter(({ id, node }) =>
      definitions[node.type]?.editor === "preview" && (!targets || targets.get(id) === node.type));
    if (!entries.length) return;
    await Promise.allSettled(entries.map(({ id }) => readCachedPreview(tab, id)));
    if (tab === activeTab && tab.previews.size) redraw();
  };
  const refresh = (tab.previewRefresh ?? Promise.resolve()).then(restore, restore);
  tab.previewRefresh = refresh;
  try {
    await refresh;
  } finally {
    if (tab.previewRefresh === refresh) delete tab.previewRefresh;
  }
}

function renderPreviewCacheActions(node) {
  const controls = element("div", "node-local-actions");
  const cacheAction = async paste => {
    const tab = activeTab;
    const id = qualifyNode(node.id);
    try {
      if (paste) {
        const items = await navigator.clipboard.read();
        const item = items.find(entry => entry.types.some(type => type.startsWith("image/")));
        if (!item) throw new Error("The clipboard does not contain an image.");
        const body = await item.getType(item.types.find(type => type.startsWith("image/")));
        await request(previewURL(tab, id, "paste"), { method: "POST", body,
          headers: { "Content-Type": "application/octet-stream" } });
        await readCachedPreview(tab, id);
      } else {
        await request(previewURL(tab, id, "clear"), { method: "POST" });
        const old = tab.previews.get(id);
        if (old?.url) URL.revokeObjectURL(old.url);
        tab.previews.delete(id);
        if (tab.viewer?.node === id) {
          if (tab.viewer.url) URL.revokeObjectURL(tab.viewer.url);
          tab.viewer = null;
        }
      }
      if (tab === activeTab) { redraw(); updateViewer(tab); }
      notice(paste ? "Image pasted into the preview cache." : "Preview cache cleared.");
    } catch (error) { notice(error.message, true); }
  };
  controls.append(button("Paste image", () => cacheAction(true)), button("Clear cache", () => cacheAction(false)));
  return controls;
}
