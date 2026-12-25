"use strict";

function updateViewer(tab) {
  const view = tab.viewer;
  const preview = byId("preview");
  const value = byId("preview-value");
  const audio = byId("preview-audio");
  byId("preview-placeholder").hidden = Boolean(view);
  audio.hidden = !view?.audio;
  if (view?.audio) audio.src = view.url;
  else if (audio.hasAttribute("src")) { audio.removeAttribute("src"); audio.load(); }
  preview.hidden = !view?.url || Boolean(view.audio);
  if (view?.url && !view.audio) preview.src = view.url;
  else preview.removeAttribute("src");
  value.hidden = !view || Boolean(view.url);
  if (view && !view.url) {
    value.textContent = displayValue(view.value);
  }
  byId("size").textContent = view?.size ?? "";
  const panel = byId("timings");
  panel.replaceChildren();
  for (const timing of tab.timings) {
    const row = element("div", "metric");
    row.append(element("span", "", timing.name),
      element("span", "", timing.cached ? "Cached" : `${timing.ms.toFixed(2)} ms`));
    panel.append(row);
  }
}

async function viewJobResult(job) {
  const tab = activeTab;
  try {
    const status = await (await request(`/api/runs/${job.id}`)).json();
    if (!status.targets.length) throw new Error("This job's result has expired.");
    const response = await request(`/api/runs/${job.id}/result/${encodeURIComponent(status.targets[0])}`);
    const type = response.headers.get("Content-Type") ?? "";
    let view;
    if (type.startsWith("multipart/form-data")) {
      const result = await response.formData();
      view = { url: comparisonImageUrl(result.get("a")), image: true };
    } else if (type.startsWith("application/json")) {
      const result = await response.json();
      view = result.comparison ? { url: comparisonImageUrl(result.comparison[0]), image: true }
        : { value: result.value };
    } else {
      const data = await response.blob();
      const size = response.headers.get("X-Image-Size")?.replace("x", "×") ?? response.headers.get("X-Audio-Info");
      view = { url: URL.createObjectURL(data), size, audio: type.startsWith("audio/"), image: type.startsWith("image/") };
    }
    if (!tabs.includes(tab)) { if (view.url) URL.revokeObjectURL(view.url); return; }
    if (tab.viewer?.url) URL.revokeObjectURL(tab.viewer.url);
    tab.viewer = view;
    if (activeTab === tab) updateViewer(tab);
    byId("job-queue").hidePopover();
  } catch (error) { notice(error.message, true); }
}

async function refreshRunPreviews(run, status) {
  const current = () => tabs.includes(run.tab) && run.tab.root.cacheId === run.cacheId;
  if (!run.previewTypes || !current()) return;
  await run.tab.previewRefresh;
  if (!current()) return;
  const present = new Map([...graphNodes(run.tab.root)].map(({ id, node }) => [id, node.type]));
  run.previewVersions ??= new Map();
  let changed = false;
  for (const [id, version] of Object.entries(status.previews ?? {})) {
    if (run.previewVersions.get(id) === version || present.get(id) !== run.previewTypes.get(id)) continue;
    const editor = definitions[present.get(id)]?.editor;
    try {
      if (editor === "preview") {
        await readCachedPreview(run.tab, id, { latest: true, view: true });
      } else if (editor === "image-compare") {
        const response = await request(`/api/runs/${run.id}/result/${encodeURIComponent(id)}`);
        const data = await response.formData();
        if (!current()) return;
        releasePreview(run.tab.previews.get(id));
        run.tab.previews.set(id, { comparison: [data.get("a"), data.get("b")].map(comparisonImageUrl) });
      } else if (editor === "display") {
        const response = await request(`/api/runs/${run.id}/result/${encodeURIComponent(id)}`);
        if (!(response.headers.get("Content-Type") ?? "").includes("application/json")) continue;
        const payload = await response.json();
        if (!current()) return;
        const length = response.headers.get("X-Series-Length");
        releasePreview(run.tab.previews.get(id));
        run.tab.previews.set(id, { value: payload.value, size: length === null ? "" : `${length} value(s)` });
      } else continue;
      run.previewVersions.set(id, version);
      changed = true;
    } catch {
      // Retry on the next queue poll if a newer frame replaced this one.
    }
  }
  if (changed && current() && run.tab === activeTab) {
    redraw();
    updateViewer(run.tab);
  }
}

function runEffects(status) {
  const messages = [];
  if (status.saved.length) messages.push(`Saved to data/outputs · ${status.saved.join(", ")}`);
  if (status.copied) messages.push("Copied to the clipboard.");
  return messages.join(" · ");
}

async function receiveRun(run, finished, manifest, id, save, output) {
  const sameWorkflow = () => tabs.includes(run.tab) && run.tab.root.cacheId === run.cacheId;
  const isCurrent = () => sameWorkflow() && run.revision === (run.tab === activeTab ? revision : run.tab.revision) &&
    (save || !run.finishedAt || (run.tab.latestResult ?? 0) <= run.finishedAt);
  let status;
  let received = false;
  try {
    status = await finished;
    if (["stopped", "cancelled"].includes(status.state)) {
      notice(status.state === "stopped" ? "Run stopped." : "Queued job cancelled.");
      return;
    }
    if (status.state !== "completed") throw new Error(status.error || "The run failed.");
    run.finishedAt = status.finishedAt;
    const saved = runEffects(status);
    if (!isCurrent()) {
      notice(saved || (tabs.includes(run.tab)
        ? "The workflow changed. Run it again to update the results." : "Run completed."));
      return;
    }
    const edits = Object.entries(status.seeds ?? {}).filter(([nodeId]) => manifest.get(nodeId)?.node.type === "random_number");
    if (edits.length && !run.batch) {
      const before = snapshot(run.tab);
      const previous = run.revision;
      for (const [nodeId, seed] of edits) manifest.get(nodeId).node.params.seed = seed;
      recordChange(before, run.tab);
      run.revision = run.tab === activeTab ? revision : run.tab.revision;
      for (const job of queuedJobs.values()) {
        if (job.tab === run.tab && job.revision === previous) job.revision = run.revision;
      }
      if (run.tab === activeTab) redraw();
    }
    const displayed = status.targets.includes(id) ? id : status.targets[0];
    for (const nodeId of status.targets) {
      const definition = manifest.get(nodeId)?.definition;
      const editor = definition?.editor;
      const inline = !save && ["preview", "display", "image-compare", "listen-audio"].includes(editor);
      if (!inline && nodeId !== displayed) continue;
      const result = await request(`/api/runs/${run.id}/result/${encodeURIComponent(nodeId)}`);
      const contentType = result.headers.get("Content-Type") ?? "";
      const isValue = contentType.includes("application/json");
      const isAudio = contentType.startsWith("audio/");
      const isImage = contentType.startsWith("image/");
      const multipart = contentType.startsWith("multipart/form-data");
      const payload = multipart ? await result.formData() : isValue ? await result.json() : await result.blob();
      const comparison = multipart ? [payload.get("a"), payload.get("b")] : isValue && payload.comparison;
      const histogram = editor === "curves-pro" && output === "out_histogram" && isValue;
      const dimensions = result.headers.get("X-Image-Size")?.replace("x", "×") || result.headers.get("X-Audio-Info");
      const space = result.headers.get("X-Color-Model");
      const length = result.headers.get("X-Series-Length");
      const emptyPreview = editor === "preview" && isValue && length === "0";
      const size = [dimensions, space ? `${space} → RGB preview` : null, length === null ? null : `${length} value(s)`]
        .filter(Boolean).join(" · ");
      if (!isCurrent()) return;
      if (!save) run.tab.latestResult = run.finishedAt;
      if (save) {
        if (!isImage) throw new Error("Select an image output to export as PNG.");
        download(payload, "spaghui-output.png");
      } else {
        if (histogram) {
          const first = Array.isArray(payload.value) ? payload.value[0] : payload.value;
          curveHistograms.set(manifest.get(nodeId).node, JSON.parse(first ?? "{}"));
        }
        if (inline && (editor === "preview" && isImage || editor === "display" && isValue ||
            editor === "listen-audio" && isAudio || comparison || emptyPreview)) {
          releasePreview(run.tab.previews.get(nodeId));
          run.tab.previews.set(nodeId, comparison ? { comparison: comparison.map(comparisonImageUrl) } :
            emptyPreview ? { empty: true } : isValue ? { value: payload.value, size } :
              { url: URL.createObjectURL(payload), size, batch: batchFrom(result), cached: editor === "preview" });
        }
        if (nodeId === displayed) {
          if (run.tab.viewer?.url) URL.revokeObjectURL(run.tab.viewer.url);
          const port = output ?? Object.keys(definition?.outputTypes ?? {})[0];
          const source = { node: nodeId, port, revision: run.revision };
          const value = comparison ? "View the comparison on the node."
            : histogram ? "View the histogram on the node." : payload.value;
          run.tab.viewer = isValue || multipart ? { ...source, value }
            : { ...source, url: URL.createObjectURL(payload), size, audio: isAudio, image: isImage };
        }
      }
    }
    run.tab.timings = status.timings.map(step => ({ ...step, name: run.names.get(step.id) }));
    if (run.tab === activeTab) {
      redraw();
      updateViewer(run.tab);
    }
    notice(saved || (save ? "PNG exported." : "Preview updated."));
    received = true;
  } catch (error) {
    notice(error.message, true);
  } finally {
    if (run.live) {
      const reminder = status?.clipValidation?.map(item =>
        `Clip ${item.clip}/${item.total} · Check Validated before clip ${item.next}`).join(" / ");
      mcpLive.job(run, status?.state ?? "unavailable", reminder);
    }
    // Cached previews show the last generated image, even after edits to the graph.
    if (!received && !save && status?.previews && sameWorkflow()) {
      await refreshRunPreviews(run, status);
    }
  }
}
