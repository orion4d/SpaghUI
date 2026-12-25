"use strict";

async function render(target = null, save = false, output = undefined, batch = {}, live = null) {
  const unavailable = [...graphNodes(workflow())].find(({ node }) => missingNode(node));
  if (unavailable) {
    if (live) throw new Error(unavailable.node.type + ": " + missingMessage);
    notice(`${unavailable.node.type}: ${missingMessage}`, true);
    return;
  }
  const previewNode = target && nodeById(target);
  if (!live && previewNode && nodeDefinition(previewNode).editor === "preview") {
    const tab = activeTab;
    try {
      await readCachedPreview(tab, qualifyNode(target), { save, view: !save, port: output });
      if (!save && tab === activeTab) { redraw(); updateViewer(tab); }
    } catch (error) { notice(error.message, true); }
    return;
  }
  const manifest = new Map([...graphNodes(workflow())].map(item => [item.id, {
    ...item, definition: nodeDefinition(item.node), mode: nodeMode(item.node, item.frames),
  }]));
  if (live && target !== null) {
    const item = manifest.get(target);
    if (!item) throw new Error("Target node not found. Inspect the tab again.");
    if (output !== undefined && !outputPorts(item.definition).some(([key]) => key === output)) {
      throw new Error("Unknown output port.");
    }
  }
  const path = live ? [] : activeTab.path;
  const scope = path.join("/");
  const terminals = [...manifest.values()].filter(({ id, node, definition, mode, path }) => {
    if (mode || (scope && !id.startsWith(scope + "/"))) return false;
    if (path.some((_, index) => manifest.get(path.slice(0, index + 1).join("/")).mode)) return false;
    if (["lut-generator", "image-compare"].includes(definition.editor) && definition.ports.some(([port]) =>
      !definition.optionalPorts.includes(port) && !node.inputs[port])) return false;
    if (node.type === "save_image" && !node.inputs.image) return false;
    if (definition.editor === "super-saver" && String(node.params.txt ?? "").trim()) return true;
    if (definition.runTarget && !["display", "super-saver"].includes(definition.editor)) return true;
    return (definition.terminal || definition.runTarget) && definition.ports.some(([port]) => node.inputs[port]);
  });
  const candidate = selectedNode();
  const selectedTarget = candidate && nodeMode(candidate) !== "mute" && Object.keys(nodeDefinition(candidate).outputTypes).length
    ? qualifyNode(candidate.id) : null;
  const internal = path.length && nodes.find(node => node.type === "cluster_output" && node.inputs.value);
  const id = (live ? target : target && qualifyNode(target)) ?? terminals.find(item => item.node.type === "output")?.id ??
    terminals[0]?.id ?? selectedTarget ?? (internal && qualifyNode(internal.id));
  if (!id) {
    if (live) throw new Error("Connect an output or specify a target node.");
    notice("Connect an output or select a node to run.", true);
    return;
  }
  const template = { tab: activeTab, revision, live, cacheId: activeTab.root.cacheId, state: "starting",
    names: new Map([...manifest].map(([id, item]) => [id, item.definition.name])),
    previewTypes: new Map([...manifest].filter(([, item]) => ["preview", "image-compare", "display"].includes(item.definition.editor))
      .map(([id, item]) => [id, item.node.type])) };
  try {
    const response = await request(live ? "/api/mcp/runs" : "/api/runs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workflow: workflow(), label: activeTab.label + (live ? " · MCP" : ""), scope, target: id, output,
        preview: !save, all: target === null && !save, ...batch })
    });
    const submitted = await response.json();
    const jobs = submitted.jobs ?? [submitted];
    for (const job of jobs) {
      for (const [nodeId, seed] of Object.entries(job.queuedSeeds ?? {})) template.tab.lastSeeds.set(nodeId, seed);
      for (const [nodeId, changes] of Object.entries(job.queuedParams ?? {})) {
        const item = manifest.get(nodeId);
        if (item && tabHasNode(template.tab, item.node)) Object.assign(item.node.params, changes);
      }
    }
    const watching = jobs.map(job => {
      const run = { ...template, id: job.id, submitted: performance.now(), batch: jobs.length > 1 };
      const finished = new Promise((resolve, reject) => queuedJobs.set(run.id, Object.assign(run, { resolve, reject })));
      return receiveRun(run, finished, manifest, id, save, output);
    });
    if (template.tab === activeTab && jobs.some(job =>
      Object.keys(job.queuedSeeds ?? {}).length || Object.keys(job.queuedParams ?? {}).length)) redraw();
    notice(jobs.length === 1 ? "Workflow added to the queue." : `${jobs.length} workflows added to the queue.`);
    pollQueue().catch(error => notice(error.message, true));
    if (live) {
      Promise.all(watching).catch(error => notice(error.message, true));
      return { id: jobs[0].id, state: jobs[0].state ?? "queued" };
    }
    await Promise.all(watching);
  } catch (error) {
    if (live) throw error;
    notice(error.message, true);
  }
}
