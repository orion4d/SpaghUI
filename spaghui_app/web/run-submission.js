"use strict";

async function render(target = null, save = false, output = undefined, batch = {}, live = null) {
  const options = { target, save, output, batch, live };
  if (live) return submitWorkflowRun(options);
  try {
    await submitWorkflowRun({ ...options, waitForCompletion: true });
  } catch (error) {
    notice(error.message, true);
  }
}

// Overlapping submissions can return out of order. Remember automatic writes
// separately so a delayed reply cannot replace a newer seed or a manual edit.
let seedSubmission = 0;
const seedReceipts = new WeakMap();

function applyQueuedSeeds(tab, manifest, jobs, order) {
  const seeds = new Map(jobs.flatMap(job => Object.entries(job.queuedSeeds ?? {})));
  for (const [id, seed] of seeds) {
    const item = manifest.get(id);
    const node = item?.node;
    if (node?.type !== "seed" || !Number.isSafeInteger(seed) || seed < 0 || !tabHasNode(tab, node)) continue;
    const previous = seedReceipts.get(node);
    if (previous?.order > order) continue;
    tab.lastSeeds.set(id, seed);
    const params = node.params;
    const unchanged = params.seed === item.randomSeed || params.seed === previous?.applied;
    const apply = item.randomSeed != null && (params.seed_mode ?? "random") === "random" && unchanged;
    if (apply) params.seed = seed;
    seedReceipts.set(node, { order, applied: apply ? seed : undefined });
  }
}

// Compare against the exact JSON sent to the server. Only parse it for jobs
// that advance queue controls, and apply the last update per field in a batch.
function applyQueuedParams(tab, manifest, body, jobs) {
  const updates = new Map();
  for (const job of jobs) {
    for (const [id, changes] of Object.entries(job.queuedParams ?? {})) {
      updates.set(id, { ...updates.get(id), ...changes });
    }
  }
  if (!updates.size) return;
  for (const { id, node: sent } of graphNodes(JSON.parse(body).workflow)) {
    if (!updates.has(id)) continue;
    const node = manifest.get(id)?.node;
    if (!node || !tabHasNode(tab, node)) continue;
    for (const [field, value] of Object.entries(updates.get(id))) {
      if (JSON.stringify(node.params[field]) === JSON.stringify(sent.params[field])) {
        node.params[field] = value;
      }
    }
  }
}

async function submitWorkflowRun({ target = null, save = false, output, batch = {}, live = null,
  waitForCompletion = false } = {}) {
  const unavailable = [...graphNodes(workflow())].find(({ node }) => missingNode(node));
  if (unavailable) throw new Error(`${unavailable.node.type}: ${missingMessage}`);
  const previewNode = target && nodeById(target);
  if (!live && previewNode && nodeDefinition(previewNode).editor === "preview") {
    const tab = activeTab;
    await readCachedPreview(tab, qualifyNode(target), { save, view: !save, port: output });
    if (!save && tab === activeTab) { redraw(); updateViewer(tab); }
    return;
  }
  const manifest = new Map([...graphNodes(workflow())].map(item => [item.id, {
    ...item, definition: nodeDefinition(item.node), mode: nodeMode(item.node, item.frames),
    randomSeed: item.node.type === "seed" && (item.node.params.seed_mode ?? "random") === "random"
      ? item.node.params.seed ?? 0 : null,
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
    throw new Error(live ? "Connect an output or specify a target node." : "Connect an output or select a node to run.");
  }
  const template = { tab: activeTab, revision, live, cacheId: activeTab.root.cacheId, state: "starting",
    names: new Map([...manifest].map(([id, item]) => [id, item.definition.name])),
    previewTypes: new Map([...manifest].filter(([, item]) => ["preview", "image-compare", "display"].includes(item.definition.editor))
      .map(([id, item]) => [id, item.node.type])) };
  const body = JSON.stringify({ workflow: workflow(), label: activeTab.label + (live ? " · MCP" : ""), scope,
    target: id, output, preview: !save, all: target === null && !save, ...batch });
  const order = ++seedSubmission;
  const response = await request(live ? "/api/mcp/runs" : "/api/runs", {
    method: "POST", headers: { "Content-Type": "application/json" }, body,
  });
  const submitted = await response.json();
  const jobs = submitted.jobs ?? [submitted];
  if (!Array.isArray(jobs) || !jobs.length || jobs.some(job => !job?.id)) {
    throw new Error("The queue did not return a job ID.");
  }
  applyQueuedSeeds(template.tab, manifest, jobs, order);
  applyQueuedParams(template.tab, manifest, body, jobs);
  const watching = jobs.map(job => {
    const run = { ...template, id: job.id, submitted: performance.now(), batch: jobs.length > 1 };
    const finished = new Promise((resolve, reject) => queuedJobs.set(run.id, Object.assign(run, { resolve, reject })));
    return receiveRun(run, finished, manifest, id, save, output);
  });
  if (template.tab === activeTab && jobs.some(job =>
    Object.keys(job.queuedSeeds ?? {}).length || Object.keys(job.queuedParams ?? {}).length)) redraw();
  notice(jobs.length === 1 ? "Workflow added to the queue." : `${jobs.length} workflows added to the queue.`);
  pollQueue().catch(error => notice(error.message, true));
  const finished = Promise.all(watching);
  if (waitForCompletion) {
    await finished;
    return;
  }
  finished.catch(error => notice(error.message, true));
  return { id: jobs[0].id, state: jobs[0].state ?? "queued" };
}
