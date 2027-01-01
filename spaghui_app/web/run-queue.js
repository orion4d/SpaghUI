"use strict";

let activeRun = null;
const queuedJobs = new Map();
let previousQueue;
let latestQueue;
let completedOnly = false;

const resumable = state => state === "paused" || state === "pausing";

function updateTransport() {
  const run = activeRun;
  byId("run").disabled = Boolean(run?.command);
  byId("pause").disabled = run?.state !== "running" || Boolean(run.command);
  byId("stop").disabled = !run?.id || !["running", "paused", "pausing"].includes(run.state) || Boolean(run.command);
  for (const card of nodesLayer.querySelectorAll("[data-id]")) {
    const id = qualifyNode(card.dataset.id);
    card.classList.toggle("executing", run?.tab === activeTab && (run.node === id || run.node?.startsWith(id + "/")));
    const action = card.querySelector(".node-export");
    if (action) action.disabled = !activeTab.previews.get(qualifyNode(card.dataset.id))?.url;
  }
}

function updateRun(run, status) {
  Object.assign(run, { id: status.id, state: status.state, node: status.node });
  updateTransport();
  const step = run.names?.get(run.node);
  if (run.live) mcpLive.job(run, run.state, step);
  const messages = {
    running: step ? `Running · ${step}` : "Running…",
    pausing: "Pausing after the current node…",
    paused: "Run paused.",
    stopping: "Stopping after the current node…",
    saving: "Saving files…"
  };
  if (messages[run.state]) notice(messages[run.state]);
}

async function controlRun(action) {
  const run = activeRun;
  if (!run?.id || run.command) return;
  run.command = true;
  updateTransport();
  try {
    const response = await request(`/api/runs/${run.id}/${action}`, { method: "POST" });
    const status = await response.json();
    if (activeRun === run) updateRun(run, status);
  } catch (error) {
    notice(error.message, true);
  } finally {
    run.command = false;
    updateTransport();
  }
}

let pollingQueue = false;

// A single tab icon follows the whole queue, including jobs started in other tabs.
const updateQueueIcon = (() => {
  const icon = document.createElement("link");
  icon.rel = "icon";
  icon.type = "image/svg+xml";
  icon.sizes = "any";
  const svg = body => "data:image/svg+xml," + encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" stroke-linecap="round" fill="none">${body}</svg>`);
  const cable = color => `
    <path d="M21.5 8.5H14C6 8.5 6 16 14 16H18C26 16 26 23.5 18 23.5H10.5" stroke="#f7fbff" stroke-width="3.6"/>
    <circle cx="21.5" cy="8.5" r="2.55" fill="${color}"/><circle cx="10.5" cy="23.5" r="2.55" fill="${color}"/>`;
  const badge = (color, path) => svg(`<circle cx="16" cy="16" r="15.5" fill="${color}"/>
    <path d="${path}" stroke="#0d2033" stroke-width="4.3" stroke-linejoin="round"/>`);
  const icons = {
    idle: svg(`<circle cx="16" cy="16" r="14.8" fill="#0d2033" stroke="#28d6ee" stroke-width="2.2"/>${cable("#28d6ee")}`),
    paused: badge("#ffcb61", "M12 10V22M20 10V22"),
    completed: badge("#52e6a3", "M8 16L13.5 21.5L24 10.5"),
    failed: badge("#ff7078", "M10 10L22 22M22 10L10 22")
  };
  const frames = Array.from({ length: 12 }, (_, i) => svg(`
    <circle cx="16" cy="16" r="14.25" fill="#0d2033" stroke="#80512c" stroke-width="3.4"/>
    <g transform="rotate(${i * 30} 16 16)" stroke-width="3.4">
      <path d="M3.66 8.875A14.25 14.25 0 0 1 16 1.75" stroke="#ff902e"/>
      <path d="M16 1.75A14.25 14.25 0 0 1 30.25 16" stroke="#ffd35c"/>
      <circle cx="30.25" cy="16" r="1.7" fill="#fff3c2"/>
    </g>${cable("#ffbd4b")}`));
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let state = "idle", timer, lastId;
  function paint() {
    clearInterval(timer);
    if (state !== "running") {
      icon.href = icons[state];
      return;
    }
    let frame = 0, previous = performance.now();
    icon.href = frames[frame];
    if (!reducedMotion.matches) timer = setInterval(() => {
      // Background tabs can throttle timers. Advance at most a quarter turn.
      const now = performance.now();
      const step = Math.min(3, Math.max(1, Math.round((now - previous) / 160)));
      previous = now;
      frame = (frame + step) % frames.length;
      icon.href = frames[frame];
    }, 160);
  }
  function show(next) {
    if (state === next) return;
    state = next;
    paint();
  }
  paint();
  reducedMotion.addEventListener("change", paint);
  document.head.append(icon);
  return queue => {
    if (!queue) return show("idle");
    const last = queue.history[0];
    const fresh = lastId !== undefined && last && last.id !== lastId;
    lastId = last?.id ?? null;
    if (queue.active?.state === "paused") return show("paused");
    if (queue.active || queue.pending.length) return show("running");
    // Ignore pre-existing history on load, but catch jobs shorter than one poll.
    if (fresh && (last.state === "completed" || last.state === "failed")) show(last.state);
    else if (!last || fresh || state === "running" || state === "paused") show("idle");
  };
})();

// Progress of the running job at the right of the status bar: current node, its own percent, then the job total.
function drawStatusProgress(active) {
  const panel = byId("run-progress");
  panel.hidden = !active;
  if (!active) return;
  const run = activeRun?.id === active.id ? activeRun : queuedJobs.get(active.id);
  const step = active.progressNode;
  const name = step?.name ?? run?.names?.get(active.node) ?? "";
  const percent = Number.isFinite(active.progress) ? active.progress : 0;
  const states = { pausing: "Pausing…", paused: "Paused", stopping: "Stopping…", saving: "Saving…" };
  const parts = [];
  if (active.batch) parts.push(`Image ${active.batch.index} / ${active.batch.total}`);
  if (name) parts.push(step?.percent ? `${name} ${step.percent}%` : name);
  if (states[active.state]) parts.push(states[active.state]);
  const label = parts.join(" · ");
  panel.querySelector(".run-progress-node").textContent = label;
  panel.querySelector("progress").value = percent;
  panel.querySelector("strong").textContent = `${percent}%`;
  panel.title = `${active.label ?? "Job"} · ${label ? `${label} · ` : ""}Total ${percent}%`;
}

function drawQueue(queue) {
  latestQueue = queue;
  updateQueueIcon(queue);
  const active = queue.active;
  drawStatusProgress(active);
  byId("queue-count").textContent = queue.pending.length + Number(Boolean(active));
  const summary = byId("queue-progress-summary");
  summary.hidden = !Number.isFinite(active?.progress);
  summary.textContent = summary.hidden ? "" : ` · ${active.progress}%`;
  byId("queue-clear").disabled = !queue.pending.length;
  byId("queue-history-clear").disabled = !queue.history.length;
  byId("queue-stop-all").disabled = !queue.pending.length && !active;
  const list = byId("queue-jobs");
  const jobs = completedOnly ? queue.history.filter(job => job.state === "completed") :
    [...(active ? [active] : []), ...queue.pending, ...queue.history];
  const state = JSON.stringify([completedOnly, jobs.map(({ progress, progressNode, batch, previews, node, ...job }) => job)]);
  if (state !== previousQueue) {
    previousQueue = state;
    const rows = jobs.map(job => {
      const row = element("div", "queue-row");
      const title = element("span", "queue-job-title", job.label);
      title.title = job.error || job.label;
      row.append(title, element("span", `queue-state ${job.state}`, job.state));
      if (job.id === active?.id) {
        row.classList.add("queue-active");
        const detail = element("div", "queue-progress");
        const meter = element("progress");
        meter.max = 100;
        meter.setAttribute("aria-label", "Estimated job progress");
        detail.append(meter, element("strong"), element("span", "queue-progress-node"));
        row.append(detail);
      } else if (job.state === "queued") {
        const front = button("↑", () => editQueue(`${job.id}/front`));
        front.title = front.ariaLabel = "Move to front";
        const remove = button("×", () => editQueue(`${job.id}/cancel`));
        remove.title = remove.ariaLabel = "Cancel queued job";
        row.append(front, remove);
      } else if (job.state === "completed" && job.hasResults) {
        row.append(button("View result", () => viewJobResult(job)));
      }
      return row;
    });
    list.replaceChildren(...(rows.length ? rows : [element("p", "hint", completedOnly ? "No completed jobs yet." : "No jobs yet.")]));
  }
  const detail = list.querySelector(".queue-progress");
  if (!detail) return;
  detail.hidden = summary.hidden;
  if (detail.hidden) return;
  detail.querySelector("progress").value = active.progress;
  detail.querySelector("strong").textContent = active.batch
    ? `Total ${active.progress}% · Image ${active.batch.index} / ${active.batch.total}`
    : `Total ${active.progress}%`;
  const step = active.progressNode;
  detail.querySelector(".queue-progress-node").textContent = step ? `${step.name} · ${step.percent}%` : "";
}

async function editQueue(action) {
  try {
    const result = await request(`/api/queue/${action}`, { method: "POST" });
    drawQueue(await result.json());
    await pollQueue();
  } catch (error) { notice(error.message, true); }
}

async function pollQueue() {
  if (pollingQueue) return;
  pollingQueue = true;
  let queue;
  try {
    queue = await (await request("/api/queue")).json();
    drawQueue(queue);
    const status = queue.active;
    if (status) {
      const run = queuedJobs.get(status.id) ?? (activeRun?.id === status.id ? activeRun : { id: status.id });
      const changed = activeRun !== run || run.state !== status.state || run.node !== status.node;
      activeRun = run;
      if (changed && !run.command) updateRun(run, status);
      await refreshRunPreviews(run, status);
    } else if (activeRun) {
      activeRun = null;
      updateTransport();
    }
    const ended = new Set([...queue.history.map(job => job.id), ...(queue.finished ?? [])]);
    const live = new Set([...queue.pending.map(job => job.id), status?.id]);
    for (const [id, run] of queuedJobs) {
      if (ended.has(id) || (!live.has(id) && performance.now() - run.submitted > 5000)) {
        queuedJobs.delete(id);
        request(`/api/runs/${id}`).then(response => response.json()).then(run.resolve, run.reject);
      }
    }
  } finally {
    if (!queue) updateQueueIcon(null);
    pollingQueue = false;
  }
}

function initializeRunControls() {
  byId("run").onclick = () => activeRun && resumable(activeRun.state) ? controlRun("resume") : render();
  byId("queue-clear").onclick = () => editQueue("clear");
  byId("queue-history-clear").onclick = () => editQueue("clear-history");
  byId("queue-stop-all").onclick = () => editQueue("stop-all");
  byId("queue-add").onclick = () => {
    const count = byId("queue-batch");
    if (count.reportValidity()) render(null, false, undefined, { count: count.valueAsNumber });
  };
  for (const [id, filter] of [["queue-all", false], ["queue-completed", true]]) {
    byId(id).onclick = () => {
      completedOnly = filter;
      byId("queue-all").setAttribute("aria-pressed", String(!filter));
      byId("queue-completed").setAttribute("aria-pressed", String(filter));
      if (latestQueue) drawQueue(latestQueue);
    };
  }
  byId("pause").onclick = () => controlRun("pause");
  byId("stop").onclick = () => controlRun("stop");
}
