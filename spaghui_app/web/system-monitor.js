"use strict";

let consoleCursor = 0;
let consoleLoading = false;

async function refreshConsole() {
  if (dockPanel !== "console" || consoleLoading) return;
  consoleLoading = true;
  const output = byId("console-output");
  try {
    const response = await request(`/api/logs?after=${consoleCursor}`);
    const result = await response.json();
    output.querySelector(".console-error")?.remove();
    if (result.reset) output.replaceChildren();
    for (const entry of result.entries) {
      output.append(element("p", `console-line ${entry.level.toLowerCase()}`, entry.text));
    }
    while (output.childElementCount > 500) output.firstElementChild.remove();
    consoleCursor = result.cursor;
    if (result.entries.length && byId("setting-follow").checked) output.scrollTop = output.scrollHeight;
  } catch (error) {
    if (!output.querySelector(".console-error")) output.append(element("p", "console-line error console-error", error.message));
  } finally {
    consoleLoading = false;
  }
}

async function updateResources() {
  if (document.hidden) return;
  try {
    const usage = await (await request("/api/resources")).json();
    for (const [name, percent] of Object.entries(usage)) {
      const gauge = byId(`usage-${name}`);
      const available = Number.isFinite(percent);
      gauge.style.setProperty("--progress", available ? `${Math.round(percent)}%` : "0%");
      gauge.querySelector("b").textContent = available ? `${Math.round(percent)}%` : "–";
      gauge.title = available ? `${name.toUpperCase()} · ${percent.toFixed(1)}%`
        : `${name.toUpperCase()} · unavailable`;
    }
  } catch {
    // A failed measurement leaves the latest sample visible.
  }
}

function startSystemMonitor() {
  setInterval(refreshConsole, 700);
  updateResources();
  setInterval(updateResources, 2200);
}
