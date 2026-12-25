"use strict";

function initializeMcpMenu() {
  const button = byId("mcp-toggle");
  const indicator = byId("mcp-toolbar-state");
  const menu = byId("mcp-settings");
  const toggle = byId("mcp-enabled");
  const copy = byId("mcp-copy-config");
  const configField = byId("mcp-client-config");
  const status = byId("mcp-status");
  let settings = null;
  let pending = false;

  function message(text, error = false) {
    status.textContent = text;
    status.classList.toggle("error", error);
  }

  async function sync(enabled) {
    if (pending) return;
    pending = true;
    toggle.disabled = copy.disabled = true;
    message("");
    try {
      const options = typeof enabled === "boolean" ? {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ enabled }),
      } : { cache: "no-store" };
      settings = await (await request("/api/mcp", options)).json();
      if (typeof enabled === "boolean") {
        message(settings.enabled ? "MCP access enabled." : "MCP access disabled. Queued and running jobs continue.");
      }
    } catch (error) {
      message(error.message === "Resource not found." ? "Restart SpaghUI to load MCP settings." : error.message, true);
    } finally {
      pending = false;
      toggle.disabled = copy.disabled = !settings;
      toggle.checked = settings?.enabled === true;
      indicator.textContent = settings ? (settings.enabled ? "On" : "Off") : "–";
      button.dataset.enabled = String(toggle.checked);
      mcpLive.sync(toggle.checked, sync);
      if (settings) configField.value = JSON.stringify(settings.clientConfig, null, 2);
    }
  }

  function place() {
    const bounds = button.getBoundingClientRect();
    menu.style.left = Math.max(8, Math.min(bounds.left, window.innerWidth - 318)) + "px";
    menu.style.top = bounds.bottom + 6 + "px";
  }

  menu.addEventListener("beforetoggle", event => {
    if (event.newState === "open") {
      place();
      sync();
    }
  });
  window.addEventListener("resize", () => { if (menu.matches(":popover-open")) place(); });
  window.addEventListener("focus", () => sync());
  window.addEventListener("pageshow", event => { if (event.persisted) sync(); });
  toggle.addEventListener("change", () => {
    if (!toggle.checked) mcpLive.sync(false);
    sync(toggle.checked);
  });
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(configField.value);
      configField.hidden = true;
      message("Client configuration copied.");
    } catch {
      configField.hidden = false;
      configField.focus();
      configField.select();
      message("Copy the selected client configuration.");
    }
  });
  sync();
}
