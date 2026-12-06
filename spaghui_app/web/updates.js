"use strict";

window.SpaghUIUpdates = (() => {
  let state, timer, restarting = false, hooks;
  const byId = id => document.getElementById(id);
  async function call(path, body) {
    const response = await fetch("/api/updates" + path, body === undefined ? undefined : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Update request failed.");
    return data;
  }
  function draw(data) {
    state = data;
    byId("updates-version").textContent = "Version " + data.version +
      (data.revision ? " · " + data.revision.slice(0, 8) : "");
    byId("updates-source").textContent = data.source +
      (data.mode === "git" ? " · " + (data.branch || data.tag || "Selected version") : "");
    const check = byId("updates-check"), apply = byId("updates-apply"), select = byId("updates-target");
    const previous = select.value;
    select.replaceChildren();
    for (const [label, items] of [["Versions", data.versions], ["Previous installations", data.backups]]) {
      if (!items?.length) continue;
      const group = document.createElement("optgroup"); group.label = label;
      for (const item of items) {
        const option = document.createElement("option"); option.value = item.id; option.textContent = item.label;
        group.append(option);
      }
      select.append(group);
    }
    if ([...select.options].some(o => o.value === previous)) select.value = previous;
    check.disabled = data.busy || data.restartRequired;
    check.textContent = data.busy && data.operation === "check" ? "Checking…" : "Check for updates";
    select.disabled = data.busy || data.restartRequired || !select.options.length;
    apply.disabled = data.busy || data.restartRequired || !select.options.length || !data.configured || data.dirty;
    apply.textContent = data.busy && data.operation === "apply" ? "Installing…" : "Install selected version";
    byId("updates-restart").hidden = !data.restartRequired;
    byId("updates-restart").disabled = data.busy;
    byId("updates-restart").textContent = data.pendingDependencies ? "Restart and update dependencies" : "Restart SpaghUI";
    let message = data.message;
    if (!message && !data.configured) message = data.mode === "git"
      ? "Connect the origin remote and make the initial commit first."
      : "Use a Git clone or an official SpaghUI release ZIP.";
    if (data.dirty && !data.busy) message = "Local tracked files have changes. Commit or save them before updating.";
    if (data.restartRequired && !data.busy) message = data.error || "Restart SpaghUI to load the installed version.";
    byId("updates-message").textContent = message || "Check for a newer version or choose a published version to downgrade.";
    byId("updates-message").classList.toggle("error", !!data.error);
    byId("updates-log").textContent = (data.log || []).join("\n");
    byId("updates-log-details").hidden = !data.log?.length;
    clearTimeout(timer);
    if (data.busy && !restarting) timer = setTimeout(refresh, 800);
  }
  async function refresh() {
    if (restarting) return;
    try { draw(await call("")); }
    catch (error) {
      byId("updates-message").textContent = "Updates unavailable: " + error.message;
      byId("updates-message").classList.add("error");
    }
  }
  async function action(name) {
    try {
      draw(await call("/" + name, name === "check" ? {} : {
        target: byId("updates-target").value, expected: state.revision || state.version
      }));
    } catch (error) {
      byId("updates-message").textContent = error.message;
      byId("updates-message").classList.add("error");
    }
  }
  async function restart() {
    let accepted = false, sessionSaved = false;
    try {
      hooks.saveSession(); sessionSaved = true;
      const previous = state;
      restarting = true; clearTimeout(timer);
      byId("updates-restart").disabled = true;
      byId("updates-message").textContent = state.pendingDependencies ? "Updating dependencies and restarting… Open workflows will be restored. This can take several minutes." : "Restarting… Open workflows will be restored.";
      await call("/restart", {}); accepted = true;
      for (let attempt = 0; attempt < 3600; attempt++) {
        await new Promise(resolve => setTimeout(resolve, 500));
        try {
          const next = await call("");
          if (next.instance !== previous.instance && next.project === previous.project) {
            location.reload(); return;
          }
        } catch {}
      }
      throw new Error("The new server is not ready. Relaunch lancer_windows.bat; your session is kept in this browser tab.");
    } catch (error) {
      if (!accepted && sessionSaved) sessionStorage.removeItem("spaghui.restart-session");
      restarting = false;
      byId("updates-restart").disabled = false;
      byId("updates-message").textContent = error.message;
      byId("updates-message").classList.add("error");
    }
  }
  function initialize(options) {
    hooks = options;
    byId("updates-check").onclick = () => action("check");
    byId("updates-apply").onclick = () => action("apply");
    byId("updates-restart").onclick = restart;
    refresh();
  }
  return { initialize, refresh };
})();
