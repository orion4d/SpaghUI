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
  function draw(data, chooseZip = false) {
    state = data;
    byId("updates-version").textContent = "Version " + data.version +
      (data.revision ? " · " + data.revision.slice(0, 8) : "");
    byId("updates-source").textContent = data.source +
      (data.mode === "git" ? " · " + (data.branch || data.tag || "Detached") : "");
    const check = byId("updates-check"), apply = byId("updates-apply"), select = byId("updates-target");
    const previous = chooseZip && data.localZip ? data.localZip.id : select.value;
    select.replaceChildren();
    const groups = [
      ["Repository", data.versions.filter(v => v.id === "latest")],
      ["GitHub Releases", data.versions.filter(v => v.id !== "latest")],
      ["Local ZIP", data.localZip ? [data.localZip] : []],
      ["Previous installations", data.backups]
    ];
    for (const [label, items] of groups) {
      if (!items?.length) continue;
      const group = document.createElement("optgroup");
      group.label = label;
      for (const item of items) group.append(new Option(item.label, item.id));
      select.append(group);
    }
    const empty = !select.options.length;
    if (empty) select.append(new Option("Check or choose a ZIP", ""));
    if ([...select.options].some(o => o.value === previous)) select.value = previous;
    const locked = data.busy || data.restartRequired;
    check.disabled = locked;
    check.textContent = data.busy && data.operation === "check" ? "Checking…" : "Check for updates";
    byId("updates-zip").disabled = locked;
    select.disabled = locked || empty;
    apply.disabled = locked || empty || !data.configured || data.dirty;
    apply.textContent = data.busy && data.operation === "apply" ? "Installing…" : "Install selected version";
    byId("updates-restart").hidden = !data.restartRequired;
    byId("updates-restart").disabled = data.busy;
    byId("updates-restart").textContent = data.pendingDependencies ? "Restart and update dependencies" : "Restart SpaghUI";
    const warning = byId("updates-warning");
    warning.hidden = !data.dirty && data.configured;
    warning.textContent = data.dirty
      ? "Local edits found. You can check versions. Commit or stash your edits before installing."
      : "Installation requires a Git clone with origin or a managed SpaghUI folder.";
    let message = data.message;
    if (data.restartRequired && !data.busy) message = data.error || "Restart SpaghUI to load the installed version.";
    byId("updates-message").textContent = message || "Check the repository and GitHub Releases, or select a downloaded release ZIP.";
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
      if (name === "zip") {
        byId("updates-zip").disabled = true;
        try { draw(await call("/zip", {}), true); }
        finally { byId("updates-zip").disabled = state?.busy || state?.restartRequired; }
        return;
      }
      if (name === "apply") {
        const selected = byId("updates-target").selectedOptions[0];
        const from = selected.parentElement.label;
        let note = "This replaces application files. A restart will be required.";
        if (state.localZip?.id === selected.value) note += " Only install a ZIP from a trusted source.";
        if (state.development) note += " This can replace unpublished development code.";
        if (!confirm("Install " + from + " · " + selected.textContent + "?\n\n" + note)) return;
      }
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
    byId("updates-zip").onclick = () => action("zip");
    byId("updates-check").onclick = () => action("check");
    byId("updates-apply").onclick = () => action("apply");
    byId("updates-restart").onclick = restart;
    refresh();
  }
  return { initialize, refresh };
})();
