(() => {
  const host = document.getElementById("model-paths-settings");
  if (!host) return;
  const make = (tag, text, cls) => {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };
  const button = (text, action) => {
    const el = make("button", text);
    el.type = "button";
    el.addEventListener("click", action);
    return el;
  };
  async function api(url, data) {
    const response = await fetch(url, data === undefined ? undefined : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
    });
    const failure = "Model directory request failed" +
      (response.status ? " (HTTP " + response.status + (response.statusText ? " " + response.statusText : "") + ")" : "");
    let result;
    try { result = await response.json(); }
    catch {
      throw new Error(response.ok ? "Model directory returned an invalid response. Refresh and retry." : failure);
    }
    if (!response.ok) throw new Error(result?.error || failure);
    return result;
  }
  const message = make("p", "", "hint model-paths-message");
  message.setAttribute("role", "status");
  message.setAttribute("aria-live", "polite");
  let busy = false;
  const report = (text, error = false) => {
    message.textContent = text;
    message.classList.toggle("error", error);
  };
  async function work(action) {
    if (busy) return;
    busy = true;
    const controls = [...host.querySelectorAll("input, button")];
    controls.forEach(el => { el.disabled = true; });
    try { await action(); }
    catch (error) { report(error.message, true); }
    finally { busy = false; controls.forEach(el => { el.disabled = false; }); }
  }
  function render(data) {
    host.replaceChildren();
    const fields = new Map();
    const field = (parent, key, label, value, placeholder) => {
      const wrapper = make("div", "", "model-path-field");
      const caption = make("label", label);
      const input = make("input");
      input.type = "text";
      input.id = `model-path-${key}`;
      input.value = value || "";
      input.placeholder = placeholder;
      input.title = value || placeholder;
      input.maxLength = 4096;
      input.autocomplete = "off";
      caption.htmlFor = input.id;
      const row = make("div", "", "model-path-row");
      const browse = button("Browse…", () => work(async () => {
        const { path } = await api("/api/model-paths/pick", { key, path: input.value });
        if (path) { input.value = path; input.title = path; report("Unsaved changes. Click Save directories."); }
      }));
      input.addEventListener("input", () => { input.title = input.value; report("Unsaved changes. Click Save directories."); });
      row.append(input, browse);
      wrapper.append(caption, row);
      parent.append(wrapper);
      fields.set(key, input);
    };
    host.append(make("p", "Share an existing models library without copying or moving any files. Local SpaghUI models remain available and take priority for duplicate names.", "hint"));
    field(host, "root", "Shared models root (e.g. ComfyUI/models)", data.root, "Optional shared models directory");
    host.append(make("p", `Local models: ${data.localRoot}`, "hint model-path-effective"));
    const advanced = make("details", "", "model-path-overrides");
    advanced.append(make("summary", "Individual folders (optional)"));
    for (const item of data.categories) {
      field(advanced, item.key, item.label, data.folders[item.key], "Use local and shared root");
      const info = make("p", item.directories.filter(d => d.available).map(d => d.path).join(" · ") || "No available directories yet.", "hint model-path-effective");
      const missing = data.folders[item.key] && !item.directories.some(d => d.path === data.folders[item.key] && d.available);
      if (missing) info.textContent = "Configured directory unavailable. " + info.textContent;
      advanced.append(info);
    }
    host.append(advanced);
    const actions = make("div", "", "model-path-actions");
    actions.append(button("Save directories", () => work(async () => {
      const folders = {};
      for (const [key, input] of fields) if (key !== "root" && input.value.trim()) folders[key] = input.value;
      const saved = await api("/api/model-paths", { root: fields.get("root").value, folders });
      const wasOpen = advanced.open;
      render(saved);
      host.querySelector("details").open = wasOpen;
      report("Saved on the server. Directories survive refresh and restart.");
      window.dispatchEvent(new Event("spaghui:model-paths-changed"));
    })), button("Reset", () => {
      for (const input of fields.values()) { input.value = ""; input.title = input.placeholder; }
      report("Defaults selected. Click Save directories to confirm.");
    }));
    host.append(actions, message);
  }
  async function load() {
    try { render(await api("/api/model-paths")); }
    catch (error) {
      host.replaceChildren(message, button("Retry", load), button("Reset saved directories", () => work(async () => {
        if (!window.confirm("Reset all shared model directories to defaults?")) return;
        render(await api("/api/model-paths", { root: "", folders: {} }));
        report("Reset saved.");
        window.dispatchEvent(new Event("spaghui:model-paths-changed"));
      })));
      report(error.message, true);
    }
  }
  load();
})();

// The native model manager shares the existing model library and toolbar.
import("/model-manager.js").catch(error => console.error("Model Manager:", error));
