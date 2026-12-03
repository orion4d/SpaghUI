"use strict";

function anaglyphPresetPanel(node) {
  const tab = activeTab;
  const panel = element("div", "anaglyph-presets");
  const fields = definitions[node.type].fields;
  const label = element("label", "field", "Preset anaglyphe");
  const selectPreset = element("select");
  label.append(selectPreset);
  const actions = element("div", "prop-actions");
  const endpoint = "/api/anaglyph/presets";
  let presets = [];
  let busy = false;
  const selected = () => presets[selectPreset.selectedIndex];
  const values = () => Object.fromEntries(Object.entries(fields).map(([key, field]) =>
    [key, node.params[key] ?? field.default]));

  function apply(settings) {
    if (tab !== activeTab || !tabHasNode(tab, node)) return;
    const before = snapshot();
    Object.assign(node.params, settings);
    recordChange(before);
    renderGraph();
  }

  async function refresh(preferred = selected()?.name) {
    ({ presets } = await (await request(endpoint)).json());
    selectPreset.replaceChildren(...presets.map(preset => {
      const option = element("option", "", preset.name);
      option.value = preset.name;
      return option;
    }));
    if (presets.some(preset => preset.name === preferred)) selectPreset.value = preferred;
  }

  async function commit(payload) {
    return (await request(endpoint, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    })).json();
  }

  async function handle(action) {
    if (busy) return;
    busy = true;
    updateControls();
    try {
      await action();
    } catch (error) {
      if (panel.isConnected) notice(error.message, true);
    } finally {
      busy = false;
      updateControls();
    }
  }

  const load = button("Apply", () => {
    const preset = selected();
    if (!preset) return;
    apply(preset.values);
    notice(`Preset applied · ${preset.name}`);
  });
  const saveAs = button("Save As…", () => handle(async () => {
    const name = window.prompt("Anaglyph preset name");
    if (name === null) return;
    const saved = await commit({ action: "save", name, values: values() });
    await refresh(saved.name);
    notice(`Preset saved · ${saved.name}`);
  }));
  const update = button("Update", () => handle(async () => {
    const { name, version } = selected();
    const saved = await commit({ action: "save", name, version, values: values() });
    await refresh(saved.name);
    notice(`Preset updated · ${saved.name}`);
  }));
  const remove = button("Delete Preset", () => handle(async () => {
    const { name, version } = selected();
    if (!window.confirm(`Delete preset “${name}”?`)) return;
    await commit({ action: "delete", name, version });
    await refresh();
    notice(`Preset deleted · ${name}`);
  }));
  const reload = button("Refresh", () => handle(() => refresh()));
  const reset = button("Reset to Defaults", () => apply(Object.fromEntries(
    Object.entries(fields).map(([key, field]) => [key, field.default]))));

  function updateControls() {
    selectPreset.disabled = load.disabled = busy || !selected();
    update.disabled = remove.disabled = busy || !selected() || selected().bundled;
    saveAs.disabled = reload.disabled = reset.disabled = busy;
  }

  selectPreset.addEventListener("change", updateControls);
  actions.append(load, saveAs, update, remove, reload, reset);
  panel.append(label, actions);
  handle(() => refresh());
  return panel;
}
