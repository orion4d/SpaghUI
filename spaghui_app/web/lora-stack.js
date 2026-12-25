"use strict";

function loraInfo(name) {
  return request("/api/loras/info?" + new URLSearchParams({ name })).then(response => response.json());
}

async function chooseLora(current) {
  const dialog = element("dialog", "lora-picker");
  dialog.setAttribute("aria-label", "Choose a LoRA");
  const search = element("input");
  search.type = "search";
  search.placeholder = "Search models/loras…";
  search.setAttribute("aria-label", "Search LoRAs");
  const matches = element("div", "lora-matches");
  const controls = element("div", "dialog-actions");
  const result = new Promise(resolve => {
    const choose = name => { resolve(name); dialog.close(); };
    const browse = button("Browse…", async () => {
      browse.disabled = true;
      try {
        const response = await request("/api/loras/pick", {
          method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path: current }),
        });
        const { path } = await response.json();
        if (path && dialog.open) choose(path);
      } catch (error) { notice(error.message, true); }
      finally { browse.disabled = false; }
    });
    controls.append(browse, button("Cancel", () => dialog.close()));
    dialog.addEventListener("close", () => { dialog.remove(); resolve(null); }, { once: true });
    dialog.append(element("h2", "", "Choose a LoRA"), search, matches, controls);
    document.body.append(dialog);
    dialog.showModal();
    search.focus();
    matches.textContent = "Loading LoRAs…";
    request("/api/loras").then(response => response.json()).then(({ files }) => {
      const filter = () => {
        const query = search.value.trim().toLowerCase();
        const found = files.filter(name => name.toLowerCase().includes(query)).slice(0, 100);
        matches.replaceChildren(...found.map(name => button(name, () => choose(name))));
        if (!found.length) matches.append(element("p", "hint", "No matching LoRAs in models/loras."));
        return found;
      };
      search.addEventListener("input", filter);
      search.addEventListener("keydown", event => {
        if (event.key === "Enter") {
          const [first] = filter();
          if (first) choose(first);
        }
      });
      filter();
    }).catch(error => { matches.textContent = error.message; });
  });
  return result;
}

function renderLoraStack(node) {
  const tab = activeTab;
  const panel = element("div", "lora-stack");
  let raw;
  try { raw = JSON.parse(node.params.stack); }
  catch { raw = null; }
  const state = { stack_enabled: raw?.stack_enabled !== false,
    rows: (Array.isArray(raw) ? raw : Array.isArray(raw?.rows) ? raw.rows : [])
      .filter(row => row && typeof row === "object" && !Array.isArray(row)) };
  const details = new Map();
  const readInfo = name => {
    if (!details.has(name)) details.set(name, loraInfo(name));
    return details.get(name);
  };
  const commit = (refresh = true) => {
    if (!tabHasNode(tab, node)) return;
    const before = snapshot(tab);
    node.params.stack = JSON.stringify(state);
    if (tab === activeTab) invalidateDownstream([node.id]);
    recordChange(before, tab);
    if (refresh && tab === activeTab) redraw();
  };
  const copy = button("Copy triggers", async () => {
    try {
      const seen = new Set();
      const active = state.rows.filter(row => row.enabled !== false && row.name);
      const triggers = await Promise.all(active.map(async row =>
        typeof row.trigger_text === "string" ? row.trigger_text : (await readInfo(row.name)).trigger));
      const unique = triggers.flatMap(trigger => trigger.split(/\r?\n/))
        .filter(line => !line.trimStart().startsWith("#"))
        .flatMap(line => line.split(",")).map(word => word.trim().replace(/\s+/g, " "))
        .filter(word => {
          const key = word.toLowerCase();
          if (!key || seen.has(key)) return false;
          seen.add(key);
          return true;
        });
      if (!unique.length) { notice("The stack has no trigger words."); return; }
      await navigator.clipboard.writeText(unique.join(", "));
      notice("LoRA triggers copied.");
    } catch (error) { notice(error.message, true); }
  });
  copy.disabled = !state.stack_enabled || !state.rows.some(row => row.enabled !== false && row.name);
  const bypass = element("label", "lora-bypass");
  const bypassCheckbox = element("input");
  bypassCheckbox.type = "checkbox";
  bypassCheckbox.checked = !state.stack_enabled;
  bypassCheckbox.addEventListener("change", () => { state.stack_enabled = !bypassCheckbox.checked; commit(); });
  bypass.append(bypassCheckbox, element("span", "", "Bypass stack"));
  const controls = element("div", "lora-controls");
  controls.append(bypass, copy, button("+ Add LoRA", () => {
    state.rows.push({ name: "", enabled: true, strength: 1 });
    commit();
  }));
  panel.append(controls);
  for (const [index, row] of state.rows.entries()) {
    const section = element("div", "lora-row");
    const header = element("div", "lora-row-header");
    const enabled = element("input");
    enabled.type = "checkbox";
    enabled.checked = row.enabled !== false;
    enabled.setAttribute("aria-label", `Enable LoRA ${index + 1}`);
    enabled.addEventListener("change", () => { row.enabled = enabled.checked; commit(); });
    const name = typeof row.name === "string" ? row.name : "";
    const selectFile = button(name.split(/[\\/]/).pop() || "Choose a LoRA…", async () => {
      const before = node.params.stack;
      const next = await chooseLora(name);
      if (!next || next === name || node.params.stack !== before) return;
      row.name = next;
      delete row.trigger_text;
      commit();
    }, "lora-file");
    selectFile.title = name;
    const move = (caption, label, offset) => {
      const destination = index + offset;
      const action = button(caption, () => {
        state.rows.splice(index, 1);
        state.rows.splice(destination, 0, row);
        commit();
      });
      action.setAttribute("aria-label", label);
      action.title = label;
      action.disabled = destination < 0 || destination >= state.rows.length;
      return action;
    };
    const remove = button("×", () => { state.rows.splice(index, 1); commit(); });
    remove.setAttribute("aria-label", "Remove LoRA");
    remove.title = "Remove LoRA";
    header.append(enabled, selectFile, move("↑", "Move LoRA up", -1), move("↓", "Move LoRA down", 1), remove);
    const strength = element("div", "lora-strength");
    const range = element("input");
    const number = element("input");
    range.type = "range";
    number.type = "number";
    const value = Number.isFinite(row.strength) ? Math.max(-1, Math.min(2, row.strength)) : 1;
    for (const input of [range, number]) {
      input.min = "-1";
      input.max = "2";
      input.step = "0.01";
      input.value = value;
      input.setAttribute("aria-label", input === range ? "LoRA strength slider" : "LoRA strength");
      const update = next => {
        range.value = number.value = next;
        row.strength = next;
        commit(false);
      };
      input.addEventListener("change", () => update(input.value && Number.isFinite(input.valueAsNumber)
        ? Math.max(-1, Math.min(2, input.valueAsNumber)) : value));
      input.addEventListener("dblclick", () => update(1));
    }
    range.addEventListener("input", () => { number.value = range.value; });
    number.addEventListener("input", () => { range.value = number.value; });
    strength.append(element("span", "", "Strength"), range, number);
    const trigger = element("div", "lora-trigger");
    const words = element("input");
    words.type = "text";
    words.placeholder = "Trigger words";
    words.setAttribute("aria-label", "Trigger words");
    words.value = row.trigger_text ?? "";
    words.disabled = !name;
    const source = element("small", "hint", typeof row.trigger_text === "string" ? "Manual" : "");
    const reset = button("Reset", () => { delete row.trigger_text; commit(); });
    reset.title = "Restore automatic triggers";
    reset.disabled = typeof row.trigger_text !== "string";
    words.addEventListener("change", () => {
      row.trigger_text = words.value;
      source.textContent = "Manual";
      reset.disabled = false;
      commit(false);
    });
    trigger.append(words, source, reset);
    section.append(header, strength, trigger);
    panel.append(section);
    if (name) readInfo(name).then(info => {
      if (typeof row.trigger_text !== "string") {
        words.value = info.trigger;
        source.textContent = info.source;
      }
      if (info.preview && section.isConnected) {
        const url = "/api/loras/preview?" + new URLSearchParams({ name });
        const image = element("img", "lora-thumbnail");
        image.src = url;
        image.alt = "LoRA preview";
        section.insertBefore(image, strength);
        drawWires();
      }
    }).catch(error => { selectFile.title = error.message; });
  }
  return panel;
}
