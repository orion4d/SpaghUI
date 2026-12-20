"use strict";

// Narrow adapter for the native CreaPrompt Dynamic editor. Never accept a raw
// hidden widget, CSV filename, route or arbitrary preset content from a client.
const mcpCrea = (() => {
  const base = "/custom_nodes/creaprompt/";
  const random = "🎲random";
  const record = value => value !== null && typeof value === "object" && !Array.isArray(value);
  function safeName(name) {
    return typeof name === "string" && name.length > 0 && name.length <= 200 &&
      name === name.trim() && !/[\\/:*?"<>|\x00-\x1f%]/.test(name) && !/^[.]|[.]$/.test(name) &&
      !/^(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)/i.test(name) && mcpSafeKey(name);
  }
  function presetName(name) {
    return safeName(name) && !/^(?:default_combos)(?:\.|$)/i.test(name) && !/\.txt$/i.test(name);
  }
  function parse(raw) {
    let values;
    try { values = JSON.parse(raw); } catch { throw new Error("Unreadable CreaPrompt categories."); }
    if (!record(values) || !Object.entries(values).every(([key, value]) =>
      safeName(key) && typeof value === "string" && value.length <= 65536 && !/[\r\n\0]/.test(value))) {
      throw new Error("Invalid CreaPrompt category selection.");
    }
    return values;
  }
  function summary(node) {
    const field = definitions[node.type]?.fields?.__csv_json;
    if (node.type !== "creaprompt_dynamic" || !field || field.password || node.inputs.__csv_json != null) {
      throw new Error("Select an installed CreaPrompt Dynamic node.");
    }
    const p = node.params;
    const linked = ["CreaPrompt_Collection", "Enhancer", "Use_categories"].some(k => node.inputs[k] != null);
    const enabled = p.Enhancer === "enabled" ? p.Use_categories !== false : p.CreaPrompt_Collection !== "enabled";
    return { categories: parse(p.__csv_json ?? field.default), categories_used: linked ? null : enabled,
      ...(linked ? { warning: "Category use depends on connected inputs." } : enabled ? {} :
        { warning: "Categories are ignored by these Collection / Enhancer settings. Changing categories leaves those settings intact." }) };
  }
  async function get(route, options) {
    const response = await fetch(base + route, { cache: "no-store", redirect: "error",
      signal: AbortSignal.timeout(6000), ...options });
    if (!response.ok) throw new Error("CreaPrompt request failed (" + response.status + "). Check the installed pack.");
    return response;
  }
  async function catalog() {
    const [files, names] = await Promise.all(["csv_list", "presets_list"].map(async route => (await get(route)).json()));
    const csv = new Map();
    for (const file of files) {
      if (!safeName(file) || !file.endsWith(".csv")) continue;
      const label = file.slice(0, -4).replace(/^\d+_\d*/, "");
      if (safeName(label)) csv.set(label, file);
    }
    const presets = names.filter(name => typeof name === "string" && name.endsWith(".txt"))
      .map(name => name.slice(0, -4)).filter(presetName).sort();
    return { csv, presets };
  }
  async function choices(csv, key) {
    const file = csv.get(key);
    if (!file) throw new Error("Unknown CreaPrompt category: " + key);
    const lines = await (await get("csv/" + encodeURIComponent(file))).text();
    return [...new Set(["disabled", random, ...lines.split("\n").map(v => v.trim()).filter(Boolean)])];
  }
  async function loadPreset({ presets, csv }, name) {
    if (!presets.includes(name)) throw new Error("Unknown preset. Use inspect_creaprompt first.");
    const raw = await (await get("presets/" + encodeURIComponent(name + ".txt"))).text();
    const mapped = new Map();
    for (const [label, value] of Object.entries(parse(raw))) {
      // Older distributed presets used spaces for two of the underscored CSV labels.
      const key = csv.has(label) ? label : label.replaceAll(" ", "_");
      if (!csv.has(key) || mapped.has(key)) throw new Error("Missing or ambiguous preset category: " + label);
      mapped.set(key, value);
    }
    return Object.fromEntries(mapped);
  }
  function inspectMulti(node, cmd, page, tab) {
    const path = cmd.node_id.split("/").slice(0, -1);
    const graph = graphAt(workflow(tab), path);
    const inputs = {}, unresolved = [];
    for (const key of ["Multi_prompts", "prefix", "suffix", "seed_base"]) {
      const link = connection(node.inputs[key]);
      if (link) inputs[key] = { node: qualifyNode(link.node, path), port: link.port };
    }
    // A wired widget's stored value is dormant. Only read public literals;
    // resolving arbitrary upstream nodes would require running the workflow.
    function text(key) {
      if (!inputs[key]) return node.params[key] ?? definitions[node.type].fields[key]?.default ?? "";
      const link = connection(node.inputs[key]);
      const src = graph.nodes.find(n => n.id === link.node);
      const field = src?.type === "text" ? "value" :
        src?.type === "primitive" && src.params.mode === "text" ? "text" : null;
      if (field && link.port === "out" && src.inputs[field] == null && !nodeMode(src, graph.groups) &&
          mcpCanSet(definitions[src.type]?.fields[field], field, definitions[src.type], src)) {
        const value = publicNodeParams(src)[field];
        if (typeof value === "string" && value.length <= 65536) return value;
      }
      unresolved.push(key);
      return null;
    }
    const body = text("Multi_prompts");
    const out = { multi_prompts: true, connected: Object.keys(inputs).length > 0,
      connected_inputs: inputs, prefix: text("prefix"), suffix: text("suffix") };
    if (unresolved.length) out.warning = "Dynamic inputs, inspect upstream nodes: " + unresolved.join(", ");
    if (body !== null) {
      const lines = body.trim().split("\n");
      out.prompt_count = lines.length;
      out.prompts = page(lines, cmd).map((prompt, i) => ({ number: (cmd.offset ?? 0) + i + 1, prompt }));
    }
    return out;
  }
  async function inspect(node, cmd, page, tab) {
    if (node.type === "creaprompt_multi_prompts") return inspectMulti(node, cmd, page, tab);
    summary(node);
    const sources = await catalog();
    const out = { available_categories: [...sources.csv.keys()], presets: sources.presets };
    if (cmd.preset != null) out.preset_categories = await loadPreset(sources, cmd.preset);
    if (cmd.category != null) {
      const term = (cmd.search ?? "").toLowerCase();
      const values = (await choices(sources.csv, cmd.category)).filter(v => v.toLowerCase().includes(term));
      Object.assign(out, { category: cmd.category, total_values: values.length, values: page(values, cmd) });
    }
    return { ...out, ...summary(node) };
  }
  async function edit(node, op) {
    const current = summary(node).categories;
    const updates = op.categories ?? {};
    if (!record(updates) || (op.replace_all !== undefined && typeof op.replace_all !== "boolean") ||
        (op.preset != null && op.replace_all) ||
        (!Object.keys(updates).length && !op.replace_all && op.preset == null)) {
      throw new Error("Specify category changes, replace_all or a preset.");
    }
    const sources = await catalog();
    const from = op.preset != null ? await loadPreset(sources, op.preset) : op.replace_all ? {} : current;
    const selected = new Map(Object.entries(from));
    const validate = new Set(op.preset != null ? selected.keys() : []);
    for (const [label, value] of Object.entries(updates)) {
      if (value === null && selected.has(label)) {
        selected.delete(label);
        validate.delete(label);
      } else {
        if (!sources.csv.has(label) || typeof value !== "string") throw new Error("Invalid category or value: " + label);
        selected.set(label, value === "random" ? random : value);
        validate.add(label);
      }
    }
    await Promise.all([...validate].map(async label => {
      const value = selected.get(label);
      if (value !== random && value !== "disabled" && !(await choices(sources.csv, label)).includes(value)) {
        throw new Error("Invalid choice for " + label + ". List values with inspect_creaprompt.");
      }
    }));
    const encoded = JSON.stringify(Object.fromEntries(selected));
    if (encoded.length > definitions[node.type].fields.__csv_json.maximumLength) throw new Error("Too many categories.");
    if (encoded !== JSON.stringify(current)) node.params.__csv_json = encoded;
    return summary(node);
  }
  async function manage(node, cmd, guard) {
    const { name, operation, confirm } = cmd;
    if (!presetName(name) || !["save", "delete"].includes(operation) || (operation === "save" && name.length < 2)) {
      throw new Error("Use save or delete and a valid preset name without extension.");
    }
    const { presets } = await catalog();
    const existing = presets.find(n => n.toLowerCase() === name.toLowerCase());
    if ((operation === "delete" || existing) && existing !== name) throw new Error("Use the exact existing preset name.");
    if (existing && confirm !== true) throw new Error("Explicit confirmation required to overwrite or delete a preset.");
    const { categories } = summary(node);
    const save = operation === "save";
    const route = save ? "save_preset" : "delete_preset/" + encodeURIComponent(name + ".txt");
    guard();
    await get(route, { method: "POST",
      headers: { "Content-Type": "application/json", ...(!save && { "X-HTTP-Method-Override": "DELETE" }) },
      body: JSON.stringify(save ? { name, content: JSON.stringify(categories, null, 2) } : {}) });
    return { preset: name, operation, changed_on_disk: true };
  }
  return { inspect, summary, edit, manage };
})();
