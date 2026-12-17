(() => {
  "use strict";
  const open = document.getElementById("custom-nodes-manager-open");
  if (!open) return;
  const dialog = document.createElement("dialog");
  dialog.id = "custom-nodes-manager";
  dialog.setAttribute("aria-labelledby", "custom-nodes-manager-title");
  dialog.innerHTML = `
    <header><h2 id="custom-nodes-manager-title">Custom Nodes Manager</h2><button type="button" data-close aria-label="Close manager">×</button></header>
    <nav class="manager-tabs" aria-label="Manager views"><button type="button" data-tab="installed" aria-pressed="true">Installed<span data-update-count class="manager-update-count" hidden></span></button><button type="button" data-tab="registry" aria-pressed="false">Registry</button><button type="button" data-tab="missing" data-missing-tab hidden aria-pressed="false">Missing<span data-missing-count class="manager-missing-count"></span></button></nav>
    <div class="manager-controls manager-install-toolbar"><button type="button" data-url-toggle>Install from URL</button><button type="button" data-refresh hidden>Refresh</button><span data-refresh-status class="manager-hint" role="status" aria-live="polite"></span></div>
    <div data-url-panel hidden class="manager-url-panel">
      <label>GitHub repository URL <input type="url" data-install-url placeholder="https://github.com/owner/repository"></label>
      <label>Pack ID / installation folder <input type="text" data-install-id maxlength="48" placeholder="my_native_pack"></label>
      <p class="manager-hint">For a single NODE, use its exact technical ID. Native SpaghUI packs only.</p>
      <p class="manager-hint">A published stable GitHub release is required. To change the version of an installed URL pack, enter its existing repository URL and Pack ID.</p>
      <div class="manager-controls"><button type="button" data-url-install>Install</button><button type="button" data-url-cancel>Cancel</button></div>
    </div>
    <div data-version-panel hidden class="manager-url-panel">
      <strong data-version-title></strong>
      <p data-version-status class="manager-hint" role="status"></p>
      <label>Stable release <select data-version-select aria-label="Stable release"></select></label>
      <div class="manager-controls"><button type="button" data-version-apply>Install</button><button type="button" data-version-cancel>Cancel</button></div>
    </div>
    <section data-install-progress class="manager-progress" hidden aria-label="Installation progress">
      <strong data-install-status role="status" aria-live="polite"></strong>
      <progress data-install-activity aria-label="Installation in progress"></progress>
      <ol data-install-history></ol>
    </section>
    <pre data-install-error class="manager-error" role="status"></pre>
    <section data-installed-panel>
    <p class="manager-hint">Installed community packs · data/custom_nodes/</p>
    <p class="manager-hint">Only enable code you trust. Changes take effect after restarting SpaghUI.</p>
    <div class="manager-controls">
      <input type="search" placeholder="Search installed packs…" aria-label="Search installed packs" data-search>
      <select aria-label="Filter packs" data-filter><option value="all">All packs</option><option value="enabled">Enabled</option><option value="disabled">Disabled</option><option value="error">Errors</option><option value="updates">Updates available</option></select>
    </div>
    <p data-safe-status class="manager-hint" aria-live="polite"></p>
    <p data-status role="status" aria-live="polite"></p>
    <div data-packs class="manager-packs"></div>
    </section>
    <section data-registry-panel hidden>
      <p data-registry-hint class="manager-hint">Community registry · Browse and install native SpaghUI packs.</p>
      <div class="manager-controls" data-registry-filters>
        <input type="search" placeholder="Search packs, authors or nodes…" aria-label="Search registry" data-registry-search>
        <select aria-label="Filter by category" data-category><option value="all">All categories</option><option>Image</option><option>Video</option><option>Audio</option><option>Text</option><option>3D</option><option>Models</option><option>Utilities</option><option>Other</option></select>
      </div>
      <p data-registry-status role="status" aria-live="polite" class="manager-hint"></p>
      <p data-registry-error class="manager-error" role="status"></p>
      <div data-registry-packs class="manager-packs"></div>
    </section>
    <footer><span data-restart-status class="manager-hint" role="status" aria-live="polite"></span><button type="button" data-update-all hidden>Update All</button><button type="button" data-restart>Restart SpaghUI</button><button type="button" data-close>Close</button></footer>`;
  document.body.append(dialog);
  const get = selector => dialog.querySelector(selector);
  let state = null, busy = false, localStatusError = false, restarting = false;
  let view = "installed", registry = null, registryBusy = false, registryError = "";
  // Read the same graph and catalog used by SpaghUI's existing missing-node placeholders.
  // No persisted state is changed and no community code is imported to identify a pack.
  let missingTypes = new Map(), missingWorkflow = "";
  const browsingRegistry = () => view === "registry" || view === "missing";
  function scanMissing() {
    const found = new Map();
    if (typeof activeTab !== "undefined" && activeTab && typeof workflow === "function" &&
        typeof graphNodes === "function" && typeof missingNode === "function") {
      missingWorkflow = activeTab.label || "Current workflow";
      for (const {node} of graphNodes(workflow())) {
        if (missingNode(node)) found.set(node.type, (found.get(node.type) || 0) + 1);
      }
    } else missingWorkflow = "";
    missingTypes = found;
    get("[data-missing-tab]").hidden = !found.size;
    get("[data-missing-count]").textContent = String(found.size);
  }
  function missingForPack(pack) {
    return pack.nodes.filter(node => missingTypes.has(node.id));
  }
  function unresolvedTypes() {
    const known = new Set((registry?.available ? registry.packs : []).flatMap(pack => pack.nodes.map(n => n.id)));
    return [...missingTypes].filter(([id]) => !known.has(id));
  }
  function missingLabel(id, count) { return `${id}${count > 1 ? ` ×${count}` : ""}`; }
  function appendUnresolved(list) {
    const unknown = unresolvedTypes();
    if (!unknown.length) return;
    const section = element("div", "", "manager-missing-unresolved");
    section.append(element("strong", registry?.available && !registry.stale && !registryError ? "Not found in Registry" : "Not resolved from the available Registry"));
    section.append(element("p", "Check the original workflow's source, or use Install from URL if you know the native pack's repository and ID.", "manager-hint"));
    const items = element("ul");
    for (const [id, count] of unknown) items.append(element("li", missingLabel(id, count)));
    section.append(items); list.append(section);
  }
  const expanded = new Set();
  const versionResults = new Map();
  const registryReleases = new Map(), registrySelections = new Map();
  let registryReleaseObserver = null, registryReleaseQueue = new Set(), registryReleaseRunning = false, registryReleaseEpoch = 0;
  let registryForceReleases = false, refreshing = false;
  const versionRequests = new Map();
  let versionChoice = null, versionEpoch = 0, versionLoading = false, checkingVersions = false;
  let installGeneration = 0;
  let installJob = null, installStarting = false, installTimer = null, installPollBusy = false, installStatusError = "", installPollError = "";
  let batch = null;
  const updatingAll = () => batch?.running === true;
  const installing = () => updatingAll() || installStarting || installJob?.state === "running";
  const changing = () => busy || installing() || restarting || versionLoading || !!(batch?.stopped && installPollError);
  // Keep the main canvas's global keyboard and clipboard handlers out of this dialog.
  for (const event of ["keydown", "keyup", "copy", "paste", "cut"])
    dialog.addEventListener(event, e => e.stopPropagation());
  function element(tag, value, className) {
    const el = document.createElement(tag);
    if (value) el.textContent = value;
    if (className) el.className = className;
    return el;
  }
  const repositoryKey = url => url.toLowerCase();
  // Unordered/custom tags remain selectable manually in Registry. Never
  // infer an automatic upgrade from a different tag alone.
  function isNewerVersion(candidate, current) {
    const parse = tag => /^[vV]?(\d+(?:\.\d+){0,3})(?:\+[0-9A-Za-z.-]+)?$/.exec(tag || "")?.[1].split(".").map(BigInt);
    const a = parse(candidate), b = parse(current);
    if (!a || !b) return false;
    for (let i=0; i<Math.max(a.length,b.length); i++) {
      const x=a[i] ?? 0n, y=b[i] ?? 0n;
      if (x !== y) return x > y;
    }
    return false;
  }
  function updateAvailable(pack, info = pack?.installation && versionResults.get(repositoryKey(pack.installation.repository))) {
    if (!pack?.present || !pack.installation || pack.uninstallPending || pack.versionPending || !info?.latest || !isNewerVersion(info.latest, pack.installation.version)) return "";
    return `Update available: ${info.latest}${info.stale ? " (cached)" : ""}`;
  }
  function updateTargets() {
    return (state?.packs || []).filter(pack => updateAvailable(pack)).map(pack => {
      const info = versionResults.get(repositoryKey(pack.installation.repository));
      return {source:"update", id:pack.name, url:pack.installation.repository, version:info.latest};
    });
  }
  function updatesBlocked() {
    return changing() || !state || !!state.error || localStatusError || checkingVersions || refreshing || registryBusy || installPollBusy || !!installPollError;
  }
  function updatePack(name) {
    if (view !== "installed" || updatesBlocked()) return;
    const target = updateTargets().find(pack => pack.id === name);
    if (target) return startInstall(target, target.url);
  }
  function draw() {
    const count = state?.packs.filter(p => updateAvailable(p)).length || 0;
    const badge = get("[data-update-count]");
    badge.textContent = count ? String(count) : "";
    badge.hidden = !count;
    if (!state) return;
    get("[data-safe-status]").textContent = state.forcedSafeMode && state.startupSafeMode
      ? "Safe mode active for this start. Restart normally to load enabled packs." : "";
    drawRefresh();
    const message = state.error || (state.restartRequired ? "Restart SpaghUI to apply changes." : state.startupSafeMode ? "Safe mode is active." : `${state.packs.length} installed pack(s).`);
    get("[data-status]").textContent = message;
    const list = get("[data-packs]");
    list.replaceChildren();
    const query = get("[data-search]").value.trim().toLowerCase();
    const filter = get("[data-filter]").value;
    const packs = state.packs.filter(p => (!query || `${p.name} ${p.nodes.join(" ")}`.toLowerCase().includes(query)) &&
      (filter === "all" || (filter === "enabled" && p.enabled) || (filter === "disabled" && !p.enabled) || (filter === "error" && p.error) || (filter === "updates" && updateAvailable(p))));
    if (!packs.length) list.append(element("p", state.packs.length ? "No matching packs." : "No community packs installed. Place a native SpaghUI node package in data/custom_nodes/ and use Refresh in Registry.", "manager-hint"));
    for (const pack of packs) {
      const card = element("article", "", "manager-pack");
      if (pack.error) card.dataset.failed = "true";
      const details = element("div");
      details.append(element("strong", pack.name), element("p", `${pack.uninstallPending ? "Uninstall on restart" : pack.state} · ${pack.nodes.length} loaded node(s)`, "manager-hint"));
      if (pack.installation) {
        const info = versionResults.get(repositoryKey(pack.installation.repository));
        details.append(element("p", `Installed: ${pack.installation.version}${pack.versionPending ? ` · ${pack.versionPending.version} pending restart` : ""}${info?.latest === pack.installation.version ? " · Latest installed" : ""}`, "manager-hint"));
        const update = updateAvailable(pack, info);
        if (update) details.append(element("p", update, "manager-update-available"));
        if (info?.stale) details.append(element("p", "Cached releases (refresh failed).", "manager-hint"));
        if (info?.error) details.append(element("p", info.error, "manager-error"));
      }
      if (pack.nodes.length) details.append(element("p", pack.nodes.join(", "), "manager-hint"));
      if (pack.error) details.append(element("pre", pack.error, "manager-error"));
      const button = element("button", pack.enabled ? "Disable" : "Enable");
      button.type = "button";
      button.disabled = changing() || !!state.error || pack.uninstallPending || (!pack.enabled && !pack.present);
      button.addEventListener("click", () => {
        if (!pack.enabled && !window.confirm(`Enable ${pack.name}? Community Python code runs with SpaghUI's permissions. Only enable trusted packs.`)) return;
        if (pack.enabled && !window.confirm("Disable this pack on next start? Its nodes will remain in workflows as missing nodes.")) return;
        request({name: pack.name, enabled: !pack.enabled});
      });
      const uninstall = element("button", pack.uninstallPending ? "Uninstall pending" : "Uninstall", "manager-uninstall");
      uninstall.type = "button";
      uninstall.disabled = changing() || !!state.error || pack.uninstallPending;
      uninstall.addEventListener("click", () => {
        if (!window.confirm(`Uninstall ${pack.name}? The entire pack directory and any local version backups will be permanently deleted on the next start. Its nodes will remain in workflows as missing nodes. Shared Python dependencies will not be removed.`)) return;
        request({name: pack.name, uninstall: true});
      });
      card.append(details);
      if (updateAvailable(pack)) {
        const updateButton = element("button", "Update", "manager-update-pack");
        updateButton.type = "button";
        updateButton.disabled = updatesBlocked();
        updateButton.setAttribute("aria-label", `Update ${pack.name} to its latest stable release`);
        updateButton.addEventListener("click", () => updatePack(pack.name));
        card.append(updateButton);
      }
      card.append(button, uninstall); list.append(card);
    }
  }
  function compatibility(current, minimum) {
    // A build named x.y.z-anything (0.1.6-dev, 1.0.0-rc1, 1.0.0+local…) is compared as x.y.z:
    // it carries that version's features. Unknown versions stay unknown.
    const match = /^(\d+\.\d+\.\d+)(?:[-+].*)?$/.exec(current || "");
    if (!match) return "Compatibility unknown";
    const a = match[1].split(".").map(BigInt), b = minimum.split(".").map(BigInt);
    for (let i = 0; i < 3; i++) {
      if (a[i] < b[i]) return "Requires newer SpaghUI";
      if (a[i] > b[i]) break;
    }
    return "Meets minimum version";
  }
  function resetRegistryReleases(force = false) {
    registryReleaseEpoch++;
    registryReleases.clear(); registryReleaseQueue.clear();
    registryForceReleases = force;
  }
  function registryReleaseControls(pack, local, compat, updateNotice) {
    const controls = element("div", "", "manager-registry-actions");
    const select = element("select");
    select.setAttribute("aria-label", `Stable release for ${pack.name}`);
    const hint = element("p", "", "manager-hint");
    hint.setAttribute("role", "status");
    const install = element("button", local ? "Change version" : "Install");
    install.type = "button";
    const matching = local?.present && local.installation && local.installation.repository.toLowerCase() === pack.repository.toLowerCase();
    const current = matching ? local.installation.version : null;
    const canAct = !!state && !state.error && !localStatusError && !registry.stale && compat === "Meets minimum version" &&
      (!local || (matching && !local.uninstallPending && !local.versionPending));
    const key = `${pack.id}|${pack.repository}`;
    const row = element("div", "", "manager-registry-version-row");
    row.append(select);
    if (!local || matching) row.append(install);
    controls.append(row, hint);
    const updateButton = () => { install.disabled = changing() || registryBusy || !canAct || !select.value || select.value === current; };
    const paint = () => {
      const entry = registryReleases.get(pack.repository);
      const data = entry?.data;
      if (updateNotice) updateNotice.textContent = matching && !localStatusError && !state?.error ? updateAvailable(local, data || {}) : "";
      select.replaceChildren();
      if (!data?.versions.length) {
        const option = element("option", entry?.error ? "Releases unavailable" : data ? "No stable releases" : "Loading versions…");
        option.value = ""; select.append(option); select.disabled = true;
      } else {
        for (const tag of data.versions) {
          const option = element("option", `${tag}${tag === data.latest ? " (Latest)" : ""}${tag === current ? " (Installed)" : ""}`);
          option.value = tag; select.append(option);
        }
        const saved = registrySelections.get(key);
        select.value = data.versions.includes(saved) ? saved : data.versions.includes(current) ? current : data.latest || data.versions[0];
        select.disabled = changing() || registryBusy;
      }
      select.title = Array.from(select.options || select.children).find(option => option.value === select.value)?.textContent || "";
      const localHint = !state || state.error || localStatusError ? "Local status unknown" : local?.uninstallPending ? "Uninstall pending" : local?.versionPending ? `${local.versionPending.version} pending restart` : local && !local.present ? "Local pack missing" : local && !matching ? "Installed locally · version not managed for this repository" : current && !data?.versions.includes(current) ? `Installed: ${current}` : "";
      const releaseHint = entry?.error ? `${entry.error} · Refresh to retry.` : data?.stale ? "Cached releases (refresh failed)." : data?.truncated ? "Showing up to 1000 releases." : data?.warning || (data && !data.versions.length ? "A stable GitHub release is required." : "");
      hint.textContent = [localHint, releaseHint].filter(Boolean).join(" · ");
      updateButton();
    };
    select.addEventListener("change", () => { registrySelections.set(key, select.value); select.title = Array.from(select.options || select.children).find(option => option.value === select.value)?.textContent || ""; updateButton(); });
    install.addEventListener("click", () => {
      if (install.disabled || changing() || !canAct) return;
      const tag = select.value;
      if (!registryReleases.get(pack.repository)?.data?.versions.includes(tag) || tag === current) return;
      startInstall({source:local ? "update" : "registry", id:local ? local.name : pack.id, url:local ? local.installation.repository : pack.repository, version:tag}, pack.repository);
    });
    controls.registryRepository = pack.repository;
    controls.paintReleases = paint;
    paint();
    return controls;
  }
  async function loadRegistryReleases() {
    if (registryReleaseRunning) return;
    registryReleaseRunning = true;
    try {
      while (dialog.open && !restarting && !refreshing && browsingRegistry() && registryReleaseQueue.size) {
        const url = registryReleaseQueue.values().next().value;
        registryReleaseQueue.delete(url);
        if (registryReleases.has(url)) continue;
        const epoch = registryReleaseEpoch;
        registryReleases.set(url, {});
        let entry;
        try { entry = {data: await fetchVersions(url, registryForceReleases)}; }
        catch (error) { entry = {error: error.message}; }
        if (epoch !== registryReleaseEpoch) continue;
        registryReleases.set(url, entry);
        draw();
        for (const controls of get("[data-registry-packs]").querySelectorAll(".manager-registry-actions")) {
          if (controls.registryRepository === url) controls.paintReleases();
        }
      }
    } finally { registryReleaseRunning = false; }
  }
  function observeRegistryReleases(list) {
    if (!dialog.open || restarting || refreshing || !browsingRegistry() || registryBusy) return;
    const controls = list.querySelectorAll(".manager-registry-actions");
    const enqueue = control => {
      if (!registryReleases.has(control.registryRepository)) registryReleaseQueue.add(control.registryRepository);
    };
    if (typeof IntersectionObserver === "function") {
      registryReleaseObserver = new IntersectionObserver(entries => {
        if (!dialog.open || restarting || refreshing || !browsingRegistry() || registryBusy) return;
        for (const entry of entries) if (entry.isIntersecting) enqueue(entry.target);
        loadRegistryReleases();
      }, {root:list});
      controls.forEach(control => registryReleaseObserver.observe(control));
    } else { controls.forEach(enqueue); loadRegistryReleases(); }
  }
  function drawRegistry() {
    registryReleaseObserver?.disconnect();
    registryReleaseObserver = null;
    registryReleaseQueue.clear();
    drawRefresh();
    const list = get("[data-registry-packs]");
    const missingView = view === "missing";
    get("[data-registry-filters]").hidden = missingView;
    get("[data-registry-hint]").textContent = missingView
      ? `Missing node types in ${missingWorkflow || "current workflow"} · ${missingTypes.size} type(s) · ${[...missingTypes.values()].reduce((a,b) => a+b, 0)} node(s)`
      : "Community registry · Browse and install native SpaghUI packs.";
    const query = get("[data-registry-search]").value.trim().toLowerCase();
    const category = get("[data-category]").value;
    const status = get("[data-registry-status]");
    get("[data-registry-error]").textContent = [registryError, registry?.error, registry?.warning].filter(Boolean).join(" · ");
    if (!registry?.available) {
      status.textContent = registryBusy ? "Loading registry…" : "Registry unavailable. Click Refresh to retry.";
      list.replaceChildren();
      if (missingView) appendUnresolved(list);
      return;
    }
    // A managed pack may use different capitalization from the Registry URL.
    for (const pack of registry.packs) {
      // Release tags published with the Registry need no GitHub API request.
      const published = registry.releases?.[pack.id];
      if (published && !registryReleases.get(pack.repository)?.data) {
        registryReleases.set(pack.repository, {data:{repository:pack.repository, latest:published.latest,
          versions:published.versions, truncated:false, source:"registry"}});
      }
      if (!registryReleases.has(pack.repository)) {
        const existing = [...registryReleases.keys()].find(url => repositoryKey(url) === repositoryKey(pack.repository));
        if (existing && (registryReleases.get(existing)?.data || registryReleases.get(existing)?.error)) registryReleases.set(pack.repository, registryReleases.get(existing));
      }
    }
    const filtered = registry.packs.filter(p => missingView ? missingForPack(p).length > 0 : (category === "all" || category === p.category) &&
      (!query || [p.id, p.name, p.author, p.description, ...p.nodes.flatMap(n => [n.id, n.name])].join(" ").toLowerCase().includes(query)));
    const source = registry.stale ? "Cached (stale)" : registry.source === "online" ? "Online" : "Cached";
    const updated = registry.fetchedAt == null ? "" : ` · Updated ${new Date(registry.fetchedAt * 1000).toLocaleString()}`;
    status.textContent = `${missingView ? `${filtered.length} matching pack(s)` : `${filtered.length} / ${registry.packs.length} available pack(s)`} · ${source}${updated}${registryBusy ? " · Refreshing…" : ""}`;
    list.replaceChildren();
    if (!filtered.length && !missingView) list.append(element("p", registry.packs.length ? "No matching packs." : "The registry is empty.", "manager-hint"));
    for (const pack of filtered) {
      const card = element("article", "", "manager-pack manager-registry-pack");
      const details = element("div");
      details.append(element("strong", pack.name), element("p", `${pack.author} · ${pack.category} · ${pack.license} · ${pack.nodes.length} node(s)`, "manager-hint"), element("p", pack.description, "manager-description"));
      const compat = compatibility(registry.spaghuiVersion, pack.min_spaghui_version);
      details.append(element("p", `SpaghUI ≥ ${pack.min_spaghui_version} · ${compat}`, compat === "Requires newer SpaghUI" ? "manager-version-warning" : "manager-hint"));
      const links = element("div", "", "manager-registry-links");
      const repo = element("a", "Repository");
      // Backend validates the canonical GitHub URL; never insert registry text as HTML.
      if (/^https:\/\/github\.com\/[A-Za-z0-9][A-Za-z0-9-]{0,38}\/[A-Za-z0-9_.-]{1,100}$/.test(pack.repository)) {
        repo.href = pack.repository; repo.target = "_blank"; repo.rel = "noopener noreferrer";
        links.append(repo);
      }
      const disclosure = element("details", "", "manager-node-list");
      disclosure.open = expanded.has(pack.id);
      disclosure.append(element("summary", `View nodes (${pack.nodes.length})`));
      const nodes = element("ul");
      for (const node of pack.nodes) nodes.append(element("li", `${node.name} (${node.id})`));
      disclosure.append(nodes);
      disclosure.addEventListener("toggle", () => { if (disclosure.open) expanded.add(pack.id); else expanded.delete(pack.id); });
      links.append(disclosure); details.append(links);
      const updateNotice = element("p", "", "manager-update-available");
      details.append(updateNotice);
      const local = state?.packs.find(p => p.name.toLowerCase() === pack.id);
      const controls = registryReleaseControls(pack, local, compat, updateNotice);
      if (missingView) {
        const matched = missingForPack(pack);
        details.append(element("p", `Node missing: ${matched.map(n => missingLabel(n.id, missingTypes.get(n.id))).join(", ")}`, "manager-missing-types"));
        if (local) {
          if (local.error) details.append(element("pre", local.error, "manager-error"));
          const sameRepo = !local.installation || repositoryKey(local.installation.repository) === repositoryKey(pack.repository);
          const hint = local.uninstallPending ? "Uninstall pending · restart before reinstalling." : !local.present ? "Pack directory missing · remove the stale entry in Installed before reinstalling." : !sameRepo ? "Local pack ID belongs to another repository · check Installed." : local.versionPending || local.state === "pending" && local.enabled ? "Restart required to apply pending changes." : !local.enabled ? "Pack disabled." : state?.startupSafeMode ? "Safe Mode active · restart normally." : local.error ? "Pack failed to load · check its error or choose another release." : "Pack present but these node types are not loaded · check its version and exported nodes.";
          details.append(element("p", hint, "manager-hint"));
          if (local.present && !local.enabled && !local.uninstallPending && sameRepo) {
            const enable = element("button", "Enable");
            enable.type = "button";
            enable.disabled = changing() || !!state?.error || localStatusError;
            enable.addEventListener("click", () => {
              if (enable.disabled || changing() || !state || localStatusError || state.error || !state.packs.some(p => p.name === local.name && p.present && !p.enabled && !p.uninstallPending)) return;
              if (window.confirm(`Enable ${local.name}? Community Python code runs with SpaghUI's permissions. Only enable trusted packs.`)) request({name:local.name, enabled:true});
            });
            controls.append(enable);
          }
        }
      }
      card.append(details, controls);
      list.append(card);
    }
    if (missingView) appendUnresolved(list);
    observeRegistryReleases(list);
  }
  function drawRefresh() {
    get("[data-refresh]").hidden = !browsingRegistry();
    get("[data-refresh]").disabled = busy || installing() || restarting || refreshing || checkingVersions || registryBusy;
    const targets = updateTargets();
    const updateAll = get("[data-update-all]");
    updateAll.hidden = view !== "installed" || (!targets.length && !updatingAll());
    updateAll.disabled = updatesBlocked() || !targets.length;
    for (const button of get("[data-packs]").querySelectorAll(".manager-update-pack")) button.disabled = updatesBlocked();
    get("[data-refresh-status]").textContent = refreshing ? "Refreshing catalog and releases…" : checkingVersions ? "Checking updates…" : "";
  }
  function drawInstall() {
    const running = installing();
    drawRefresh();
    get("[data-version-apply]").disabled = changing() || !versionChoice || !get("[data-version-select]").value || get("[data-version-select]").value === versionChoice.current;
    get("[data-url-install]").disabled = changing() || !state || !!state.error || localStatusError;
    get("[data-url-toggle]").disabled = running || restarting;
    const progress = get("[data-install-progress]");
    const visible = !!batch || running || (installJob && installJob.state !== "idle");
    progress.hidden = !visible;
    progress.dataset.state = batch ? (batch.running ? "running" : batch.stopped || batch.results.some(r => !r.ok) ? "failed" : "done") : installStarting ? "running" : installJob?.state || "idle";
    if (batch) {
      const completed = batch.results.filter(r => r.ok).length;
      const failed = batch.results.length - completed;
      get("[data-install-status]").textContent = batch.running
        ? `Update All · ${batch.index + 1}/${batch.total} · ${batch.current.id} · ${installJob?.stage || "Starting update…"}`
        : `Update All · ${completed} staged, ${failed} failed${batch.stopped ? ` · Stopped (${batch.total - batch.results.length} not completed)` : ""}${completed ? " · Restart required" : ""}`;
    } else {
      get("[data-install-status]").textContent = installStarting ? "Starting installation…" : visible ? `${installJob?.name || ""} · ${installJob?.stage || ""}${installJob?.version ? ` · ${installJob.version}` : ""}` : "";
    }
    get("[data-install-activity]").hidden = !running;
    const history = get("[data-install-history]");
    history.replaceChildren();
    for (const result of batch?.results || []) {
      const item = element("li", `${result.id} · ${result.version} · ${result.ok ? "Staged" : `Failed: ${result.error}`}`);
      item.dataset.state = result.ok ? "done" : "failed";
      history.append(item);
    }
    const stages = batch && !batch.running ? [] : installJob?.history || [];
    stages.forEach((stage, i) => {
      const last = i === stages.length - 1;
      const item = element("li", stage);
      item.dataset.state = last ? (installJob.state === "failed" ? "failed" : running ? "running" : "done") : (installJob.state === "failed" && i === stages.length - 2 ? "failed" : "done");
      history.append(item);
    });
    get("[data-install-error]").textContent = [installStatusError, installPollError, batch && !batch.running ? "" : installJob?.error].filter(Boolean).join("\n");
    get("[data-restart]").disabled = changing() || !state || localStatusError;
    dialog.querySelectorAll("[data-close]").forEach(button => button.disabled = restarting || updatingAll());
    draw(); drawRegistry();
  }
  async function restartSpaghUI() {
    if (changing() || !state || localStatusError) return;
    if (!window.confirm("Restart SpaghUI now? Open workflows will be preserved. Any pending pack changes will be applied.")) return;
    const message = get("[data-restart-status]");
    let saved = false, sent = false, rejected = false;
    restarting = true; drawInstall();
    try {
      const beforeResponse = await fetch("/api/updates", {cache:"no-store"});
      const before = await beforeResponse.json();
      if (!beforeResponse.ok || !before.instance || !before.project) throw new Error(before.error || "Cannot identify the running server.");
      if (before.busy) throw new Error("An update operation is already running.");
      // Same one-shot browser session handoff as Settings > Updates.
      if (typeof saveUpdateSession !== "function" || typeof sessionReady === "undefined" || !sessionReady) throw new Error("Workflow session is not ready. Restart refused.");
      saveUpdateSession(); saved = true;
      message.textContent = "Restarting SpaghUI… Open workflows will be restored.";
      sent = true;
      const response = await fetch("/api/updates/restart", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({normalMode:true})});
      if (!response.ok) {
        rejected = true;
        const data = await response.json();
        throw new Error(data.error || `HTTP ${response.status}`);
      }
      for (let attempt = 0; attempt < 900; attempt++) {
        await new Promise(resolve => setTimeout(resolve, 1000));
        try {
          const response = await fetch("/api/updates", {cache:"no-store", signal:AbortSignal.timeout(3000)});
          const next = await response.json();
          if (response.ok && next.instance && next.instance !== before.instance && next.project === before.project) {
            window.location.reload(); return;
          }
        } catch {}
      }
      throw new Error("Server not ready. Relaunch SpaghUI; the workflow session is preserved in this tab.");
    } catch (error) {
      if (saved && (!sent || rejected)) { try { sessionStorage.removeItem("spaghui.restart-session"); } catch {} }
      message.textContent = error.message;
      restarting = false; drawInstall();
    }
  }
  function scheduleInstallPoll() {
    clearTimeout(installTimer);
    if (!restarting && (installing() || (dialog.open && installPollError))) installTimer = setTimeout(pollInstall, 250);
  }
  async function pollInstall() {
    if (installPollBusy || installStarting || restarting || updatingAll()) return;
    installPollBusy = true;
    const generation = installGeneration;
    try {
      const response = await fetch("/api/manager/install", {cache:"no-store"});
      const data = await response.json();
      if (!response.ok || !["idle","running","done","failed"].includes(data.state)) throw new Error(data.error || "Invalid installation status");
      const wasRunning = installJob?.state === "running", recovering = !!installPollError;
      if (generation !== installGeneration) return;
      installJob = data; installPollError = "";
      if ((wasRunning || recovering) && data.state !== "running" || data.state === "done" && (!state || !state.restartRequired)) await request();
    } catch (error) { installPollError = `Installation status: ${error.message}`; }
    finally { installPollBusy = false; drawInstall(); scheduleInstallPoll(); }
  }
  async function startInstall(payload, repository) {
    if (changing()) return;
    if (!window.confirm(`${payload.source === "update" ? "Change version of" : "Install and enable"} ${payload.id} (${payload.version}) from ${repository}?\nOnly install trusted native SpaghUI packs. Community code runs with your permissions; requirements.txt may add compatible packages to the shared Python environment; existing versions are protected. Stop other workflows before installing. Version changes replace the pack directory; the previous directory is temporarily backed up until the new pack loads successfully. Shared Python dependencies are not rolled back. Restart required.`)) return;
    batch = null;
    installGeneration++;
    installStarting = true; installStatusError = ""; installJob = null; drawInstall();
    try {
      const response = await fetch("/api/manager/install", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({...payload, confirmed:true})});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
      installJob = data;
      get("[data-url-panel]").hidden = true;
      closeVersion();
      if (data.state !== "running") await request();
    } catch (error) { installStatusError = error.message; }
    finally { installStarting = false; drawInstall(); scheduleInstallPoll(); }
  }
  async function updateAll() {
    const targets = updateTargets();
    if (view !== "installed" || updatesBlocked() || !targets.length) return;
    if (!window.confirm(`Update ${targets.length} pack(s) to their latest known stable release?\n${targets.map(p => `${p.id} → ${p.version}`).join("\n")}\n\nOnly update trusted packs. New shared Python dependencies may be added and are not rolled back. Updates are staged one at a time; restart SpaghUI once when finished.`)) return;
    clearTimeout(installTimer);
    installGeneration++;
    installStatusError = ""; installPollError = ""; installJob = null;
    batch = {running:true, total:targets.length, index:0, current:targets[0], results:[], stopped:false};
    closeVersion(); get("[data-url-panel]").hidden = true;
    drawInstall();
    try {
      for (let i = 0; i < targets.length; i++) {
        const target = targets[i];
        batch.index = i; batch.current = target; installJob = null; drawInstall();
        // Use the existing single-job API; never run two pip operations in parallel.
        const response = await fetch("/api/manager/install", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({...target, confirmed:true}), signal:AbortSignal.timeout(30000)});
        let data = await response.json();
        if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
        while (true) {
          if (data.name !== target.id || !["running", "done", "failed"].includes(data.state)) throw new Error("Unexpected installation status; batch stopped.");
          installJob = data; drawInstall();
          if (data.state !== "running") break;
          await new Promise(resolve => setTimeout(resolve, 250));
          const status = await fetch("/api/manager/install", {cache:"no-store", signal:AbortSignal.timeout(15000)});
          data = await status.json();
          if (!status.ok) throw new Error(data.error || `HTTP ${status.status}`);
        }
        // A confirmed pack failure is independent of the remaining jobs.
        batch.results.push({id:target.id, version:target.version, ok:data.state === "done", error:data.error || "Update failed"});
      }
    } catch (error) {
      batch.stopped = true;
      installStatusError = `${batch.current.id}: ${error.message}. Remaining updates not started. Check the installation status before retrying.`;
      // A lost response may mean a job is still running. Let the ordinary poller recover its status.
      installPollError = "Checking installation status…";
    } finally {
      await request();
      batch.running = false;
      drawInstall();
      if (batch.stopped) await pollInstall();
      else scheduleInstallPoll();
    }
  }
  get("[data-update-all]").addEventListener("click", updateAll);
  get("[data-url-toggle]").addEventListener("click", () => { const panel = get("[data-url-panel]"); panel.hidden = !panel.hidden; if (!panel.hidden) get("[data-install-url]").focus(); });
  get("[data-url-cancel]").addEventListener("click", () => { get("[data-url-panel]").hidden = true; });
  get("[data-url-install]").addEventListener("click", () => {
    const url = get("[data-install-url]").value.trim(), id = get("[data-install-id]").value.trim();
    if (!/^https:\/\/github\.com\/[A-Za-z0-9][A-Za-z0-9-]{0,38}\/[A-Za-z0-9_.-]{1,100}\/?$/.test(url) || !/^[a-z0-9][a-z0-9_-]{0,47}$/.test(id)) {
      installStatusError = "Enter a public GitHub repository URL and a valid lowercase Pack ID."; drawInstall(); return;
    }
    const local = state?.packs.find(p => p.name.toLowerCase() === id);
    if (local) {
      const repo = local.installation?.repository;
      if (!local.present || !repo || repo.toLowerCase() !== url.replace(/\/$/, "").toLowerCase() || local.uninstallPending || local.versionPending) {
        installStatusError = "Pack ID already exists or has a pending change. Use its original repository and a managed installation."; drawInstall(); return;
      }
      chooseVersion({source:"update", id:local.name, url:repo}, local.installation.version);
    } else chooseVersion({source:"url", id, url});
  });
  async function fetchVersions(url, refresh = false) {
    const key = repositoryKey(url);
    const active = versionRequests.get(key);
    if (active) {
      if (!refresh || active.refresh) return active.promise;
      try { await active.promise; } catch {}
      return fetchVersions(url, true);
    }
    const promise = (async () => {
      const response = await fetch(`/api/manager/versions?url=${encodeURIComponent(url)}${refresh ? "&refresh=1" : ""}`, {cache:"no-store"});
      const data = await response.json();
      if (!response.ok || !Array.isArray(data.versions)) throw new Error(data.error || "Cannot retrieve releases.");
      versionResults.set(key, data);
      return data;
    })();
    versionRequests.set(key, {promise, refresh});
    try { return await promise; }
    finally { if (versionRequests.get(key)?.promise === promise) versionRequests.delete(key); }
  }
  function closeVersion() {
    versionEpoch++; versionLoading = false; versionChoice = null;
    get("[data-version-panel]").hidden = true;
  }
  async function chooseVersion(payload, current = null) {
    if (changing()) return;
    const epoch = ++versionEpoch;
    versionChoice = {payload, current}; versionLoading = true;
    get("[data-version-panel]").hidden = false;
    get("[data-version-title]").textContent = `${payload.id} · ${current ? `Installed: ${current}` : "Choose version"}`;
    get("[data-version-status]").textContent = "Loading stable releases…";
    const select = get("[data-version-select]"); select.replaceChildren();
    get("[data-version-apply]").textContent = current ? "Change version" : "Install";
    drawInstall();
    try {
      const data = await fetchVersions(payload.url);
      if (epoch !== versionEpoch) return;
      for (const tag of data.versions) {
        const option = element("option", `${tag}${tag === data.latest ? " (Latest)" : ""}${tag === current ? " (Installed)" : ""}`);
        option.value = tag; select.append(option);
      }
      if (data.latest) select.value = data.latest;
      get("[data-version-status]").textContent = data.versions.length ? (data.truncated ? "Showing up to 1000 releases." : "Stable releases only. Older versions may have different compatibility.") : "No stable release found.";
      if (data.stale) get("[data-version-status]").textContent += ` Cached list (refresh failed: ${data.error}). Installation still requires GitHub.`;
      else if (data.source === "cache") get("[data-version-status]").textContent += " Cached list · use Refresh to update.";
      if (data.warning) get("[data-version-status]").textContent += ` ${data.warning}`;
    } catch (error) { if (epoch === versionEpoch) get("[data-version-status]").textContent = error.message; }
    finally { if (epoch === versionEpoch) { versionLoading = false; drawInstall(); } }
  }
  get("[data-version-cancel]").addEventListener("click", () => { closeVersion(); drawInstall(); });
  get("[data-version-select]").addEventListener("change", drawInstall);
  get("[data-version-apply]").addEventListener("click", () => {
    if (!versionChoice || changing()) return;
    const tag = get("[data-version-select]").value;
    if (!tag || tag === versionChoice.current) return;
    startInstall({...versionChoice.payload, version:tag}, versionChoice.payload.url);
  });
  async function checkInstalledVersions(force = false) {
    if (checkingVersions || !state || localStatusError || restarting) return;
    const urls = new Map();
    for (const pack of state.packs) {
      if (pack.present && pack.installation && !pack.uninstallPending) {
        const key = repositoryKey(pack.installation.repository);
        if (!urls.has(key)) urls.set(key, pack.installation.repository);
      }
    }
    if (!urls.size) return;
    checkingVersions = true; drawRefresh();
    try {
      // Packs listed in the Registry take their versions from its releases.json: no GitHub API request.
      // The server keeps the Registry for an hour, so this only downloads it when that copy is older.
      if (!force) await requestRegistry();
      const published = new Map((registry?.packs || []).filter(pack => registry.releases?.[pack.id])
        .map(pack => [repositoryKey(pack.repository), registry.releases[pack.id]]));
      for (const url of urls.values()) {
        if (!dialog.open || restarting) break;
        let entry;
        const release = published.get(repositoryKey(url));
        if (release) {
          const data = {repository:url, latest:release.latest, versions:release.versions, truncated:false, source:"registry"};
          versionResults.set(repositoryKey(url), data); entry = {data};
        } else try { entry = {data: await fetchVersions(url, force)}; }
        catch (error) {
          const previous = versionResults.get(repositoryKey(url));
          if (previous?.versions) {
            const data = {...previous, stale:true, error:error.message};
            versionResults.set(repositoryKey(url), data); entry = {data};
          } else {
            versionResults.set(repositoryKey(url), {error:error.message});
            entry = {error:error.message};
          }
        }
        // Update dropdowns in place and seed them even when the Registry is not open.
        const matchingUrls = new Set([url, ...registryReleases.keys(), ...(registry?.packs || []).map(p => p.repository)]);
        for (const key of matchingUrls) {
          if (repositoryKey(key) === repositoryKey(url)) registryReleases.set(key, entry);
        }
        draw();
        for (const controls of get("[data-registry-packs]").querySelectorAll(".manager-registry-actions")) {
          if (repositoryKey(controls.registryRepository) === repositoryKey(url)) controls.paintReleases();
        }
      }
    } finally { checkingVersions = false; drawRefresh(); }
  }
  async function refreshManager() {
    if (busy || installing() || restarting || refreshing || checkingVersions || registryBusy) return;
    refreshing = true;
    resetRegistryReleases(true);
    drawRefresh();
    try {
      await Promise.all([request(), requestRegistry(true)]);
      await checkInstalledVersions(true);
    } finally {
      refreshing = false;
      drawInstall();
    }
  }
  let registryRequest = null;
  function requestRegistry(refresh = false) {
    // Callers share the request in flight, so they all wait for the same Registry data.
    if (registryRequest) return registryRequest;
    if (restarting) return Promise.resolve();
    registryRequest = loadRegistry(refresh).finally(() => { registryRequest = null; });
    return registryRequest;
  }
  async function loadRegistry(refresh) {
    registryBusy = true; registryError = ""; drawRegistry();
    try {
      const response = await fetch(`/api/manager/registry${refresh ? "?refresh=1" : ""}`, {cache:"no-store"});
      const data = await response.json();
      if (!response.ok || !Array.isArray(data.packs)) throw new Error(data.error || `HTTP ${response.status}`);
      // A render during the request may have seeded the menus from the previous catalog.
      // Invalidate those values and any outstanding per-repository responses before repainting.
      resetRegistryReleases(refresh);
      registry = data;
    } catch (error) {
      registryError = `Registry: ${error.message}`;
      if (registry) registry = {...registry, stale: true};
    } finally { registryBusy = false; drawRegistry(); }
  }
  function selectView(next) {
    view = next === "missing" && !missingTypes.size ? "installed" : next;
    if (!browsingRegistry()) { registryReleaseObserver?.disconnect(); registryReleaseQueue.clear(); }
    dialog.querySelectorAll("[data-tab]").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.tab === view)));
    get("[data-installed-panel]").hidden = view !== "installed";
    get("[data-registry-panel]").hidden = !browsingRegistry();
    drawRefresh();
    if (browsingRegistry()) { drawRegistry(); requestRegistry(); }
  }
  async function request(payload) {
    if (busy || restarting) return;
    busy = true; draw(); get("[data-status]").textContent = "Loading…";
    try {
      const response = await fetch(payload ? "/api/manager/configure" : "/api/manager", payload ? {
        method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(payload)
      } : {cache:"no-store"});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
      if (!Array.isArray(data.packs)) throw new Error("Invalid manager status from server.");
      state = data; localStatusError = false;
      busy = false; drawInstall();
    } catch (error) {
      busy = false; draw();
      get("[data-safe-status]").textContent = "";
      get("[data-status]").textContent = `Manager: ${error.message}`;
      localStatusError = true;
      drawInstall();
    }
  }
  open.addEventListener("click", async () => {
    if (dialog.open) return;
    scanMissing();
    if (view === "missing" && !missingTypes.size) selectView("installed");
    dialog.showModal();
    if (!refreshing && !checkingVersions) resetRegistryReleases();
    const local = request();
    pollInstall();
    if (browsingRegistry()) requestRegistry();
    await local;
    if (dialog.open && !refreshing) await checkInstalledVersions();
  });
  dialog.querySelectorAll("[data-close]").forEach(button => button.addEventListener("click", () => { if (!restarting && !updatingAll()) dialog.close(); }));
  dialog.addEventListener("cancel", event => { if (restarting || updatingAll()) event.preventDefault(); });
  get("[data-restart]").addEventListener("click", restartSpaghUI);
  get("[data-refresh]").addEventListener("click", refreshManager);
  dialog.querySelectorAll("[data-tab]").forEach(button => button.addEventListener("click", () => selectView(button.dataset.tab)));
  get("[data-registry-search]").addEventListener("input", drawRegistry);
  get("[data-category]").addEventListener("change", drawRegistry);
  get("[data-search]").addEventListener("input", draw);
  get("[data-filter]").addEventListener("change", draw);
  drawInstall();
})();
