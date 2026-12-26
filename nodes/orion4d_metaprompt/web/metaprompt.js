import { api, makeProxy } from "./bridge.js";
import {
    ensureCSS, MAX_SEED, DEFAULT_NAV_LOCK, randSeed, escHtml, debounce, makeGroup, makeTextBlock,
    normalizeSeed, resolveGroupIndex, resolveGroupLine, resolveGroupPart, sanitizeState,
    normalizePathForCompare, apiListDir, apiReadFile, stopComfyEvents, copyText,
} from "./prompt-utils.js";

// ─────────────────────────────────────────────
// Extension
// ─────────────────────────────────────────────
function initNode() {
    const node = this;

    let wState = node.widgets?.find(w => w.name === "metaprompt_state_json");
    if (!wState) {
        wState = node.addWidget("text", "metaprompt_state_json", "{}", () => {}, { hidden: true });
    }
    function hideStateWidget() {
        if (!wState) return;
        wState.hidden = true;
        wState.type = "hidden";
        wState.options = wState.options || {};
        wState.options.hidden = true;
        wState.computeSize = () => [0, -4];
        wState.draw = () => {};
    }
    hideStateWidget();

    let groups = [makeGroup({ index: 0 })];
    let customRoot = "";
    let navLock = DEFAULT_NAV_LOCK;
    let navLockEnabled = true;
    let comfyRoot = "";
    let settingsCollapsed = true;
    let previewOverride = "";
    let previewCollapsed = false;
    let dragSrcIdx = null;
    let appDom = null;

    // ── Node mini UI ──
    const mini = document.createElement("div");
    mini.className = "lsm-node-root";
    mini.innerHTML = `
        <div class="lsm-node-top">
            <div class="lsm-node-title">🧠 MetaPrompt</div>
            <button class="lsm-node-open">Open APP</button>
        </div>
        <div class="lsm-node-preview">—</div>
        <div class="lsm-node-footer">
            <span class="lsm-node-status">0 active block</span>
            <button class="lsm-node-auto" title="Restore automatic output">↺ Auto</button>
        </div>
    `;
    node.addDOMWidget("metaprompt_compact_ui", "div", mini, {});
    node.size = [360, 170];

    const miniOpen = mini.querySelector(".lsm-node-open");
    const miniPreview = mini.querySelector(".lsm-node-preview");
    const miniStatus = mini.querySelector(".lsm-node-status");
    const miniAuto = mini.querySelector(".lsm-node-auto");
    stopComfyEvents(mini);

    miniOpen.addEventListener("click", () => openApp());
    miniAuto.addEventListener("click", () => {
        previewOverride = "";
        syncWidgets();
        renderAppPreview();
    });

    api.fetchApi("/orion4d/metaprompt/comfy_root")
        .then(r => r.json())
        .then(d => { comfyRoot = d.root ?? ""; if (appDom) renderAppSettings(); })
        .catch(() => {});

    // ───────────────── State / preview / sync ─────────────────
    function computeOutput() {
        if (previewOverride !== "") return previewOverride;
        const parts = [];
        const seps = [];
        for (const g of groups) {
            const part = resolveGroupPart(g);
            if (part === null) continue;
            parts.push(part);
            seps.push((g.separator ?? ", ").replace(/\\n/g, "\n").replace(/\\t/g, "\t"));
        }
        return parts.length
            ? parts.reduce((acc, p, i) => acc + (i === 0 ? "" : seps[i - 1] ?? ", ") + p, "")
            : "—";
    }
    function activeCount() {
        return groups.filter(g => resolveGroupPart(g) !== null).length;
    }
    function updateMini() {
        const out = computeOutput();
        miniPreview.textContent = out;
        miniPreview.classList.toggle("overridden", previewOverride !== "");
        miniAuto.classList.toggle("visible", previewOverride !== "");
        const active = activeCount();
        miniStatus.textContent = `${active} active block${active > 1 ? "s" : ""} · ${groups.length} total`;
    }
    function syncWidgets() {
        const state = sanitizeState(groups, { previewOverride, previewCollapsed, customRoot, navLock, navLockEnabled, settingsCollapsed });
        const stateJson = JSON.stringify(state);
        if (wState) {
            hideStateWidget();
            wState.value = stateJson;
            const wi = node.widgets?.indexOf(wState) ?? -1;
            if (wi >= 0) {
                node.widgets_values = node.widgets_values || [];
                node.widgets_values[wi] = stateJson;
            }
        }
        node.properties = node.properties || {};
        node.properties.metaprompt_state = state;
        node.properties.metaprompt_state_json = stateJson;
        updateMini();
        renderAppPreview();
        node.setDirtyCanvas(true, true);
    }
    const syncWidgetsDebounced = debounce(syncWidgets, 300);

    // ───────────────── APP shell ─────────────────
    function openApp() {
        if (appDom) {
            appDom.backdrop.style.display = "flex";
            appDom.panel.focus();
            renderApp();
            return;
        }

        const backdrop = document.createElement("div");
        backdrop.className = "lsm-app-backdrop";
        backdrop.innerHTML = `
            <div class="lsm-app-panel" tabindex="-1">
                <div class="lsm-app-header">
                    <div class="lsm-app-title">🧠 MetaPrompt <span class="lsm-app-subtitle">Meta prompt builder</span></div>
                    <button class="lsm-app-btn lsm-copy-btn">Copy prompt</button>
                    <button class="lsm-app-btn primary lsm-close-btn">Save & Close</button>
                    <button class="lsm-app-close" title="Close">×</button>
                </div>
                <div class="lsm-app-body">
                    <div class="lsm-app-left">
                        <div class="lsm-section lsm-settings-section"></div>
                        <div class="lsm-section lsm-preview-section"></div>
                    </div>
                    <div class="lsm-app-right">
                        <div class="lsm-toolbar">
                            <div class="lsm-info">Each active block adds one element to the final prompt, in the displayed order.</div>
                            <div class="lsm-toolbar-actions">
                                <button class="lsm-add-text-btn">＋ New Text Block</button>
                                <button class="lsm-add-btn">＋ New List Block</button>
                            </div>
                        </div>
                        <div class="lsm-groups-container"></div>
                    </div>
                </div>
            </div>
        `;
        document.body.appendChild(backdrop);

        appDom = {
            backdrop,
            panel: backdrop.querySelector(".lsm-app-panel"),
            settings: backdrop.querySelector(".lsm-settings-section"),
            preview: backdrop.querySelector(".lsm-preview-section"),
            groupsCont: backdrop.querySelector(".lsm-groups-container"),
            addBtn: backdrop.querySelector(".lsm-add-btn"),
            addTextBtn: backdrop.querySelector(".lsm-add-text-btn"),
            copyBtn: backdrop.querySelector(".lsm-copy-btn"),
            closeBtns: backdrop.querySelectorAll(".lsm-close-btn, .lsm-app-close"),
        };
        stopComfyEvents(appDom.panel);
        appDom.backdrop.addEventListener("mousedown", e => {
            if (e.target === appDom.backdrop) closeApp();
        });
        appDom.panel.addEventListener("keydown", e => {
            if (e.key === "Escape") closeApp();
        });
        appDom.addTextBtn.addEventListener("click", () => {
            groups.push(makeTextBlock({ index: groups.length }));
            renderAppGroups();
            syncWidgets();
        });
        appDom.addBtn.addEventListener("click", () => {
            groups.push(makeGroup({ index: groups.length }));
            renderAppGroups();
            syncWidgets();
        });
        appDom.copyBtn.addEventListener("click", async () => {
            await copyText(computeOutput() === "—" ? "" : computeOutput());
            appDom.copyBtn.textContent = "Copied";
            setTimeout(() => { if (appDom) appDom.copyBtn.textContent = "Copy prompt"; }, 900);
        });
        appDom.closeBtns.forEach(btn => btn.addEventListener("click", closeApp));

        renderApp();
        appDom.panel.focus();
    }
    function closeApp() {
        if (!appDom) return;
        syncWidgets();
        appDom.backdrop.style.display = "none";
    }
    function renderApp() {
        if (!appDom) return;
        renderAppSettings();
        renderAppPreview();
        renderAppGroups();
    }

    // ───────────────── APP settings ─────────────────
    function renderAppSettings() {
        if (!appDom) return;
        appDom.settings.innerHTML = `
            <div class="lsm-section-head lsm-settings-head">
                <span class="lsm-section-tri ${settingsCollapsed ? "" : "open"}">▶</span>
                <span class="lsm-section-title">⚙ Global settings</span>
            </div>
            <div class="lsm-section-body ${settingsCollapsed ? "collapsed" : ""}">
                <div class="lsm-row">
                    <label class="lsm-label">Allowed root:</label>
                    <input class="lsm-input lsm-root-input flex lsm-mono" type="text" value="${escHtml(customRoot)}" placeholder="${escHtml(comfyRoot || "Additional allowed folder...")}" />
                    <button class="lsm-app-btn lsm-root-reset">↺ Default</button>
                </div>
                <div class="lsm-info">SpaghUI is always allowed. This field adds a second allowed root. Portable tokens: <code>{COMFY}</code> and <code>{CUSTOM}</code>.</div>
                <div class="lsm-row">
                    <button class="lsm-lock-toggle ${navLockEnabled ? "enabled" : ""}" title="Enable/disable navigation lock">${navLockEnabled ? "🔒" : "🔓"}</button>
                    <label class="lsm-label">Navigation lock:</label>
                    <input class="lsm-input lsm-lock-input flex lsm-mono ${navLockEnabled ? "enabled" : (navLock ? "has-value" : "")}" type="text" value="${escHtml(navLock)}" placeholder="ex: {COMFY}/custom_nodes/…/lists" />
                    <button class="lsm-app-btn lsm-lock-clear">✕</button>
                </div>
            </div>
        `;
        const head = appDom.settings.querySelector(".lsm-settings-head");
        const rootInput = appDom.settings.querySelector(".lsm-root-input");
        const rootReset = appDom.settings.querySelector(".lsm-root-reset");
        const lockToggle = appDom.settings.querySelector(".lsm-lock-toggle");
        const lockInput = appDom.settings.querySelector(".lsm-lock-input");
        const lockClear = appDom.settings.querySelector(".lsm-lock-clear");

        head.addEventListener("click", () => {
            settingsCollapsed = !settingsCollapsed;
            renderAppSettings();
            syncWidgets();
        });
        rootInput.addEventListener("input", () => {
            customRoot = rootInput.value.trim();
            rootInput.classList.toggle("invalid", customRoot !== "" && !customRoot.match(/^[a-zA-Z:\\\/~]/));
            syncWidgetsDebounced();
        });
        rootReset.addEventListener("click", () => {
            customRoot = "";
            renderAppSettings();
            syncWidgets();
        });
        lockToggle.addEventListener("click", () => {
            if (!navLock) return;
            navLockEnabled = !navLockEnabled;
            renderAppSettings();
            syncWidgets();
        });
        lockInput.addEventListener("input", () => {
            navLock = lockInput.value.trim();
            if (!navLock) navLockEnabled = false;
            syncWidgetsDebounced();
        });
        lockClear.addEventListener("click", () => {
            navLock = "";
            navLockEnabled = false;
            renderAppSettings();
            syncWidgets();
        });
    }

    // ───────────────── APP preview ─────────────────
    function renderAppPreview() {
        if (!appDom) return;
        const currentOutput = computeOutput();
        const existing = appDom.preview.querySelector(".lsm-app-preview");
        const active = document.activeElement === existing;
        if (existing && active) return;

        appDom.preview.innerHTML = `
            <div class="lsm-section-head lsm-preview-head">
                <span class="lsm-section-tri ${previewCollapsed ? "" : "open"}">▶</span>
                <span class="lsm-section-title">Final prompt</span>
            </div>
            <div class="lsm-section-body ${previewCollapsed ? "collapsed" : ""}">
                <textarea class="lsm-textarea lsm-app-preview ${previewOverride !== "" ? "overridden" : ""}" rows="7" spellcheck="false">${escHtml(currentOutput)}</textarea>
                <div class="lsm-row lsm-preview-actions">
                    <button class="lsm-app-btn lsm-preview-reset ${previewOverride !== "" ? "visible" : ""}">↺ Auto</button>
                </div>
            </div>
        `;
        const head = appDom.preview.querySelector(".lsm-preview-head");
        const textarea = appDom.preview.querySelector(".lsm-app-preview");
        const resetBtn = appDom.preview.querySelector(".lsm-preview-reset");
        head.addEventListener("click", () => {
            previewCollapsed = !previewCollapsed;
            renderAppPreview();
            syncWidgets();
        });
        textarea.addEventListener("input", () => {
            previewOverride = textarea.value;
            textarea.classList.add("overridden");
            resetBtn.classList.add("visible");
            syncWidgetsDebounced();
        });
        resetBtn.addEventListener("click", () => {
            previewOverride = "";
            syncWidgets();
            renderAppPreview();
        });
    }

    // ───────────────── Path lock helpers ─────────────────
    function resolvePathTokens(path) {
        return String(path ?? "")
            .replace(/\{COMFY\}/g, comfyRoot)
            .replace(/\{CUSTOM\}/g, customRoot);
    }
    function isLockedOut(dirPath) {
        if (!navLockEnabled || !navLock) return false;
        const lock = normalizePathForCompare(resolvePathTokens(navLock));
        const norm = normalizePathForCompare(resolvePathTokens(dirPath));
        if (!lock || !norm) return false;
        return !(norm === lock || norm.startsWith(lock + "/"));
    }
    function lockStartDir() {
        if (!navLockEnabled || !navLock) return null;
        return resolvePathTokens(navLock) || null;
    }

    // ───────────────── APP groups ─────────────────
    function renderAppGroups() {
        if (!appDom) return;
        appDom.groupsCont.innerHTML = "";
        groups.forEach((g, i) => appDom.groupsCont.appendChild(buildGroupCard(g, i)));
        updateMini();
        renderAppPreview();
    }


    function attachDragHandlers(card, handle, idx) {
        handle.addEventListener("dragstart", e => {
            dragSrcIdx = idx;
            card.classList.add("lsm-dragging");
            e.dataTransfer.effectAllowed = "move";
            e.stopPropagation();
        });
        handle.addEventListener("dragend", () => {
            card.classList.remove("lsm-dragging");
            appDom?.groupsCont?.querySelectorAll(".lsm-group").forEach(c => c.classList.remove("lsm-drag-over"));
        });
        card.addEventListener("dragover", e => {
            e.preventDefault(); e.stopPropagation();
            e.dataTransfer.dropEffect = "move";
            appDom?.groupsCont?.querySelectorAll(".lsm-group").forEach(c => c.classList.remove("lsm-drag-over"));
            card.classList.add("lsm-drag-over");
        });
        card.addEventListener("dragleave", () => card.classList.remove("lsm-drag-over"));
        card.addEventListener("drop", e => {
            e.preventDefault(); e.stopPropagation();
            card.classList.remove("lsm-drag-over");
            if (dragSrcIdx === null || dragSrcIdx === idx) return;
            const moved = groups.splice(dragSrcIdx, 1)[0];
            groups.splice(idx, 0, moved);
            dragSrcIdx = null;
            renderAppGroups();
            syncWidgets();
        });
    }


    function buildTextBlockCard(g, idx) {
        const card = document.createElement("div");
        card.className = "lsm-group" + (g.enabled ? "" : " lsm-disabled");
        card.innerHTML = `
            <div class="lsm-group-header">
                <span class="lsm-drag-handle" draggable="true">⠿</span>
                <button class="lsm-toggle ${g.enabled ? "on" : ""}" title="Enable/Disable"></button>
                <input class="lsm-label-input" type="text" value="${escHtml(g.label)}" placeholder="Text Block" />
                <button class="lsm-collapse-btn ${g.collapsed ? "" : "open"}" title="Collapse/Expand">▸</button>
                <button class="lsm-remove-btn" title="Remove">✕</button>
            </div>
            <div class="lsm-group-body text-block ${g.collapsed ? "collapsed" : ""}">
                <div class="lsm-group-col">
                    <div class="lsm-row">
                        <label class="lsm-label">Manual prompt:</label>
                    </div>
                    <textarea class="lsm-textarea lsm-text-block-text flex" spellcheck="false" placeholder="Write a manual prompt fragment here…">${escHtml(g.text ?? "")}</textarea>
                    <div class="lsm-row">
                        <label class="lsm-label">Separator after this block:</label>
                        <textarea class="lsm-textarea lsm-sep-input flex" rows="1" spellcheck="false" placeholder="ex: ,   \n   — ">${escHtml(g.separator ?? ", ")}</textarea>
                    </div>
                    <div class="lsm-info">This block is concatenated with lists and other text blocks. It can be reordered with the ⠿ handle.</div>
                </div>
            </div>
        `;

        const body = card.querySelector(".lsm-group-body");
        const handle = card.querySelector(".lsm-drag-handle");
        const toggleBtn = card.querySelector(".lsm-toggle");
        const labelInput = card.querySelector(".lsm-label-input");
        const collapseBtn = card.querySelector(".lsm-collapse-btn");
        const removeBtn = card.querySelector(".lsm-remove-btn");
        const textInput = card.querySelector(".lsm-text-block-text");
        const sepInput = card.querySelector(".lsm-sep-input");
        stopComfyEvents(card);

        collapseBtn.addEventListener("click", () => {
            g.collapsed = !g.collapsed;
            body.classList.toggle("collapsed", g.collapsed);
            collapseBtn.classList.toggle("open", !g.collapsed);
            syncWidgets();
        });
        toggleBtn.addEventListener("click", () => {
            g.enabled = !g.enabled;
            toggleBtn.classList.toggle("on", g.enabled);
            card.classList.toggle("lsm-disabled", !g.enabled);
            syncWidgets();
        });
        labelInput.addEventListener("input", () => { g.label = labelInput.value; syncWidgetsDebounced(); });
        textInput.addEventListener("input", () => { g.text = textInput.value; syncWidgetsDebounced(); });
        sepInput.addEventListener("input", () => { g.separator = sepInput.value; syncWidgetsDebounced(); });
        removeBtn.addEventListener("click", () => {
            if (groups.length <= 1) return;
            groups.splice(groups.indexOf(g), 1);
            renderAppGroups();
            syncWidgets();
        });

        attachDragHandlers(card, handle, idx);
        return card;
    }

    function buildGroupCard(g, idx) {
        if (g.kind === "text") return buildTextBlockCard(g, idx);
        const card = document.createElement("div");
        card.className = "lsm-group" + (g.enabled ? "" : " lsm-disabled");
        card.innerHTML = `
            <div class="lsm-group-header">
                <span class="lsm-drag-handle" draggable="true">⠿</span>
                <button class="lsm-toggle ${g.enabled ? "on" : ""}" title="Enable/Disable"></button>
                <input class="lsm-label-input" type="text" value="${escHtml(g.label)}" placeholder="Name" />
                <button class="lsm-collapse-btn ${g.collapsed ? "" : "open"}" title="Collapse/Expand">▸</button>
                <button class="lsm-remove-btn" title="Remove">✕</button>
            </div>
            <div class="lsm-group-body ${g.collapsed ? "collapsed" : ""}">
                <div class="lsm-group-col">
                    <div class="lsm-path-row">
                        <input class="lsm-input lsm-path-input lsm-mono" type="text" value="${escHtml(g.dir_path)}" placeholder="Folder..." />
                        <button class="lsm-path-btn lsm-btn-up" title="Up">↑</button>
                        <button class="lsm-path-btn lsm-btn-browse" title="Browse">📁</button>
                        <button class="lsm-path-btn lsm-btn-go" title="Go">→</button>
                    </div>
                    <div class="lsm-file-display" title="${escHtml(g.file_path || "")}">${g.file_path ? "📄 " + escHtml(g.file_path.split(/[\\/]/).pop()) : ""}</div>
                    <div class="lsm-tree"></div>
                    <div class="lsm-seed-row">
                        <label class="lsm-label">Seed :</label>
                        <select class="lsm-select lsm-seed-mode">
                            <option value="select" ${g.seed_mode === "select" ? "selected" : ""}>Manual</option>
                            <option value="randomize" ${g.seed_mode === "randomize" ? "selected" : ""}>Randomize</option>
                            <option value="increment" ${g.seed_mode === "increment" ? "selected" : ""}>Increment</option>
                            <option value="decrement" ${g.seed_mode === "decrement" ? "selected" : ""}>Decrement</option>
                        </select>
                        <input class="lsm-input lsm-seed-val" type="number" min="0" max="${MAX_SEED}" value="${normalizeSeed(g.seed)}" />
                        <button class="lsm-app-btn lsm-dice" title="New seed">🎲</button>
                    </div>
                    <div class="lsm-row">
                        <label class="lsm-label">Separator:</label>
                        <textarea class="lsm-textarea lsm-sep-input flex" rows="1" spellcheck="false" placeholder="ex: ,   \\n   — ">${escHtml(g.separator ?? ", ")}</textarea>
                    </div>
                </div>
                <div class="lsm-group-col">
                    <div class="lsm-lines" tabindex="0"></div>
                </div>
            </div>
        `;

        const header = card.querySelector(".lsm-group-header");
        const body = card.querySelector(".lsm-group-body");
        const handle = card.querySelector(".lsm-drag-handle");
        const toggleBtn = card.querySelector(".lsm-toggle");
        const labelInput = card.querySelector(".lsm-label-input");
        const collapseBtn = card.querySelector(".lsm-collapse-btn");
        const removeBtn = card.querySelector(".lsm-remove-btn");
        const pathInput = card.querySelector(".lsm-path-input");
        const btnUp = card.querySelector(".lsm-btn-up");
        const btnBrowse = card.querySelector(".lsm-btn-browse");
        const btnGo = card.querySelector(".lsm-btn-go");
        const fileDisplay = card.querySelector(".lsm-file-display");
        const tree = card.querySelector(".lsm-tree");
        const seedMode = card.querySelector(".lsm-seed-mode");
        const seedVal = card.querySelector(".lsm-seed-val");
        const diceBtn = card.querySelector(".lsm-dice");
        const sepInput = card.querySelector(".lsm-sep-input");
        const linesDiv = card.querySelector(".lsm-lines");

        stopComfyEvents(card);

        // ── Render lines
        function renderLines(focusAfter = false) {
            linesDiv.innerHTML = "";
            const resolvedIdx = resolveGroupIndex(g);
            if (!g.lines?.length) {
                linesDiv.innerHTML = `<div class="lsm-empty">Select a .txt or .csv file</div>`;
                return;
            }
            g.lines.forEach((line, li) => {
                const item = document.createElement("div");
                item.className = "lsm-line-item" + (li === resolvedIdx ? " selected" : "");
                item.tabIndex = 0;
                item.dataset.idx = String(li);

                const num = document.createElement("span");
                num.className = "lsm-line-idx";
                num.textContent = String(li + 1);
                item.appendChild(num);

                if (g._editing && li === g.selected_index) {
                    const inp = document.createElement("input");
                    inp.className = "lsm-line-edit";
                    inp.type = "text";
                    inp.value = g.edited_line || line;
                    inp.addEventListener("input", () => { g.edited_line = inp.value; syncWidgetsDebounced(); });
                    inp.addEventListener("keydown", e => {
                        if (e.key === "Escape") { g._editing = false; renderLines(true); }
                        if (e.key === "Enter") { g._editing = false; renderLines(true); syncWidgets(); }
                        e.stopPropagation();
                    });
                    item.appendChild(inp);
                    setTimeout(() => { inp.focus(); inp.select(); }, 0);
                } else {
                    const txt = document.createElement("span");
                    txt.className = "lsm-line-text";
                    txt.textContent = line;
                    item.appendChild(txt);
                }

                item.addEventListener("click", () => {
                    if (li !== g.selected_index || g.seed_mode !== "select") {
                        g.seed_mode = "select";
                        seedMode.value = "select";
                    }
                    g.selected_index = li;
                    g.edited_line = "";
                    g._editing = false;
                    g.cached_line = resolveGroupLine(g);
                    renderLines(true);
                    syncWidgets();
                });
                item.addEventListener("dblclick", e => {
                    e.stopPropagation();
                    g.seed_mode = "select";
                    seedMode.value = "select";
                    g.selected_index = li;
                    if (!g.edited_line) g.edited_line = line;
                    g._editing = true;
                    renderLines();
                    syncWidgets();
                });
                linesDiv.appendChild(item);
            });
            if (focusAfter) {
                const sel = linesDiv.querySelector(".lsm-line-item.selected");
                if (sel) { sel.focus(); sel.scrollIntoView({ block: "nearest" }); }
            }
        }
        let alphaTimer = null;
        let alphaBuffer = "";
        linesDiv.addEventListener("keydown", e => {
            if (!g.lines?.length) return;
            if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                e.preventDefault();
                g.seed_mode = "select";
                seedMode.value = "select";
                const delta = e.key === "ArrowDown" ? 1 : -1;
                const next = Math.max(0, Math.min((g.selected_index ?? 0) + delta, g.lines.length - 1));
                if (next !== g.selected_index) {
                    g.selected_index = next;
                    g.edited_line = "";
                    g._editing = false;
                    g.cached_line = resolveGroupLine(g);
                    renderLines(true);
                    syncWidgets();
                }
                return;
            }
            if (e.key === "Enter") {
                e.preventDefault();
                g.seed_mode = "select";
                seedMode.value = "select";
                g._editing = true;
                if (!g.edited_line) g.edited_line = g.lines[g.selected_index] ?? "";
                renderLines();
                syncWidgets();
                return;
            }
            if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
                e.preventDefault();
                alphaBuffer += e.key.toLowerCase();
                clearTimeout(alphaTimer);
                alphaTimer = setTimeout(() => { alphaBuffer = ""; }, 600);
                const n = g.lines.length;
                const findFrom = (needle) => {
                    for (let k = 1; k <= n; k++) {
                        const candidate = ((g.selected_index ?? 0) + k) % n;
                        if (String(g.lines[candidate]).toLowerCase().startsWith(needle)) return candidate;
                    }
                    return -1;
                };
                let found = findFrom(alphaBuffer);
                if (found < 0 && alphaBuffer.length > 1) {
                    alphaBuffer = e.key.toLowerCase();
                    found = findFrom(alphaBuffer);
                }
                if (found >= 0) {
                    g.seed_mode = "select";
                    seedMode.value = "select";
                    g.selected_index = found;
                    g.edited_line = "";
                    g._editing = false;
                    g.cached_line = resolveGroupLine(g);
                    renderLines(true);
                    syncWidgets();
                }
            }
        });

        // ── API file loading
        async function loadFile(filePath, { resetSelection = true, silent = false } = {}) {
            if (!filePath || g._loading_file) return;
            try {
                g._loading_file = true;
                if (!silent) linesDiv.innerHTML = `<div class="lsm-empty">Loading…</div>`;
                const previousIndex = parseInt(g.selected_index, 10) || 0;
                const previousEdited = g.edited_line || "";
                const data = await apiReadFile(filePath, customRoot);
                g.file_path = data.path_token ?? filePath;
                g.lines = data.lines ?? [];
                g.line_count = data.count ?? g.lines.length;
                g._loaded_file_path = g.file_path;
                if (resetSelection) {
                    g.selected_index = 0;
                    g.edited_line = "";
                    g._editing = false;
                } else {
                    g.selected_index = Math.max(0, Math.min(previousIndex, Math.max(0, g.lines.length - 1)));
                    g.edited_line = previousEdited;
                }
                g.cached_line = resolveGroupLine(g);
                fileDisplay.textContent = g.file_path ? "📄 " + g.file_path.split(/[\\/]/).pop() : "";
                fileDisplay.title = g.file_path || "";
                tree.querySelectorAll(".lsm-tree-file").forEach(el => {
                    el.classList.toggle("selected", el.dataset.path === filePath || el.dataset.token === g.file_path);
                });
                renderLines();
                syncWidgets();
            } catch (e) {
                linesDiv.innerHTML = `<div class="lsm-empty" style="color:#fca5a5">Error: ${escHtml(e.message)}</div>`;
            } finally {
                g._loading_file = false;
            }
        }
        async function openTree(dirPath) {
            tree.innerHTML = `<div class="lsm-empty">Loading…</div>`;
            tree.classList.add("open");
            try {
                const data = await apiListDir(dirPath || "", customRoot);
                tree.innerHTML = "";
                g.dir_path = data.current_token ?? data.current ?? dirPath;
                pathInput.value = g.dir_path;

                if (data.parent) {
                    const up = document.createElement("div");
                    const blocked = isLockedOut(data.parent);
                    up.className = "lsm-tree-item lsm-tree-up";
                    up.textContent = blocked ? "🔒 .." : "↑ ..";
                    if (blocked) {
                        up.style.cssText = "opacity:.35; cursor:not-allowed";
                        up.title = `Navigation locked to: ${navLock}`;
                    } else {
                        up.addEventListener("click", () => openTree(data.parent));
                    }
                    tree.appendChild(up);
                }
                (data.dirs ?? []).forEach(d => {
                    const item = document.createElement("div");
                    item.className = "lsm-tree-item lsm-tree-dir";
                    item.textContent = "📁 " + d.name;
                    item.title = d.path_token ?? d.path;
                    item.addEventListener("click", () => openTree(d.path));
                    tree.appendChild(item);
                });
                (data.files ?? []).forEach(f => {
                    const item = document.createElement("div");
                    item.className = "lsm-tree-item lsm-tree-file";
                    item.dataset.path = f.path;
                    item.dataset.token = f.path_token ?? f.path;
                    if ((f.path_token ?? f.path) === g.file_path) item.classList.add("selected");
                    item.textContent = (f.ext === ".csv" ? "📊 " : "📄 ") + f.name;
                    item.title = f.path_token ?? f.path;
                    item.addEventListener("click", () => loadFile(f.path));
                    tree.appendChild(item);
                });
                if (!(data.dirs ?? []).length && !(data.files ?? []).length) {
                    tree.innerHTML = `<div class="lsm-empty">Empty folder (no .txt/.csv files)</div>`;
                }
                syncWidgets();
            } catch (e) {
                tree.innerHTML = `<div class="lsm-empty" style="color:#fca5a5">Error: ${escHtml(e.message)}</div>`;
            }
        }

        // ── Interactions group
        btnBrowse.addEventListener("click", () => {
            if (tree.classList.contains("open")) { tree.classList.remove("open"); return; }
            let start;
            if (g.file_path) {
                const parts = g.file_path.split(/[\\/]/);
                parts.pop();
                start = parts.join("/") || lockStartDir() || comfyRoot || "";
            } else {
                start = lockStartDir() || pathInput.value.trim() || comfyRoot || "";
            }
            openTree(start);
        });
        btnGo.addEventListener("click", () => {
            const p = pathInput.value.trim();
            if (!p) return;
            if (/\.(txt|csv)$/i.test(p)) loadFile(p);
            else openTree(p);
        });
        btnUp.addEventListener("click", async () => {
            const p = pathInput.value.trim() || g.dir_path || comfyRoot || "";
            try {
                const data = await apiListDir(p, customRoot);
                if (data.parent && !isLockedOut(data.parent)) openTree(data.parent);
            } catch (_) { /* ignore */ }
        });
        pathInput.addEventListener("change", () => { g.dir_path = pathInput.value; syncWidgets(); });
        pathInput.addEventListener("keydown", e => {
            if (e.key !== "Enter") return;
            const p = pathInput.value.trim();
            if (/\.(txt|csv)$/i.test(p)) loadFile(p);
            else openTree(p);
        });
        collapseBtn.addEventListener("click", () => {
            g.collapsed = !g.collapsed;
            body.classList.toggle("collapsed", g.collapsed);
            collapseBtn.classList.toggle("open", !g.collapsed);
            syncWidgets();
        });
        toggleBtn.addEventListener("click", () => {
            g.enabled = !g.enabled;
            toggleBtn.classList.toggle("on", g.enabled);
            card.classList.toggle("lsm-disabled", !g.enabled);
            syncWidgets();
        });
        labelInput.addEventListener("input", () => { g.label = labelInput.value; syncWidgetsDebounced(); });
        removeBtn.addEventListener("click", () => {
            if (groups.length <= 1) return;
            groups.splice(groups.indexOf(g), 1);
            renderAppGroups();
            syncWidgets();
        });
        seedMode.addEventListener("change", () => {
            g.seed_mode = seedMode.value;
            if (g.seed_mode !== "select" && g.lines?.length) g.selected_index = resolveGroupIndex(g);
            g.cached_line = resolveGroupLine(g);
            renderLines(true);
            syncWidgets();
        });
        seedVal.addEventListener("input", () => {
            g.seed = normalizeSeed(seedVal.value);
            if (g.seed_mode !== "select" && g.lines?.length) {
                g.selected_index = resolveGroupIndex(g);
                g.cached_line = resolveGroupLine(g);
                renderLines(true);
            }
            syncWidgetsDebounced();
        });
        diceBtn.addEventListener("click", () => {
            g.seed = randSeed();
            seedVal.value = g.seed;
            if (g.seed_mode !== "select" && g.lines?.length) g.selected_index = resolveGroupIndex(g);
            g.cached_line = resolveGroupLine(g);
            renderLines(true);
            syncWidgets();
        });
        sepInput.addEventListener("input", () => { g.separator = sepInput.value; syncWidgetsDebounced(); });

        attachDragHandlers(card, handle, idx);

        renderLines();
        if (g.file_path && !g.lines?.length && !g._loading_file) {
            loadFile(g.file_path, { resetSelection: false, silent: true });
        }
        return card;
    }

    // ───────────────── Generation seed tick ─────────────────
    node._metapromptTickSeeds = () => {
        let changed = false;
        for (const g of groups) {
            if (g.seed_mode === "increment") {
                g.seed = (normalizeSeed(g.seed) + 1) % MAX_SEED;
                changed = true;
            } else if (g.seed_mode === "decrement") {
                g.seed = Math.max(0, normalizeSeed(g.seed) - 1);
                changed = true;
            } else if (g.seed_mode === "randomize") {
                g.seed = randSeed();
                changed = true;
            }
            if (changed && g.lines?.length && g.seed_mode !== "select") {
                g.selected_index = resolveGroupIndex(g);
                g._editing = false;
                g.cached_line = resolveGroupLine(g);
            }
        }
        if (changed) {
            renderAppGroups();
            syncWidgets();
        }
    };

    // ───────────────── Restore workflow state ─────────────────
    node._metapromptRestore = (state) => {
        if (!state?.groups?.length) return;
        groups = state.groups.map((g, i) => g.kind === "text" ? makeTextBlock({ index: i, ...g }) : makeGroup({ index: i, ...g }));
        customRoot = state.customRoot ?? "";
        navLock = state.navLock ?? DEFAULT_NAV_LOCK;
        navLockEnabled = state.navLockEnabled ?? true;
        settingsCollapsed = state.settingsCollapsed ?? true;
        previewOverride = state.previewOverride ?? "";
        previewCollapsed = state.previewCollapsed ?? false;
        renderApp();
        syncWidgets();
    };

    updateMini();
    syncWidgets();
}

// --- END OF FILE metaprompt.js ---

export const replaceFields = true;
export function render(panel, context) {
  ensureCSS();
  const node = makeProxy(panel, context);
  initNode.call(node);

  const saved = (() => { try { return JSON.parse(context.params.metaprompt_state_json || "{}"); } catch { return {}; } })();
  if (saved.groups?.length) node._metapromptRestore(saved);

  node.activate();
}
