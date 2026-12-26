// --- START OF FILE metaprompt_ollama.js ---
// MetaPrompt Ollama - Orion4D_MetaPrompt v10
// APP version:
//  - Very compact SpaghUI node: prompt preview + Open APP button
//  - Blocks/lists in the APP
//  - Optional Ollama prompt enrichment runs during SpaghUI queue/run
//  - Ollama settings are persisted separately from the input prompt
"use strict";

import { app, api, makeProxy } from "./bridge.js";


const NODE_TYPE = "PyCodeMax_MetaPromptOllama";
const MAX_SEED = 2147483647;
const DEFAULT_NAV_LOCK = "{PACKAGE}/lists";

// ─────────────────────────────────────────────
// CSS global
// ─────────────────────────────────────────────
function ensureCSS() {
    if (document.getElementById("metaprompt-ollama-style-app")) return;
    const s = document.createElement("style");
    s.id = "metaprompt-ollama-style-app";
    s.textContent = `
/* ───────────────── Node compact ───────────────── */
.lsm-node-root {
    width:100%; box-sizing:border-box;
    display:flex; flex-direction:column; gap:7px;
    padding:7px; font-family:Arial,Helvetica,sans-serif;
    color:#d7dee8; font-size:12px; user-select:none;
}
.lsm-node-top { display:flex; align-items:center; gap:7px; }
.lsm-node-title { flex:1; font-size:11px; opacity:.65; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.lsm-node-open {
    background:#1e3a8a; border:1px solid #3b82f6; border-radius:8px;
    color:#dbeafe; padding:5px 10px; cursor:pointer; font-size:12px;
    white-space:nowrap; transition:background .15s, border-color .15s;
}
.lsm-node-open:hover { background:#2451b5; border-color:#60a5fa; }
.lsm-node-preview {
    background:#0b1020; border:1px solid #243044; border-radius:9px;
    color:#8fd3ff; padding:7px 9px; min-height:42px; max-height:96px;
    overflow:auto; white-space:pre-wrap; word-break:break-word; line-height:1.35;
    font-size:11px; user-select:text;
}
.lsm-node-preview.overridden { border-color:#436b32; color:#bef5cb; }
.lsm-node-footer { display:flex; align-items:center; justify-content:space-between; gap:8px; font-size:10px; opacity:.55; }
.lsm-node-auto {
    background:transparent; border:1px solid #3a4a2a; border-radius:6px;
    color:#77c28d; padding:2px 7px; cursor:pointer; font-size:10px; display:none;
}
.lsm-node-auto.visible { display:inline-block; }
.lsm-node-auto:hover { background:#13271a; }

/* ───────────────── APP shell ───────────────── */
.lsm-app-backdrop {
    position:fixed; inset:0; z-index:9999;
    background:rgba(2,6,23,.68); backdrop-filter:blur(2px);
    display:flex; align-items:center; justify-content:center;
}
.lsm-app-panel {
    width:min(1220px,96vw); height:min(900px,92vh);
    min-width:min(720px,96vw); min-height:min(520px,92vh);
    max-width:calc(100vw - 24px); max-height:calc(100vh - 24px);
    resize:both;
    background:#0f172a; color:#f8fafc;
    border:1px solid #334155; border-radius:18px;
    box-shadow:0 28px 90px rgba(0,0,0,.55);
    display:flex; flex-direction:column; overflow:hidden;
    font-family:Arial,Helvetica,sans-serif; font-size:13px;
    position:relative;
}
.lsm-app-panel::after {
    content:""; position:absolute; right:7px; bottom:7px;
    width:16px; height:16px; pointer-events:none; opacity:.55;
    background:linear-gradient(135deg, transparent 0 45%, #64748b 46% 54%, transparent 55% 100%),
               linear-gradient(135deg, transparent 0 65%, #64748b 66% 74%, transparent 75% 100%);
}
.lsm-app-header {
    height:56px; display:flex; align-items:center; gap:12px;
    padding:0 16px; background:#111827; border-bottom:1px solid #273449;
}
.lsm-app-title { font-size:15px; font-weight:700; flex:1; letter-spacing:.2px; }
.lsm-app-subtitle { font-size:11px; opacity:.55; font-weight:400; margin-left:8px; }
.lsm-app-btn {
    background:#1e293b; border:1px solid #475569; color:#e2e8f0;
    border-radius:9px; padding:7px 11px; cursor:pointer; font-size:12px;
    white-space:nowrap;
}
.lsm-app-btn:hover { background:#334155; border-color:#64748b; }
.lsm-app-btn.primary { background:#1d4ed8; border-color:#3b82f6; color:white; }
.lsm-app-btn.primary:hover { background:#2563eb; }
.lsm-app-btn.danger { border-color:#7f1d1d; color:#fecaca; }
.lsm-app-btn.danger:hover { background:#3f1010; }
.lsm-app-close {
    width:34px; height:34px; border-radius:9px; border:1px solid #475569;
    background:#1e293b; color:#e2e8f0; cursor:pointer; font-size:18px; line-height:1;
}
.lsm-app-close:hover { background:#334155; }
.lsm-app-body {
    flex:1; min-height:0; display:grid; grid-template-columns:360px 1fr;
    gap:0; overflow:hidden;
}
.lsm-app-left {
    border-right:1px solid #273449; background:#0b1222;
    padding:14px; display:flex; flex-direction:column; gap:12px; min-width:0; overflow:auto;
}
.lsm-app-right {
    padding:14px; overflow:auto; display:flex; flex-direction:column; gap:12px; min-width:0;
}
@media (max-width: 900px) {
    .lsm-app-body { grid-template-columns:1fr; }
    .lsm-app-left { border-right:none; border-bottom:1px solid #273449; max-height:44vh; }
}

/* ───────────────── Common controls ───────────────── */
.lsm-section {
    background:#111827; border:1px solid #273449; border-radius:14px;
    overflow:hidden;
}
.lsm-section-head {
    display:flex; align-items:center; gap:8px; padding:10px 12px;
    background:#162033; cursor:pointer; user-select:none;
}
.lsm-section-head:hover { background:#1c2940; }
.lsm-section-tri { display:inline-block; transition:transform .2s; font-size:10px; opacity:.65; }
.lsm-section-tri.open { transform:rotate(90deg); }
.lsm-section-title { flex:1; font-size:12px; font-weight:700; opacity:.85; }
.lsm-section-body { padding:12px; display:flex; flex-direction:column; gap:10px; }
.lsm-section-body.collapsed { display:none; }
.lsm-row { display:flex; align-items:center; gap:8px; min-width:0; }
.lsm-row.wrap { flex-wrap:wrap; }
.lsm-label { font-size:11px; opacity:.62; white-space:nowrap; }
.lsm-input, .lsm-textarea, .lsm-select {
    background:#0b1020; border:1px solid #334155; color:#e2e8f0;
    border-radius:9px; padding:7px 9px; outline:none; min-width:0;
    font-size:12px; box-sizing:border-box;
}
.lsm-input:focus, .lsm-textarea:focus, .lsm-select:focus { border-color:#60a5fa; }
.lsm-input.invalid { border-color:#7f1d1d; color:#fecaca; }
.lsm-input.flex, .lsm-textarea.flex { flex:1; width:100%; }
.lsm-textarea { resize:vertical; font-family:Arial,Helvetica,sans-serif; line-height:1.4; }
.lsm-mono { font-family:Consolas,Monaco,monospace; }
.lsm-info { font-size:11px; opacity:.55; line-height:1.45; }
.lsm-info code {
    background:#1e293b; border:1px solid #334155; color:#93c5fd;
    border-radius:4px; padding:1px 4px; font-size:10px;
}

/* ───────────────── Preview ───────────────── */
.lsm-app-preview {
    min-height:118px; color:#93c5fd; background:#080d19;
    border-color:#273449; font-size:13px;
}
.lsm-app-preview.overridden { color:#bbf7d0; border-color:#4d7c32; }
.lsm-preview-actions { justify-content:flex-end; }
.lsm-preview-reset { display:none; }
.lsm-preview-reset.visible { display:inline-block; }

/* ───────────────── Settings ───────────────── */
.lsm-lock-toggle {
    width:34px; height:32px; border-radius:9px; border:1px solid #334155;
    background:#0b1020; color:#94a3b8; cursor:pointer; font-size:16px;
}
.lsm-lock-toggle.enabled { border-color:#22c55e; color:#bbf7d0; background:#102217; }
.lsm-lock-input.enabled { border-color:#22c55e; color:#bbf7d0; background:#102217; }
.lsm-lock-input.has-value { border-color:#4d7c32; }

/* ───────────────── Groups ───────────────── */
.lsm-toolbar { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; }
.lsm-toolbar-actions { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.lsm-add-btn, .lsm-add-text-btn {
    background:#11351f; border:1px dashed #22c55e; color:#86efac;
    border-radius:10px; padding:8px 12px; cursor:pointer; font-size:13px;
}
.lsm-add-text-btn { background:#18234a; border-color:#60a5fa; color:#bfdbfe; }
.lsm-add-btn:hover { background:#16462a; }
.lsm-add-text-btn:hover { background:#1e3a8a; }
.lsm-groups-container { display:flex; flex-direction:column; gap:10px; }
.lsm-group {
    background:#111827; border:1px solid #334155; border-radius:14px;
    overflow:hidden; transition:border-color .15s, opacity .15s;
}
.lsm-group.lsm-disabled { opacity:.46; }
.lsm-group.lsm-drag-over { border-color:#38bdf8; }
.lsm-group.lsm-dragging { opacity:.35; }
.lsm-group-header {
    display:flex; align-items:center; gap:8px; padding:9px 10px;
    background:#1a2436; border-bottom:1px solid #273449;
}
.lsm-drag-handle { cursor:grab; color:#94a3b8; padding:0 2px; }
.lsm-drag-handle:active { cursor:grabbing; }
.lsm-toggle {
    width:32px; height:18px; background:#475569; border-radius:999px;
    border:none; cursor:pointer; flex-shrink:0; position:relative;
}
.lsm-toggle::after {
    content:''; position:absolute; top:2px; left:2px;
    width:14px; height:14px; border-radius:50%; background:#cbd5e1;
    transition:transform .2s, background .2s;
}
.lsm-toggle.on { background:#16a34a; }
.lsm-toggle.on::after { transform:translateX(14px); background:white; }
.lsm-label-input {
    flex:1; background:transparent; border:none; border-bottom:1px solid transparent;
    color:#e5e7eb; outline:none; font-size:13px; min-width:0;
}
.lsm-label-input:focus { border-bottom-color:#64748b; }
.lsm-collapse-btn, .lsm-remove-btn {
    background:transparent; border:none; color:#94a3b8; cursor:pointer;
    font-size:15px; padding:2px 5px; flex-shrink:0;
}
.lsm-collapse-btn { transition:transform .2s; }
.lsm-collapse-btn.open { transform:rotate(90deg); }
.lsm-remove-btn:hover { color:#fca5a5; }
.lsm-group-body { padding:11px; display:grid; grid-template-columns: minmax(260px, 360px) 1fr; gap:12px; }
.lsm-group-body.text-block { grid-template-columns:1fr; }
.lsm-group-body.collapsed { display:none; }
.lsm-text-block-text { min-height:150px; font-size:13px; line-height:1.45; }
@media (max-width: 1050px) { .lsm-group-body { grid-template-columns:1fr; } }
.lsm-group-col { display:flex; flex-direction:column; gap:8px; min-width:0; }
.lsm-path-row { display:flex; align-items:center; gap:6px; min-width:0; }
.lsm-path-input { flex:1; min-width:0; }
.lsm-path-btn {
    background:#1e293b; border:1px solid #475569; color:#cbd5e1;
    border-radius:8px; padding:7px 9px; cursor:pointer; font-size:12px; white-space:nowrap;
}
.lsm-path-btn:hover { background:#334155; }
.lsm-file-display {
    min-height:18px; color:#86efac; font-size:11px; opacity:.82;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis; padding:0 2px;
}
.lsm-file-display:empty { display:none; }
.lsm-tree {
    display:none; flex-direction:column; max-height:230px; overflow:auto;
    background:#080d19; border:1px solid #273449; border-radius:10px;
}
.lsm-tree.open { display:flex; }
.lsm-tree-item {
    display:flex; align-items:center; gap:7px; padding:6px 9px;
    cursor:pointer; font-size:12px; border-bottom:1px solid #111827;
}
.lsm-tree-item:last-child { border-bottom:none; }
.lsm-tree-item:hover { background:#172033; }
.lsm-tree-up { color:#94a3b8; font-style:italic; }
.lsm-tree-dir { color:#93c5fd; }
.lsm-tree-file { color:#e2e8f0; }
.lsm-tree-file.selected { color:#86efac; background:#102217; }
.lsm-seed-row { display:flex; align-items:center; flex-wrap:wrap; gap:7px; }
.lsm-seed-val { width:110px; text-align:right; }
.lsm-dice { padding:6px 10px; }
.lsm-lines {
    background:#080d19; border:1px solid #273449; border-radius:10px;
    overflow:auto; max-height:310px; min-height:170px; display:flex; flex-direction:column;
}
.lsm-lines:focus { outline:none; border-color:#3b82f6; }
.lsm-line-item {
    display:flex; align-items:center; gap:8px; padding:6px 9px;
    cursor:pointer; font-size:12px; border-bottom:1px solid #111827;
}
.lsm-line-item:last-child { border-bottom:none; }
.lsm-line-item:hover, .lsm-line-item:focus { background:#13221a; outline:none; }
.lsm-line-item.selected { background:#102217; border-left:4px solid #22c55e; }
.lsm-line-idx { width:34px; text-align:right; color:#64748b; font-size:10px; flex-shrink:0; }
.lsm-line-text { flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.lsm-line-edit {
    flex:1; background:#102217; border:1px solid #22c55e;
    border-radius:7px; color:#bbf7d0; padding:5px 8px; outline:none; min-width:0;
}
.lsm-empty { color:#64748b; font-size:12px; padding:10px; }
.lsm-sep-input { min-height:38px; font-family:Consolas,Monaco,monospace; }

/* ───────────────── Ollama tab ───────────────── */
.lsm-tabs { display:flex; gap:8px; border-bottom:1px solid #273449; padding-bottom:10px; }
.lsm-tab-btn {
    background:#111827; border:1px solid #334155; color:#cbd5e1;
    border-radius:10px; padding:8px 12px; cursor:pointer; font-size:13px;
}
.lsm-tab-btn.active { background:#1d4ed8; border-color:#60a5fa; color:white; }
.lsm-tab-pane { display:flex; flex-direction:column; gap:12px; min-width:0; }
.lsm-hidden { display:none !important; }
.lsm-ollama-grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
@media (max-width: 1050px) { .lsm-ollama-grid { grid-template-columns:1fr; } }
.lsm-ollama-card { background:#111827; border:1px solid #273449; border-radius:14px; overflow:hidden; }
.lsm-ollama-card-head { padding:10px 12px; background:#162033; font-weight:700; font-size:12px; opacity:.9; }
.lsm-ollama-card-body { padding:12px; display:flex; flex-direction:column; gap:10px; }
.lsm-ollama-result { min-height:160px; color:#bbf7d0; background:#080d19; border-color:#28452f; }
.lsm-ollama-images { max-height:180px; overflow:auto; background:#080d19; border:1px solid #273449; border-radius:10px; }
.lsm-image-item { display:flex; gap:8px; align-items:center; padding:6px 9px; cursor:pointer; border-bottom:1px solid #111827; font-size:12px; }
.lsm-image-item:hover { background:#172033; }
.lsm-image-item.selected { background:#102217; border-left:4px solid #22c55e; color:#86efac; }
.lsm-pill { font-size:10px; border:1px solid #334155; border-radius:999px; padding:2px 7px; color:#94a3b8; }

.lsm-ollama-enable-row {
    align-items:center; gap:12px; padding:12px;
    background:#0b1020; border:1px solid #334155; border-radius:12px;
}
.lsm-ollama-enable-check {
    width:22px; height:22px; accent-color:#22c55e; cursor:pointer;
}
.lsm-ollama-enable-label { font-size:15px; font-weight:700; color:#e2e8f0; cursor:pointer; }
.lsm-ollama-enable-help { font-size:11px; opacity:.62; line-height:1.45; margin-left:34px; }
.lsm-ollama-disabled-note {
    color:#facc15; background:#1f1a08; border:1px solid #713f12;
    border-radius:10px; padding:9px 10px; font-size:12px; line-height:1.45;
}
.lsm-ollama-final-source {
    min-height:84px; max-height:160px; overflow:auto; user-select:text;
    color:#93c5fd; background:#080d19; border:1px solid #273449;
    border-radius:10px; padding:9px; white-space:pre-wrap; word-break:break-word;
    font-size:12px; line-height:1.4;
}

`;
    document.head.appendChild(s);
}

// ─────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────
function randSeed() { return Math.floor(Math.random() * MAX_SEED); }
function escHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;").replace(/</g, "&lt;")
        .replace(/>/g, "&gt;").replace(/\"/g, "&quot;");
}
function debounce(fn, delay = 300) {
    let timer = null;
    return function (...args) {
        clearTimeout(timer);
        timer = setTimeout(() => fn.apply(this, args), delay);
    };
}
function makeGroup(overrides = {}) {
    const idx = overrides.index ?? 0;
    return {
        id: Date.now() + Math.random(),
        kind: "list",
        label: "List " + (idx + 1),
        enabled: true,
        collapsed: false,
        dir_path: "",
        file_path: "",
        lines: [],
        line_count: 0,
        cached_line: "",
        _loaded_file_path: "",
        _loading_file: false,
        selected_index: 0,
        edited_line: "",
        seed_mode: "select",
        seed: randSeed(),
        separator: ", ",
        ...overrides,
    };
}
function makeTextBlock(overrides = {}) {
    const idx = overrides.index ?? 0;
    return {
        id: Date.now() + Math.random(),
        kind: "text",
        label: "Text Block " + (idx + 1),
        enabled: true,
        collapsed: false,
        text: "",
        separator: ", ",
        ...overrides,
    };
}
function normalizeSeed(seed) {
    const n = parseInt(seed, 10);
    return Number.isFinite(n) ? Math.max(0, Math.min(MAX_SEED, n)) : 0;
}
function randomIndexFromSeed(seed, n) {
    const s = Math.abs(normalizeSeed(seed)) >>> 0;
    return (((s * 1664525 + 1013904223) >>> 0) % n);
}
function resolveGroupIndex(g) {
    const n = g.lines?.length ?? 0;
    if (!n) return -1;
    const seed = normalizeSeed(g.seed);
    if (g.seed_mode === "randomize") return randomIndexFromSeed(seed, n);
    if (g.seed_mode === "increment") return seed % n;
    if (g.seed_mode === "decrement") return n - 1 - (seed % n);
    return Math.max(0, Math.min(parseInt(g.selected_index, 10) || 0, n - 1));
}
function resolveGroupLine(g) {
    const edited = (g.edited_line ?? "").trim();
    if (edited) return edited;
    if (!g.lines?.length) return String(g.cached_line ?? "");
    const idx = resolveGroupIndex(g);
    return g.lines[idx] ?? String(g.cached_line ?? "");
}
function resolveGroupPart(g) {
    if (!g?.enabled) return null;
    if (g.kind === "text") {
        const text = String(g.text ?? "");
        return text.trim() ? text : null;
    }
    const line = resolveGroupLine(g);
    return String(line).trim() ? line : null;
}
function sanitizeGroupForState(g) {
    const base = {
        id: g.id,
        kind: g.kind || "list",
        label: g.label || "",
        enabled: g.enabled !== false,
        collapsed: !!g.collapsed,
        separator: g.separator ?? ", ",
    };
    if (base.kind === "text") {
        base.text = g.text ?? "";
        return base;
    }
    const cachedLine = resolveGroupLine(g);
    return {
        ...base,
        dir_path: g.dir_path || "",
        file_path: g.file_path || "",
        selected_index: parseInt(g.selected_index, 10) || 0,
        edited_line: g.edited_line || "",
        seed_mode: g.seed_mode || "select",
        seed: normalizeSeed(g.seed),
        line_count: g.lines?.length || g.line_count || 0,
        cached_line: cachedLine || "",
    };
}
function sanitizeState(groups, extras = {}) {
    return {
        groups: groups.map(sanitizeGroupForState),
        previewOverride: extras.previewOverride ?? "",
        previewCollapsed: !!extras.previewCollapsed,
        customRoot: extras.customRoot ?? "",
        navLock: extras.navLock ?? "",
        navLockEnabled: !!extras.navLockEnabled,
        settingsCollapsed: extras.settingsCollapsed !== false,
    };
}
function sanitizeOllamaSettingsFromState(state = {}) {
    const s = state || {};
    return {
        enabled: !!s.enabled,
        url: s.url || "http://127.0.0.1:11434",
        model: s.model || "",
        temperature: s.temperature ?? "0.7",
        numPredict: s.numPredict ?? "512",
        keepAlive: s.keepAlive || "5m",
        system: s.system || "",
        instruction: s.instruction || "",
        seedMode: s.seedMode || "off",
        seed: s.seed ?? "0",
        retryIdentical: s.retryIdentical !== false,
        apiMode: s.apiMode || "auto",
        fallbackOnEmpty: s.fallbackOnEmpty !== false,
    };
}
function applyOllamaSettingsToState(target, settings = {}) {
    const s = settings || {};
    target.enabled = !!s.enabled;
    target.url = s.url || target.url || "http://127.0.0.1:11434";
    target.model = s.model || target.model || "";
    target.temperature = s.temperature ?? target.temperature ?? "0.7";
    target.numPredict = s.numPredict ?? target.numPredict ?? "512";
    target.keepAlive = s.keepAlive || target.keepAlive || "5m";
    target.system = s.system ?? target.system ?? "";
    target.instruction = s.instruction ?? target.instruction ?? "";
    target.seedMode = s.seedMode || target.seedMode || "off";
    target.seed = s.seed ?? target.seed ?? "0";
    target.retryIdentical = s.retryIdentical !== false;
    target.apiMode = s.apiMode || target.apiMode || "auto";
    target.fallbackOnEmpty = s.fallbackOnEmpty !== false;
}
function normalizePathForCompare(path) {
    return String(path ?? "")
        .replace(/\\/g, "/")
        .replace(/\/+/g, "/")
        .replace(/\/$/, "")
        .toLowerCase();
}
async function jsonOrError(res) {
    let data = null;
    try { data = await res.json(); } catch (_) { /* ignore */ }
    if (!res.ok) {
        throw new Error(data?.error || ("HTTP " + res.status));
    }
    return data ?? {};
}
async function apiListDir(path, customRoot = "") {
    const params = new URLSearchParams({ path });
    if (customRoot) params.set("root", customRoot);
    const res = await api.fetchApi("/orion4d/metaprompt/list_dir?" + params.toString());
    return jsonOrError(res);
}
async function apiReadFile(path, customRoot = "") {
    const params = new URLSearchParams({ path });
    if (customRoot) params.set("root", customRoot);
    const res = await api.fetchApi("/orion4d/metaprompt/read_file?" + params.toString());
    return jsonOrError(res);
}
async function apiOllamaModels(url) {
    const params = new URLSearchParams({ url });
    const res = await api.fetchApi("/orion4d/metaprompt/ollama_models?" + params.toString());
    return jsonOrError(res);
}
async function apiOllamaPresets() {
    const res = await api.fetchApi("/orion4d/metaprompt/ollama_presets");
    return jsonOrError(res);
}
async function apiLoadOllamaPreset(name) {
    const params = new URLSearchParams({ name });
    const res = await api.fetchApi("/orion4d/metaprompt/ollama_preset?" + params.toString());
    return jsonOrError(res);
}
async function apiSaveOllamaPreset(name, settings) {
    const res = await api.fetchApi("/orion4d/metaprompt/ollama_preset_save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, settings }),
    });
    return jsonOrError(res);
}
async function apiDeleteOllamaPreset(name) {
    const res = await api.fetchApi("/orion4d/metaprompt/ollama_preset_delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
    });
    return jsonOrError(res);
}
function stopComfyEvents(el) {
    const stop = e => e.stopPropagation();
    ["pointerdown", "mousedown", "mouseup", "click", "dblclick", "wheel", "keydown", "keyup", "contextmenu"].forEach(ev => {
        el.addEventListener(ev, stop, { capture:false });
    });
}
function copyText(text) {
    if (navigator.clipboard?.writeText) return navigator.clipboard.writeText(text);
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    return Promise.resolve();
}


function parseSerializedObject(raw) {
    if (raw === null || raw === undefined) return null;
    if (typeof raw === "object" && !Array.isArray(raw)) {
        return Object.keys(raw).length ? raw : null;
    }
    if (typeof raw !== "string") return null;
    const txt = raw.trim();
    if (!txt || txt === "{}") return null;
    try {
        const parsed = JSON.parse(txt);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed) && Object.keys(parsed).length) return parsed;
    } catch (_) { /* ignore invalid workflow metadata */ }
    return null;
}

function readSerializedObject(node, info, propObjectName, propJsonName, widgetName) {
    const widgets = node.widgets || [];
    const idx = widgets.findIndex(w => w.name === widgetName);
    const candidates = [
        info?.properties?.[propObjectName],
        info?.properties?.[propJsonName],
        node.properties?.[propObjectName],
        node.properties?.[propJsonName],
        idx >= 0 ? info?.widgets_values?.[idx] : undefined,
        idx >= 0 ? node.widgets_values?.[idx] : undefined,
        idx >= 0 ? widgets[idx]?.value : undefined,
    ];
    for (const raw of candidates) {
        const parsed = parseSerializedObject(raw);
        if (parsed) return parsed;
    }
    return null;
}

// ─────────────────────────────────────────────
// Extension
// ─────────────────────────────────────────────
function initNode() {
    const node = this;

    let wState = node.widgets?.find(w => w.name === "metaprompt_state_json");
    if (!wState) {
        wState = node.addWidget("text", "metaprompt_state_json", "{}", () => {}, { hidden: true });
    }
    let wOllama = node.widgets?.find(w => w.name === "metaprompt_ollama_settings_json");
    if (!wOllama) {
        wOllama = node.addWidget("text", "metaprompt_ollama_settings_json", "{}", () => {}, { hidden: true });
    }
    function hideWidget(w) {
        if (!w) return;
        w.hidden = true;
        // Do not set w.disabled=true here. Disabled widgets can be skipped by
        // SpaghUI's prompt serialization, which would make Python receive stale JSON.
        w.disabled = false;
        w.type = "hidden";
        w.options = w.options || {};
        w.options.hidden = true;
        w.computeSize = () => [0, -4];
        w.draw = () => {};
    }
    function hideStateWidgets() {
        hideWidget(wState);
        hideWidget(wOllama);
    }
    hideStateWidgets();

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
    let activeTab = "blocks";
    const ollamaState = {
        enabled: false,
        url: "http://127.0.0.1:11434",
        model: "",
        models: [],
        status: "Idle",
        presetName: "",
        presets: [],
        presetsFolder: "",
        system: "You are an expert prompt engineer for generative image models. Return only the enriched prompt, no explanation.",
        instruction: "Enrich this prompt for a high quality image generation model. Keep the subject and intent, add useful visual details, composition, lighting, camera/lens, mood, style and quality tags. Return one clean prompt only.",
        temperature: "0.7",
        numPredict: "512",
        keepAlive: "5m",
        seedMode: "off",
        seed: "0",
        retryIdentical: true,
        apiMode: "auto",
        fallbackOnEmpty: true,
    };
    function sanitizeOllamaSettings() { return sanitizeOllamaSettingsFromState(ollamaState); }
    function applyOllamaSettings(settings = {}) { applyOllamaSettingsToState(ollamaState, settings); }

    // ── Node mini UI ──
    const mini = document.createElement("div");
    mini.className = "lsm-node-root";
    mini.innerHTML = `
        <div class="lsm-node-top">
            <div class="lsm-node-title">🧠 MetaPrompt Ollama</div>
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
        miniStatus.textContent = `${active} active block${active > 1 ? "s" : ""} · ${groups.length} total · Ollama ${ollamaState.enabled ? "ON" : "OFF"}`;
    }
    function syncWidgets() {
        const state = sanitizeState(groups, { previewOverride, previewCollapsed, customRoot, navLock, navLockEnabled, settingsCollapsed });
        const stateJson = JSON.stringify(state);
        const ollamaSettings = sanitizeOllamaSettings();
        const ollamaJson = JSON.stringify(ollamaSettings);
        if (wState) {
            hideStateWidgets();
            wState.value = stateJson;
            const wi = node.widgets?.indexOf(wState) ?? -1;
            if (wi >= 0) {
                node.widgets_values = node.widgets_values || [];
                node.widgets_values[wi] = stateJson;
            }
        }
        if (wOllama) {
            hideStateWidgets();
            wOllama.value = ollamaJson;
            const oi = node.widgets?.indexOf(wOllama) ?? -1;
            if (oi >= 0) {
                node.widgets_values = node.widgets_values || [];
                node.widgets_values[oi] = ollamaJson;
            }
        }
        node.properties = node.properties || {};
        node.properties.metaprompt_state = state;
        node.properties.metaprompt_state_json = stateJson;
        node.properties.metaprompt_ollama_settings = ollamaSettings;
        node.properties.metaprompt_ollama_settings_json = ollamaJson;
        updateMini();
        renderAppPreview();
        node.setDirtyCanvas(true, true);
    }
    const syncWidgetsDebounced = debounce(syncWidgets, 300);
    node._metapromptForceSync = syncWidgets;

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
                    <div class="lsm-app-title">🧠 MetaPrompt Ollama <span class="lsm-app-subtitle">Meta prompt builder + Ollama tools</span></div>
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
                        <div class="lsm-tabs">
                            <button class="lsm-tab-btn active" data-tab="blocks">Blocks</button>
                            <button class="lsm-tab-btn" data-tab="ollama">Ollama</button>
                        </div>
                        <div class="lsm-tab-pane lsm-blocks-pane">
                            <div class="lsm-toolbar">
                                <div class="lsm-info">Each active block adds one element to the final prompt, in the displayed order.</div>
                                <div class="lsm-toolbar-actions">
                                    <button class="lsm-add-text-btn">＋ New Text Block</button>
                                    <button class="lsm-add-btn">＋ New List Block</button>
                                </div>
                            </div>
                            <div class="lsm-groups-container"></div>
                        </div>
                        <div class="lsm-tab-pane lsm-ollama-pane lsm-hidden"></div>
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
            blocksPane: backdrop.querySelector(".lsm-blocks-pane"),
            ollamaPane: backdrop.querySelector(".lsm-ollama-pane"),
            tabBtns: backdrop.querySelectorAll(".lsm-tab-btn"),
            addBtn: backdrop.querySelector(".lsm-add-btn"),
            addTextBtn: backdrop.querySelector(".lsm-add-text-btn"),
            copyBtn: backdrop.querySelector(".lsm-copy-btn"),
            closeBtns: backdrop.querySelectorAll(".lsm-close-btn, .lsm-app-close"),
        };
        stopComfyEvents(appDom.panel);
        appDom.tabBtns.forEach(btn => btn.addEventListener("click", () => {
            activeTab = btn.dataset.tab || "blocks";
            renderAppTabs();
            if (activeTab === "ollama") renderOllamaPanel();
            else renderAppGroups();
        }));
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
        renderAppTabs();
        if (activeTab === "ollama") renderOllamaPanel();
        else renderAppGroups();
    }
    function renderAppTabs() {
        if (!appDom) return;
        appDom.tabBtns.forEach(btn => btn.classList.toggle("active", btn.dataset.tab === activeTab));
        appDom.blocksPane?.classList.toggle("lsm-hidden", activeTab !== "blocks");
        appDom.ollamaPane?.classList.toggle("lsm-hidden", activeTab !== "ollama");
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

    // ───────────────── Ollama APP tab ─────────────────
    function modelOptionsHtml() {
        const values = ollamaState.models?.length ? ollamaState.models.map(m => m.name) : (ollamaState.model ? [ollamaState.model] : []);
        if (!values.length) return `<option value="">No model loaded</option>`;
        return values.map(name => `<option value="${escHtml(name)}" ${name === ollamaState.model ? "selected" : ""}>${escHtml(name)}</option>`).join("");
    }
    function presetOptionsHtml() {
        const values = ollamaState.presets || [];
        if (!values.length) return `<option value="">No preset saved</option>`;
        return `<option value="">Select preset…</option>` + values.map(name => `<option value="${escHtml(name)}" ${name === ollamaState.presetName ? "selected" : ""}>${escHtml(name)}</option>`).join("");
    }
    async function refreshOllamaPresets({ rerender = true } = {}) {
        try {
            const data = await apiOllamaPresets();
            ollamaState.presets = data.presets || [];
            ollamaState.presetsFolder = data.folder || "";
        } catch (e) {
            ollamaState.status = "Preset error: " + e.message;
        }
        if (rerender) renderOllamaPanel();
    }
    function renderOllamaPanel() {
        if (!appDom?.ollamaPane) return;
        const sourcePrompt = computeOutput() === "—" ? "" : computeOutput();
        appDom.ollamaPane.innerHTML = `
            <div class="lsm-ollama-card">
                <div class="lsm-ollama-card-head">Ollama prompt enrichment</div>
                <div class="lsm-ollama-card-body">
                    <div class="lsm-row lsm-ollama-enable-row">
                        <input id="mpo-enable-${node.id}" class="lsm-ollama-enable-check" type="checkbox" ${ollamaState.enabled ? "checked" : ""} />
                        <label for="mpo-enable-${node.id}" class="lsm-ollama-enable-label">Enable Ollama enrichment on SpaghUI run</label>
                    </div>
                    <div class="lsm-ollama-enable-help">
                        When enabled, the node sends the current final prompt to the selected Ollama model during queue/run and outputs the enriched prompt.
                        The manual input prompt is not saved in presets; the source prompt always comes from the Blocks tab.
                    </div>
                    ${ollamaState.enabled ? "" : `<div class="lsm-ollama-disabled-note">Ollama enrichment is currently disabled. The node will output the normal MetaPrompt result.</div>`}
                </div>
            </div>

            <div class="lsm-ollama-card">
                <div class="lsm-ollama-card-head">Preset folder</div>
                <div class="lsm-ollama-card-body">
                    <div class="lsm-row wrap">
                        <label class="lsm-label">Preset:</label>
                        <select class="lsm-select lsm-preset-select" style="min-width:220px">${presetOptionsHtml()}</select>
                        <input class="lsm-input lsm-preset-name" type="text" value="${escHtml(ollamaState.presetName)}" placeholder="Preset name" style="width:220px" />
                        <button class="lsm-app-btn lsm-preset-load">Load</button>
                        <button class="lsm-app-btn primary lsm-preset-save">Save</button>
                        <button class="lsm-app-btn danger lsm-preset-delete">Delete</button>
                        <button class="lsm-app-btn lsm-preset-refresh">Refresh</button>
                    </div>
                    <div class="lsm-info">Presets are stored as JSON files in <code>Orion4D_MetaPrompt/ollama_presets</code>. They save Ollama settings only, never the current input prompt.</div>
                    ${ollamaState.presetsFolder ? `<div class="lsm-info lsm-mono">${escHtml(ollamaState.presetsFolder)}</div>` : ""}
                </div>
            </div>

            <div class="lsm-ollama-card">
                <div class="lsm-ollama-card-head">Connection and model</div>
                <div class="lsm-ollama-card-body">
                    <div class="lsm-row wrap">
                        <label class="lsm-label">URL:</label>
                        <input class="lsm-input flex lsm-ollama-url lsm-mono" type="text" value="${escHtml(ollamaState.url)}" />
                        <button class="lsm-app-btn lsm-ollama-refresh">Refresh models</button>
                        <span class="lsm-pill">${escHtml(ollamaState.status || "Idle")}</span>
                    </div>
                    <div class="lsm-row">
                        <label class="lsm-label">Model:</label>
                        <select class="lsm-select flex lsm-ollama-model">${modelOptionsHtml()}</select>
                    </div>
                    <div class="lsm-row wrap">
                        <label class="lsm-label">API mode:</label>
                        <select class="lsm-select lsm-ollama-api-mode" style="width:150px">
                            <option value="auto" ${ollamaState.apiMode === "auto" ? "selected" : ""}>Auto: Chat → Generate</option>
                            <option value="chat" ${ollamaState.apiMode === "chat" ? "selected" : ""}>Chat API</option>
                            <option value="generate" ${ollamaState.apiMode === "generate" ? "selected" : ""}>Generate API</option>
                        </select>
                        <label class="lsm-label">Temperature:</label>
                        <input class="lsm-input lsm-ollama-temp" type="text" inputmode="decimal" value="${escHtml(ollamaState.temperature)}" style="width:90px" />
                        <label class="lsm-label">Max tokens:</label>
                        <input class="lsm-input lsm-ollama-num" type="number" step="1" value="${escHtml(ollamaState.numPredict)}" style="width:100px" />
                        <label class="lsm-label">Keep alive:</label>
                        <input class="lsm-input lsm-ollama-keep" type="text" value="${escHtml(ollamaState.keepAlive)}" style="width:80px" />
                    </div>
                    <div class="lsm-row wrap">
                        <label class="lsm-label">Ollama seed:</label>
                        <select class="lsm-select lsm-ollama-seed-mode" style="width:130px">
                            <option value="off" ${ollamaState.seedMode === "off" ? "selected" : ""}>Off</option>
                            <option value="fixed" ${ollamaState.seedMode === "fixed" ? "selected" : ""}>Fixed</option>
                            <option value="randomize" ${ollamaState.seedMode === "randomize" ? "selected" : ""}>Randomize</option>
                        </select>
                        <input class="lsm-input lsm-ollama-seed" type="number" min="0" max="${MAX_SEED}" step="1" value="${escHtml(ollamaState.seed)}" style="width:130px" />
                        <button class="lsm-app-btn lsm-ollama-seed-dice" title="New Ollama seed">🎲</button>
                        <label class="lsm-label" style="display:flex;align-items:center;gap:6px;white-space:normal">
                            <input class="lsm-ollama-retry" type="checkbox" ${ollamaState.retryIdentical !== false ? "checked" : ""} />
                            Retry once if output is unchanged
                        </label>
                        <label class="lsm-label" style="display:flex;align-items:center;gap:6px;white-space:normal">
                            <input class="lsm-ollama-fallback-empty" type="checkbox" ${ollamaState.fallbackOnEmpty !== false ? "checked" : ""} />
                            Fallback to source prompt if Ollama returns empty
                        </label>
                    </div>
                    <div class="lsm-info">API Auto uses /api/chat first, then /api/generate if needed. Seed affects the Ollama generation only; if a seeded request returns empty, Python retries once without the seed.</div>
                </div>
            </div>

            <div class="lsm-ollama-card">
                <div class="lsm-ollama-card-head">Prompt engineering settings</div>
                <div class="lsm-ollama-card-body">
                    <label class="lsm-label">System prompt</label>
                    <textarea class="lsm-textarea lsm-ollama-system" rows="4" spellcheck="false">${escHtml(ollamaState.system)}</textarea>
                    <label class="lsm-label">Instruction added before the current final prompt</label>
                    <textarea class="lsm-textarea lsm-ollama-instruction" rows="5" spellcheck="false">${escHtml(ollamaState.instruction)}</textarea>
                    <label class="lsm-label">Current source prompt preview</label>
                    <div class="lsm-ollama-final-source">${escHtml(sourcePrompt || "No prompt yet. Add blocks in the Blocks tab.")}</div>
                </div>
            </div>
        `;

        const pane = appDom.ollamaPane;
        const enableInput = pane.querySelector(".lsm-ollama-enable-check");
        const urlInput = pane.querySelector(".lsm-ollama-url");
        const modelSelect = pane.querySelector(".lsm-ollama-model");
        const refreshBtn = pane.querySelector(".lsm-ollama-refresh");
        const apiModeInput = pane.querySelector(".lsm-ollama-api-mode");
        const tempInput = pane.querySelector(".lsm-ollama-temp");
        const numInput = pane.querySelector(".lsm-ollama-num");
        const keepInput = pane.querySelector(".lsm-ollama-keep");
        const seedModeInput = pane.querySelector(".lsm-ollama-seed-mode");
        const seedInput = pane.querySelector(".lsm-ollama-seed");
        const seedDice = pane.querySelector(".lsm-ollama-seed-dice");
        const retryInput = pane.querySelector(".lsm-ollama-retry");
        const fallbackInput = pane.querySelector(".lsm-ollama-fallback-empty");
        const sysInput = pane.querySelector(".lsm-ollama-system");
        const instructionInput = pane.querySelector(".lsm-ollama-instruction");
        const presetSelect = pane.querySelector(".lsm-preset-select");
        const presetName = pane.querySelector(".lsm-preset-name");

        function pullOllama() {
            ollamaState.enabled = !!enableInput.checked;
            ollamaState.url = urlInput.value.trim() || "http://127.0.0.1:11434";
            ollamaState.model = modelSelect.value || ollamaState.model;
            ollamaState.apiMode = apiModeInput.value || "auto";
            ollamaState.temperature = tempInput.value;
            ollamaState.numPredict = numInput.value;
            ollamaState.keepAlive = keepInput.value || "5m";
            ollamaState.seedMode = seedModeInput.value || "off";
            ollamaState.seed = String(Math.max(0, Math.min(MAX_SEED, parseInt(seedInput.value || "0", 10) || 0)));
            ollamaState.retryIdentical = !!retryInput.checked;
            ollamaState.fallbackOnEmpty = !!fallbackInput.checked;
            ollamaState.system = sysInput.value;
            ollamaState.instruction = instructionInput.value;
            ollamaState.presetName = presetName.value.trim();
            syncWidgetsDebounced();
        }

        [urlInput, tempInput, numInput, keepInput, sysInput, instructionInput, presetName].forEach(el => {
            el.addEventListener("input", pullOllama);
        });
        enableInput.addEventListener("change", () => { pullOllama(); renderOllamaPanel(); syncWidgets(); });
        modelSelect.addEventListener("change", () => { pullOllama(); syncWidgets(); });
        apiModeInput.addEventListener("change", () => { pullOllama(); syncWidgets(); });
        seedModeInput.addEventListener("change", () => { pullOllama(); syncWidgets(); });
        seedInput.addEventListener("input", () => { pullOllama(); syncWidgetsDebounced(); });
        seedDice.addEventListener("click", () => { seedInput.value = String(randSeed()); pullOllama(); renderOllamaPanel(); syncWidgets(); });
        retryInput.addEventListener("change", () => { pullOllama(); syncWidgets(); });
        fallbackInput.addEventListener("change", () => { pullOllama(); syncWidgets(); });
        presetSelect.addEventListener("change", () => {
            ollamaState.presetName = presetSelect.value;
            presetName.value = ollamaState.presetName;
            syncWidgets();
        });

        refreshBtn.addEventListener("click", async () => {
            pullOllama();
            ollamaState.status = "Fetching models…";
            renderOllamaPanel();
            try {
                const data = await apiOllamaModels(ollamaState.url);
                ollamaState.models = data.models || [];
                if (!ollamaState.model && ollamaState.models.length) ollamaState.model = ollamaState.models[0].name;
                if (ollamaState.model && !ollamaState.models.some(m => m.name === ollamaState.model) && ollamaState.models.length) ollamaState.model = ollamaState.models[0].name;
                ollamaState.status = `${ollamaState.models.length} model(s)`;
            } catch (e) {
                ollamaState.status = "Error: " + e.message;
            }
            renderOllamaPanel();
            syncWidgets();
        });

        pane.querySelector(".lsm-preset-refresh").addEventListener("click", async () => {
            pullOllama();
            await refreshOllamaPresets();
            syncWidgets();
        });
        pane.querySelector(".lsm-preset-save").addEventListener("click", async () => {
            pullOllama();
            if (!ollamaState.presetName) {
                ollamaState.status = "Preset name required";
                renderOllamaPanel();
                return;
            }
            try {
                await apiSaveOllamaPreset(ollamaState.presetName, sanitizeOllamaSettings());
                ollamaState.status = "Preset saved";
                await refreshOllamaPresets({ rerender: false });
            } catch (e) {
                ollamaState.status = "Save error: " + e.message;
            }
            renderOllamaPanel();
            syncWidgets();
        });
        pane.querySelector(".lsm-preset-load").addEventListener("click", async () => {
            const name = presetName.value.trim() || presetSelect.value;
            if (!name) {
                ollamaState.status = "Select a preset first";
                renderOllamaPanel();
                return;
            }
            try {
                const data = await apiLoadOllamaPreset(name);
                applyOllamaSettings(data.settings || {});
                ollamaState.presetName = data.name || name;
                ollamaState.status = "Preset loaded";
            } catch (e) {
                ollamaState.status = "Load error: " + e.message;
            }
            renderOllamaPanel();
            syncWidgets();
        });
        pane.querySelector(".lsm-preset-delete").addEventListener("click", async () => {
            const name = presetName.value.trim() || presetSelect.value;
            if (!name) {
                ollamaState.status = "Select a preset first";
                renderOllamaPanel();
                return;
            }
            if (!confirm(`Delete Ollama preset "${name}"?`)) return;
            try {
                await apiDeleteOllamaPreset(name);
                ollamaState.status = "Preset deleted";
                if (ollamaState.presetName === name) ollamaState.presetName = "";
                await refreshOllamaPresets({ rerender: false });
            } catch (e) {
                ollamaState.status = "Delete error: " + e.message;
            }
            renderOllamaPanel();
            syncWidgets();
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
        if (ollamaState.enabled && ollamaState.seedMode === "randomize") {
            ollamaState.seed = String(randSeed());
            changed = true;
        }
        if (changed) {
            renderAppGroups();
            if (activeTab === "ollama") renderOllamaPanel();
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

    node._metapromptRestoreOllama = (settings) => {
        applyOllamaSettings(settings || {});
        renderApp();
        syncWidgets();
    };

    // Restore immediately from workflow/image metadata before the first sync.
    // When a workflow is loaded from a generated image, SpaghUI may provide
    // complex custom UI state through widget_values instead of properties.
    // If we sync defaults first, the Ollama settings appear to "jump" back to
    // disabled / no model loaded. This restore pass prevents that.
    try {
        // Restoring blocks syncs both widgets. Read both snapshots first.
        const savedState = readSerializedObject(node, null, "metaprompt_state", "metaprompt_state_json", "metaprompt_state_json");
        const savedOllama = readSerializedObject(node, null, "metaprompt_ollama_settings", "metaprompt_ollama_settings_json", "metaprompt_ollama_settings_json");
        if (savedState?.groups?.length) node._metapromptRestore(savedState);
        if (savedOllama) node._metapromptRestoreOllama(savedOllama);
    } catch (e) {
        console.warn("[MetaPrompt Ollama APP] initial restore failed:", e);
    }

    refreshOllamaPresets({ rerender: false });
    updateMini();
    syncWidgets();
}

// --- END OF FILE metaprompt_ollama.js ---

export const replaceFields = true;
export function render(panel, context) {
  ensureCSS();
  const node = makeProxy(panel, context);
  initNode.call(node);

  node.activate();
}
