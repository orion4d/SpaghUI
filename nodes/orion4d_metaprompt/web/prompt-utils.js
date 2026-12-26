// Shared block state, seed selection and list browser for both MetaPrompt editors.
import { api } from "./bridge.js";

export function ensureCSS() {
    if (document.getElementById("metaprompt-style-app")) return;
    const link = document.createElement("link");
    link.id = "metaprompt-style-app";
    link.rel = "stylesheet";
    link.href = new URL("./prompt-editor.css", import.meta.url).href;
    document.head.appendChild(link);
}

export const MAX_SEED = 2147483647;
export const DEFAULT_NAV_LOCK = "{PACKAGE}/lists";

export function randSeed() { return Math.floor(Math.random() * MAX_SEED); }
export function escHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;").replace(/</g, "&lt;")
        .replace(/>/g, "&gt;").replace(/\"/g, "&quot;");
}
export function debounce(fn, delay = 300) {
    let timer = null;
    return function (...args) {
        clearTimeout(timer);
        timer = setTimeout(() => fn.apply(this, args), delay);
    };
}
export function makeGroup(overrides = {}) {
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
export function makeTextBlock(overrides = {}) {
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
export function normalizeSeed(seed) {
    const n = parseInt(seed, 10);
    return Number.isFinite(n) ? Math.max(0, Math.min(MAX_SEED, n)) : 0;
}
function randomIndexFromSeed(seed, n) {
    const s = Math.abs(normalizeSeed(seed)) >>> 0;
    return (((s * 1664525 + 1013904223) >>> 0) % n);
}
export function resolveGroupIndex(g) {
    const n = g.lines?.length ?? 0;
    if (!n) return -1;
    const seed = normalizeSeed(g.seed);
    if (g.seed_mode === "randomize") return randomIndexFromSeed(seed, n);
    if (g.seed_mode === "increment") return seed % n;
    if (g.seed_mode === "decrement") return n - 1 - (seed % n);
    return Math.max(0, Math.min(parseInt(g.selected_index, 10) || 0, n - 1));
}
export function resolveGroupLine(g) {
    const edited = (g.edited_line ?? "").trim();
    if (edited) return edited;
    if (!g.lines?.length) return String(g.cached_line ?? "");
    const idx = resolveGroupIndex(g);
    return g.lines[idx] ?? String(g.cached_line ?? "");
}
export function resolveGroupPart(g) {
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
export function sanitizeState(groups, extras = {}) {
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
export function normalizePathForCompare(path) {
    return String(path ?? "")
        .replace(/\\/g, "/")
        .replace(/\/+/g, "/")
        .replace(/\/$/, "")
        .toLowerCase();
}
export async function jsonOrError(res) {
    let data = null;
    try { data = await res.json(); } catch (_) { /* ignore */ }
    if (!res.ok) {
        throw new Error(data?.error || ("HTTP " + res.status));
    }
    return data ?? {};
}
export async function apiListDir(path, customRoot = "") {
    const params = new URLSearchParams({ path });
    if (customRoot) params.set("root", customRoot);
    const res = await api.fetchApi("/orion4d/metaprompt/list_dir?" + params.toString());
    return jsonOrError(res);
}
export async function apiReadFile(path, customRoot = "") {
    const params = new URLSearchParams({ path });
    if (customRoot) params.set("root", customRoot);
    const res = await api.fetchApi("/orion4d/metaprompt/read_file?" + params.toString());
    return jsonOrError(res);
}
export function stopComfyEvents(el) {
    const stop = e => e.stopPropagation();
    ["pointerdown", "mousedown", "mouseup", "click", "dblclick", "wheel", "keydown", "keyup", "contextmenu"].forEach(ev => {
        el.addEventListener(ev, stop, { capture:false });
    });
}
export function copyText(text) {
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

// Capture the original value before the first sync writes to the proxy.
export function bindState(node, name) {
    const key = name + "_json";
    const widget = node.widgets.find(w => w.name === key)
        ?? node.addWidget("text", key, "{}", () => {}, { hidden: true });
    const index = node.widgets.indexOf(widget);
    const initial = [
        node.properties[name], node.properties[key], node.widgets_values[index], widget.value,
    ].map(parseSerializedObject).find(Boolean);

    // Keep hidden fields enabled so they remain part of the queued prompt.
    widget.hidden = true;
    widget.disabled = false;
    widget.type = "hidden";
    widget.options.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};

    return {
        initial,
        write(value) {
            const json = JSON.stringify(value);
            node.properties[name] = value;
            node.properties[key] = json;
            widget.value = json;
            node.widgets_values[index] = json;
        },
    };
}
