const fallbackRegistry = [
    {
        id: "circle_text",
        name: "Circle Text",
        path: "./fx/fx-circle-text.js",
        filename: "fx-circle-text.js",
        description: "Places the active layer text around a circular path. Stroke and shadow use the normal layer settings.",
    },
];

let fxRegistry = [];
const moduleCache = new Map();

function normalizeRegistryItem(item) {
    if (!item || !item.id || !item.path) return null;
    return {
        id: String(item.id),
        name: String(item.name || item.id),
        path: String(item.path),
        filename: String(item.filename || ""),
        description: String(item.description || ""),
        builtin: Boolean(item.builtin),
        mtime: Number(item.mtime || 0),
    };
}

export function listFX() {
    return fxRegistry.length ? fxRegistry : fallbackRegistry;
}

export async function refreshFXRegistry() {
    try {
        const response = await fetch(`/textmakerpro/fx-list?_=${Date.now()}`, { cache: "no-store" });
        if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
        const payload = await response.json();
        const items = Array.isArray(payload?.items) ? payload.items : [];
        const normalized = items.map(normalizeRegistryItem).filter(Boolean);
        fxRegistry = normalized.length ? normalized : fallbackRegistry;
    } catch (error) {
        console.warn("[TextMakerPro] FX registry fallback:", error);
        fxRegistry = fallbackRegistry;
    }
    return listFX();
}

export function getFXInfo(id) {
    return listFX().find((item) => item.id === id) || null;
}

export function getLoadedFXModule(id) {
    return moduleCache.get(id) || null;
}

export function clearFXModuleCache(id = null) {
    if (id) moduleCache.delete(id);
    else moduleCache.clear();
}

export async function loadFXModule(id, { forceReload = false } = {}) {
    if (!id) return null;
    if (!forceReload && moduleCache.has(id)) return moduleCache.get(id);

    const registryInfo = getFXInfo(id);
    if (!registryInfo) throw new Error(`Unknown FX: ${id}`);

    const importPath = registryInfo.path.includes("?")
        ? registryInfo.path
        : `${registryInfo.path}?v=${registryInfo.mtime || Date.now()}`;
    const module = await import(importPath);
    const moduleInfo = module.info && typeof module.info === "object" ? module.info : {};
    const normalized = {
        ...module,
        info: {
            ...registryInfo,
            ...moduleInfo,
            id: registryInfo.id,
        },
        configSchema: Array.isArray(module.configSchema) ? module.configSchema : [],
    };
    moduleCache.set(id, normalized);
    return normalized;
}
