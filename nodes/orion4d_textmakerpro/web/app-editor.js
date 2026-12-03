import { clearFXModuleCache, getFXInfo, getLoadedFXModule, listFX, loadFXModule, refreshFXRegistry } from "./fx-registry.js?v=22";

(() => {
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    const overlay = document.getElementById("overlay");
    const overlayCtx = overlay.getContext("2d");
    const canvasStack = document.getElementById("canvasStack");
    const stage = document.getElementById("stage");
    const layerList = document.getElementById("layerList");
    const propertyPanel = document.getElementById("propertyPanel");
    const appRoot = document.querySelector(".app");

    const $ = (id) => document.getElementById(id);
    const uid = () => `layer_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
    const round3 = (v) => Math.round(Number(v || 0) * 1000) / 1000;
    const isMac = /Mac|iPod|iPhone|iPad/.test(navigator.platform || "");

    const toolFXBtn = $("toolFX");
    const fxSelector = $("fxSelector");
    const fxControls = $("fxControls");
    const fxInfo = $("fxInfo");
    const refreshFXBtn = $("refreshFX");
    const manualFXEnabled = $("manualFXEnabled");
    const manualFXName = $("manualFXName");
    const manualFXCode = $("manualFXCode");
    const testManualFXBtn = $("testManualFX");
    const saveManualFXBtn = $("saveManualFX");
    const deleteSavedFXBtn = $("deleteSavedFX");

    const tools = ["transform", "zoom", "hand"];
    const anchorValues = ["center", "top_left", "top_center", "top_right", "bottom_left", "bottom_center", "bottom_right"];
    const anchorLabels = {
        center: "Center — x0/y0 = canvas center",
        top_left: "Top left",
        top_center: "Top center",
        top_right: "Top right",
        bottom_left: "Bottom left",
        bottom_center: "Bottom center",
        bottom_right: "Bottom right",
    };
    const browserFonts = ["Arial", "Impact", "Georgia", "Times New Roman", "Trebuchet MS", "Verdana", "Courier New", "Comic Sans MS"];

    let state = defaultState();
    let activeLayerId = state.layers[0]?.id || null;
    let interaction = null;
    let activeTool = "transform";
    let previousToolBeforeSpace = "transform";
    let spaceDown = false;
    let altDown = false;
    let zoom = 1;
    let lastPropertyLayerId = null;
    let customFonts = [];
    let draggedLayerId = null;
    let selectedLayerIds = new Set(activeLayerId ? [activeLayerId] : []);
    let soloLayerId = null;

    const imageCache = new Map();
    const pendingFXLoads = new Set();
    const manualFXCache = new Map();
    const pendingManualFXLoads = new Set();
    const history = { undo: [], redo: [], limit: 36, locked: false };

    function defaultManualFXCode() {
        return [
            'export const info = {',
            '  id: "manual_fx",',
            '  name: "Manual FX",',
            '  description: "Manual TextMakerPro FX script."',
            '};',
            '',
            'export const configSchema = [];',
            '',
            'export function apply(context, layer, fxSettings = {}, api = {}) {',
            '  const metrics = api.metrics;',
            '  const lines = api.lines || String(layer.text || "").split(/\\r?\\n/);',
            '  const lineHeight = metrics.lineHeightPx;',
            '  const top = -metrics.height / 2;',
            '',
            '  const fontStyle = layer.fontStyle || "normal";',
            '  const fontWeight = layer.fontWeight || "700";',
            '  const fontSize = layer.fontSize || 96;',
            '  const fontFamily = String(layer.fontFamily || "Arial").replace(/"/g, "");',
            '  context.font = api.getFont ? api.getFont(layer) : fontStyle + " " + fontWeight + " " + fontSize + "px \\"" + fontFamily + "\\"";',
            '  context.textBaseline = "alphabetic";',
            '  context.textAlign = layer.align || "center";',
            '  context.fillStyle = layer.color || "#ffffff";',
            '  context.strokeStyle = layer.strokeColor || "#000000";',
            '  context.lineWidth = Number(layer.strokeWidth || 0);',
            '  context.lineJoin = "round";',
            '',
            '  for (let i = 0; i < lines.length; i++) {',
            '    const y = top + i * lineHeight + Number(layer.fontSize || 96);',
            '    const x = layer.align === "left" ? -metrics.width / 2 : layer.align === "right" ? metrics.width / 2 : 0;',
            '    if (Number(layer.strokeWidth || 0) > 0) api.drawTextWithLetterSpacing(context, lines[i], x, y, Number(layer.letterSpacing || 0), "stroke");',
            '    if (!layer.fillTransparent) api.drawTextWithLetterSpacing(context, lines[i], x, y, Number(layer.letterSpacing || 0), "fill");',
            '  }',
            '}',
            '',
        ].join("\\n");
    }

    function defaultState(width = 1024, height = 1024, transparent = true, bg = "#ffffff") {
        return {
            version: 18,
            canvas: { width, height, transparent_background: transparent, background_hex: bg },
            layers: [createLayer({
                type: "text",
                name: "Text layer 1",
                text: "TextMakerPro",
                x: 0,
                y: 0,
                coordAnchor: "center",
                fontSize: 96,
            })],
        };
    }

    function baseLayer(overrides = {}) {
        return {
            id: uid(),
            type: "text",
            name: "Layer",
            visible: true,
            locked: false,
            opacity: 1,
            x: 0,
            y: 0,
            coordAnchor: "center",
            rotation: 0,
            scaleX: 1,
            scaleY: 1,
            lockAspect: true,
            color: "#ffffff",
            strokeColor: "#000000",
            strokeWidth: 0,
            fillTransparent: false,
            blend: "source-over",
            shadowEnabled: false,
            shadowColor: "#000000",
            shadowOpacity: 1,
            shadowBlur: 0,
            shadowOffsetX: 0,
            shadowOffsetY: 0,
            activeFX: null,
            fxSettings: {},
            manualFXEnabled: false,
            manualFXName: "fx-manual-script.js",
            manualFXCode: defaultManualFXCode(),
            manualFXSettings: {},
            clipToShapeId: "",
            ...overrides,
        };
    }

    function createLayer(overrides = {}) {
        const type = overrides.type || "text";
        if (type === "shape") {
            return baseLayer({
                type: "shape",
                name: "Shape layer",
                shapeKind: "ellipse",
                shapeFillCanvas: false,
                shapeWidth: 320,
                shapeHeight: 220,
                rectRadiusTL: 0,
                rectRadiusTR: 0,
                rectRadiusBR: 0,
                rectRadiusBL: 0,
                shapeRoundness: 0,
                polygonSides: 5,
                starPoints: 5,
                starOuterDiameter: 320,
                starInnerDiameter: 150,
                starRoundness: 0,
                color: "#ffffff",
                strokeWidth: 0,
                ...overrides,
            });
        }
        if (type === "image") {
            return baseLayer({
                type: "image",
                name: "Pixel layer",
                imageDataUrl: "",
                imageImportMode: "original",
                imageNaturalWidth: 1,
                imageNaturalHeight: 1,
                imageWidth: 320,
                imageHeight: 320,
                ...overrides,
            });
        }
        return baseLayer({
            type: "text",
            name: "Text layer",
            text: "New text",
            fontFamily: "Arial",
            fontSize: 96,
            fontWeight: "700",
            fontStyle: "normal",
            letterSpacing: 0,
            lineHeight: 1.15,
            align: "center",
            ...overrides,
        });
    }

    function structuredCloneSafe(value) {
        try { return structuredClone(value); }
        catch { return JSON.parse(JSON.stringify(value)); }
    }

    function activeLayer() {
        return state.layers.find((layer) => layer.id === activeLayerId) || null;
    }

    function isMaskCandidate(layer) {
        return Boolean(layer && (layer.type === "shape" || layer.type === "text"));
    }

    function isLayerIdValid(id) {
        return state.layers.some((layer) => layer.id === id);
    }

    function normalizeSelection() {
        selectedLayerIds = new Set([...selectedLayerIds].filter((id) => isLayerIdValid(id)));
        if (!activeLayerId || !isLayerIdValid(activeLayerId)) activeLayerId = state.layers[0]?.id || null;
        if (activeLayerId && !selectedLayerIds.size) selectedLayerIds.add(activeLayerId);
        if (soloLayerId && !isLayerIdValid(soloLayerId)) soloLayerId = null;
    }

    function setSingleSelection(id) {
        activeLayerId = id;
        selectedLayerIds = new Set(id ? [id] : []);
    }

    function setActiveLayer(id, options = {}) {
        if (!id || !isLayerIdValid(id)) return;
        if (options.additive) {
            if (selectedLayerIds.has(id) && selectedLayerIds.size > 1) selectedLayerIds.delete(id);
            else selectedLayerIds.add(id);
            activeLayerId = selectedLayerIds.has(id) ? id : ([...selectedLayerIds].at(-1) || id);
            if (!selectedLayerIds.size && id) selectedLayerIds.add(id);
        } else {
            setSingleSelection(id);
        }
        normalizeSelection();
        lastPropertyLayerId = null;
        renderAll({ refreshProperties: true });
        syncFXPanelForActiveLayer();
    }

    function selectedBaseIds() {
        normalizeSelection();
        return selectedLayerIds.size ? [...selectedLayerIds] : (activeLayerId ? [activeLayerId] : []);
    }

    function selectedLayerArray() {
        const ids = new Set(selectedBaseIds());
        return state.layers.filter((layer) => ids.has(layer.id));
    }

    function maskLayerById(id) {
        if (!id) return null;
        const mask = state.layers.find((item) => item.id === id && isMaskCandidate(item));
        return mask || null;
    }

    function layerCanRender(layer) {
        return Boolean(layer?.visible && (!soloLayerId || layer.id === soloLayerId));
    }

    function serializeState() {
        return JSON.stringify(state);
    }

    function restoreState(serialized) {
        history.locked = true;
        try {
            state = normalizeConfig(JSON.parse(serialized || "{}"));
            if (!state.layers.some((layer) => layer.id === activeLayerId)) activeLayerId = state.layers[0]?.id || null;
            selectedLayerIds = new Set(activeLayerId ? [activeLayerId] : []);
            normalizeSelection();
            lastPropertyLayerId = null;
            preloadStateFXModules();
            renderAll({ refreshProperties: true });
            syncFXPanelForActiveLayer();
        } finally {
            history.locked = false;
            updateHistoryButtons();
        }
    }

    function pushHistory() {
        if (history.locked) return;
        const snapshot = serializeState();
        if (history.undo[history.undo.length - 1] === snapshot) return;
        history.undo.push(snapshot);
        if (history.undo.length > history.limit) history.undo.shift();
        history.redo.length = 0;
        updateHistoryButtons();
    }

    function undo() {
        if (!history.undo.length) return;
        const current = serializeState();
        const previous = history.undo.pop();
        history.redo.push(current);
        if (history.redo.length > history.limit) history.redo.shift();
        restoreState(previous);
    }

    function redo() {
        if (!history.redo.length) return;
        const current = serializeState();
        const next = history.redo.pop();
        history.undo.push(current);
        if (history.undo.length > history.limit) history.undo.shift();
        restoreState(next);
    }

    function updateHistoryButtons() {
        const undoBtn = $("undoAction");
        const redoBtn = $("redoAction");
        if (undoBtn) undoBtn.disabled = history.undo.length === 0;
        if (redoBtn) redoBtn.disabled = history.redo.length === 0;
    }

    function updateActionButtons() {
        const selectedVisibleLayers = selectedLayerArray().filter((layer) => layer?.visible);
        const selectedHasLocked = selectedVisibleLayers.some((layer) => layer?.locked);
        const visibleLayers = state.layers.filter((layer) => layer?.visible);
        const exportableLayers = state.layers.filter((layer) => layerCanRender(layer));
        const active = activeLayer();
        const activeIndex = active ? state.layers.findIndex((layer) => layer.id === active.id) : -1;
        const mergeBtn = $("mergeSelected");
        const flattenBtn = $("flattenAll");
        const exportBtn = $("quickExportPng");
        const deleteBtn = $("deleteLayer");
        const layerUpBtn = $("layerUp");
        const layerDownBtn = $("layerDown");
        if (mergeBtn) mergeBtn.disabled = selectedVisibleLayers.length < 2 || selectedHasLocked;
        if (flattenBtn) flattenBtn.disabled = visibleLayers.length < 1;
        if (exportBtn) exportBtn.disabled = exportableLayers.length < 1;
        if (deleteBtn) deleteBtn.disabled = !active || active.locked;
        if (layerUpBtn) layerUpBtn.disabled = !active || active.locked || activeIndex >= state.layers.length - 1;
        if (layerDownBtn) layerDownBtn.disabled = !active || active.locked || activeIndex <= 0;
    }

    function setFXPanelOpen(open) {
        appRoot?.classList.toggle("fx-open", Boolean(open));
        toolFXBtn?.classList.toggle("active", Boolean(open));
        renderOverlay();
    }

    function setupFXSelector(selectedId = null) {
        if (!fxSelector) return;
        const previous = selectedId ?? fxSelector.value ?? activeLayer()?.activeFX ?? "";
        fxSelector.innerHTML = "";
        const none = document.createElement("option");
        none.value = "";
        none.textContent = "No FX";
        fxSelector.appendChild(none);
        for (const item of listFX()) {
            const option = document.createElement("option");
            option.value = item.id;
            option.textContent = item.name || item.filename || item.id;
            if (item.filename) option.title = item.filename;
            fxSelector.appendChild(option);
        }
        if (previous && !getFXInfo(previous)) {
            const missing = document.createElement("option");
            missing.value = previous;
            missing.textContent = `${previous} (missing)`;
            fxSelector.appendChild(missing);
        }
        fxSelector.value = previous || "";
    }

    async function reloadFXRegistry({ forceModuleReload = false } = {}) {
        if (fxInfo) fxInfo.textContent = "Scanning web/fx…";
        const current = activeLayer()?.activeFX || fxSelector?.value || "";
        if (forceModuleReload) clearFXModuleCache();
        await refreshFXRegistry();
        setupFXSelector(current);
        syncFXPanelForActiveLayer();
        renderCanvas();
        renderOverlay();
    }

    function simpleHash(value) {
        const text = String(value || "");
        let hash = 2166136261;
        for (let i = 0; i < text.length; i++) {
            hash ^= text.charCodeAt(i);
            hash = Math.imul(hash, 16777619);
        }
        return (hash >>> 0).toString(36);
    }

    function normalizeManualFXModule(module, layer) {
        const moduleInfo = module?.info && typeof module.info === "object" ? module.info : {};
        return {
            ...module,
            info: {
                id: moduleInfo.id || "manual_fx",
                name: moduleInfo.name || layer?.manualFXName || "Manual FX",
                description: moduleInfo.description || "Manual JavaScript FX script.",
            },
            configSchema: Array.isArray(module?.configSchema) ? module.configSchema : [],
        };
    }

    function requestManualFXModule(layer, { forceReload = false } = {}) {
        if (!layer || layer.type !== "text" || !layer.manualFXEnabled) return null;
        const source = String(layer.manualFXCode || "").trim();
        if (!source) return null;
        const key = `${layer.id}:${simpleHash(source)}`;
        if (!forceReload && manualFXCache.has(key)) return manualFXCache.get(key);
        if (pendingManualFXLoads.has(key)) return null;
        pendingManualFXLoads.add(key);
        const blob = new Blob([source], { type: "text/javascript" });
        const url = URL.createObjectURL(blob);
        import(url)
            .then((module) => {
                const normalized = normalizeManualFXModule(module, layer);
                manualFXCache.set(key, normalized);
                if (fxInfo && layer.id === activeLayerId) fxInfo.textContent = normalized.info.description || `${normalized.info.name} loaded.`;
                renderAll({ refreshProperties: false });
                renderFXControls(activeLayer());
            })
            .catch((error) => {
                console.warn("[TextMakerPro] Manual FX compile failed:", error);
                if (fxInfo && layer.id === activeLayerId) fxInfo.textContent = `Manual FX error: ${error?.message || error}`;
            })
            .finally(() => {
                pendingManualFXLoads.delete(key);
                try { URL.revokeObjectURL(url); } catch {}
            });
        return null;
    }

    function activeFXModuleForLayer(layer) {
        if (layer?.manualFXEnabled) {
            const key = `${layer.id}:${simpleHash(layer.manualFXCode || "")}`;
            return manualFXCache.get(key) || requestManualFXModule(layer);
        }
        return activeFXModule(layer);
    }

    async function apiPostJson(path, payload) {
        const response = await fetch(path, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload || {}),
        });
        let data = null;
        try { data = await response.json(); } catch {}
        if (!response.ok) throw new Error(data?.error || `${response.status} ${response.statusText}`);
        return data || {};
    }

    function syncManualFXFields(layer = activeLayer()) {
        if (!manualFXEnabled || !manualFXName || !manualFXCode) return;
        const isText = Boolean(layer && layer.type === "text");
        manualFXEnabled.disabled = !isText;
        manualFXName.disabled = !isText;
        manualFXCode.disabled = !isText;
        testManualFXBtn && (testManualFXBtn.disabled = !isText);
        saveManualFXBtn && (saveManualFXBtn.disabled = !isText);
        deleteSavedFXBtn && (deleteSavedFXBtn.disabled = !isText);
        if (!isText) {
            manualFXEnabled.checked = false;
            manualFXName.value = "";
            manualFXCode.value = "";
            return;
        }
        manualFXEnabled.checked = Boolean(layer.manualFXEnabled);
        manualFXName.value = layer.manualFXName || "fx-manual-script.js";
        manualFXCode.value = layer.manualFXCode || defaultManualFXCode();
        if (fxSelector) fxSelector.disabled = Boolean(layer.manualFXEnabled);
    }

    function syncLayerFromManualFXFields(layer = activeLayer()) {
        if (!layer || layer.type !== "text") return;
        layer.manualFXEnabled = Boolean(manualFXEnabled?.checked);
        layer.manualFXName = String(manualFXName?.value || "fx-manual-script.js");
        layer.manualFXCode = String(manualFXCode?.value || "");
        layer.manualFXSettings = layer.manualFXSettings && typeof layer.manualFXSettings === "object" ? layer.manualFXSettings : {};
    }

    async function saveManualFXScript() {
        const layer = activeLayer();
        if (!layer || layer.type !== "text") return;
        syncLayerFromManualFXFields(layer);
        try {
            const result = await apiPostJson("/textmakerpro/fx-save", { filename: layer.manualFXName, source: layer.manualFXCode });
            await reloadFXRegistry({ forceModuleReload: true });
            pushHistory();
            layer.manualFXEnabled = false;
            layer.activeFX = result.id || layer.activeFX;
            layer.fxSettings = {};
            if (fxSelector) fxSelector.value = layer.activeFX || "";
            syncManualFXFields(layer);
            renderFXControls(layer);
            renderCanvas();
            renderOverlay();
            if (fxInfo) fxInfo.textContent = `Saved script: ${result.filename || result.id}`;
        } catch (error) {
            console.warn("[TextMakerPro] Save manual FX failed:", error);
            if (fxInfo) fxInfo.textContent = `Save failed: ${error?.message || error}`;
        }
    }

    async function deleteSavedFXScript() {
        const layer = activeLayer();
        const id = fxSelector?.value || layer?.activeFX || "";
        if (!id) return;
        if (!window.confirm(`Delete saved FX script "${id}"?`)) return;
        try {
            const result = await apiPostJson("/textmakerpro/fx-delete", { id });
            await reloadFXRegistry({ forceModuleReload: true });
            if (layer?.activeFX === id) {
                pushHistory();
                layer.activeFX = null;
                layer.fxSettings = {};
            }
            setupFXSelector("");
            syncFXPanelForActiveLayer();
            renderCanvas();
            renderOverlay();
            if (fxInfo) fxInfo.textContent = `Deleted script: ${result.filename || id}`;
        } catch (error) {
            console.warn("[TextMakerPro] Delete FX failed:", error);
            if (fxInfo) fxInfo.textContent = `Delete failed: ${error?.message || error}`;
        }
    }

    function requestFXModule(id) {
        if (!id || getLoadedFXModule(id) || pendingFXLoads.has(id)) return;
        pendingFXLoads.add(id);
        loadFXModule(id)
            .then(() => {
                renderAll({ refreshProperties: false });
                renderFXControls(activeLayer());
            })
            .catch((error) => {
                console.warn("[TextMakerPro] FX module load failed:", id, error);
                if (fxInfo) fxInfo.textContent = `FX load failed: ${id}. Check the browser console and module exports.`;
            })
            .finally(() => pendingFXLoads.delete(id));
    }

    function preloadStateFXModules() {
        for (const layer of state.layers || []) if (layer.activeFX) requestFXModule(layer.activeFX);
    }

    function activeFXModule(layer) {
        const id = layer?.activeFX || "";
        if (!id || layer?.type !== "text") return null;
        const module = getLoadedFXModule(id);
        if (!module) requestFXModule(id);
        return module;
    }

    function syncFXPanelForActiveLayer() {
        const layer = activeLayer();
        if (!fxSelector || !fxControls) return;
        syncManualFXFields(layer);
        fxSelector.value = layer?.activeFX || "";
        renderFXControls(layer);
    }

    function renderFXControls(layer = activeLayer()) {
        if (!fxControls) return;
        fxControls.innerHTML = "";
        if (!layer) {
            if (fxInfo) fxInfo.textContent = "Select a text layer to use FX.";
            return;
        }
        if (layer.type !== "text") {
            if (fxInfo) fxInfo.textContent = "FX are currently attached to text layers only.";
            syncManualFXFields(layer);
            return;
        }
        syncManualFXFields(layer);
        if (layer.manualFXEnabled) {
            const module = activeFXModuleForLayer(layer);
            const info = module?.info;
            if (fxInfo) fxInfo.textContent = info?.description || "Manual JavaScript FX mode. Click Test / Apply manual JS after editing the script.";
            if (!module) {
                fxControls.innerHTML = `<div class="empty">Manual script not compiled yet. Click Test / Apply manual JS.</div>`;
                return;
            }
            layer.manualFXSettings = layer.manualFXSettings && typeof layer.manualFXSettings === "object" ? layer.manualFXSettings : {};
            const schema = Array.isArray(module.configSchema) ? module.configSchema : [];
            if (!schema.length) {
                fxControls.innerHTML = `<div class="empty">Manual FX loaded. This script has no configSchema settings.</div>`;
                return;
            }
            renderFXSchemaControls(layer, module, layer.manualFXSettings);
            return;
        }
        if (!layer.activeFX) {
            if (fxInfo) fxInfo.textContent = "FX are stored per layer. Select an effect to attach it to the active text layer.";
            return;
        }
        const info = getFXInfo(layer.activeFX);
        const module = getLoadedFXModule(layer.activeFX);
        if (fxInfo) fxInfo.textContent = info?.description || info?.name || "Loading FX module…";
        if (!info) {
            fxControls.innerHTML = `<div class="empty">FX module not found. Put the .js file back into web/fx, then click Refresh FX folder.</div>`;
            return;
        }
        if (!module) {
            requestFXModule(layer.activeFX);
            fxControls.innerHTML = `<div class="empty">Loading FX…</div>`;
            return;
        }
        layer.fxSettings = layer.fxSettings && typeof layer.fxSettings === "object" ? layer.fxSettings : {};
        renderFXSchemaControls(layer, module, layer.fxSettings);
    }

    function renderFXSchemaControls(layer, module, settings) {
        if (!fxControls) return;
        settings = settings && typeof settings === "object" ? settings : {};
        const schema = Array.isArray(module.configSchema) ? module.configSchema : [];
        if (!schema.length) {
            fxControls.innerHTML = `<div class="empty">This FX has no settings.</div>`;
            return;
        }
        for (const param of schema) {
            if (!param || !param.name) continue;
            if (settings[param.name] === undefined) settings[param.name] = param.default;
            const label = document.createElement("label");
            label.className = param.type === "checkbox" ? "inline fx-field" : "fx-field";
            let input;
            if (param.type === "select") {
                input = document.createElement("select");
                for (const optionDef of param.options || []) {
                    const option = document.createElement("option");
                    if (typeof optionDef === "string") {
                        option.value = optionDef;
                        option.textContent = optionDef;
                    } else {
                        option.value = optionDef.value;
                        option.textContent = optionDef.label || optionDef.value;
                    }
                    input.appendChild(option);
                }
            } else {
                input = document.createElement("input");
                input.type = param.type === "checkbox" ? "checkbox" : (param.type || "number");
                if (param.min !== undefined) input.min = param.min;
                if (param.max !== undefined) input.max = param.max;
                if (param.step !== undefined) input.step = param.step;
            }
            if (param.type === "checkbox") {
                input.checked = Boolean(settings[param.name]);
                const span = document.createElement("span");
                span.textContent = param.label || param.name;
                label.appendChild(input);
                label.appendChild(span);
            } else {
                label.textContent = param.label || param.name;
                input.value = settings[param.name] ?? param.default ?? "";
                label.appendChild(input);
            }
            input.addEventListener("input", () => {
                pushHistory();
                if (param.type === "checkbox") settings[param.name] = input.checked;
                else if (param.type === "number" || input.type === "number") settings[param.name] = Number(input.value || 0);
                else settings[param.name] = input.value;
                if (layer.manualFXEnabled) layer.manualFXSettings = settings;
                else layer.fxSettings = settings;
                renderCanvas();
                renderOverlay();
            });
            fxControls.appendChild(label);
        }
    }

    async function refreshFonts() {
        customFonts = [];
        try {
            const response = await fetch(`/textmakerpro/font-list?_=${Date.now()}`, { cache: "no-store" });
            if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
            const payload = await response.json();
            const items = Array.isArray(payload?.items) ? payload.items : [];
            for (const item of items) {
                if (!item?.family || !item?.path) continue;
                customFonts.push({ family: String(item.family), filename: String(item.filename || ""), path: String(item.path) });
                try {
                    if (![...document.fonts].some((font) => font.family === item.family)) {
                        const face = new FontFace(item.family, `url("${item.path}")`);
                        await face.load();
                        document.fonts.add(face);
                    }
                } catch (error) {
                    console.warn("[TextMakerPro] Custom font load failed:", item, error);
                }
            }
        } catch (error) {
            console.warn("[TextMakerPro] Font registry unavailable:", error);
        }
    }

    function fontOptionsHtml(selected = "Arial") {
        const seen = new Set();
        const all = [...browserFonts, ...customFonts.map((item) => item.family)];
        return all.filter((family) => {
            const key = family.toLowerCase();
            if (seen.has(key)) return false;
            seen.add(key);
            return true;
        }).map((family) => `<option value="${escapeHtml(family)}"${family === selected ? " selected" : ""}>${escapeHtml(family)}${customFonts.some((item) => item.family === family) ? " · custom" : ""}</option>`).join("");
    }

    function normalizeConfig(input, fallbackPayload = {}) {
        const width = Number(fallbackPayload.canvasWidth || input?.canvas?.width || 1024);
        const height = Number(fallbackPayload.canvasHeight || input?.canvas?.height || 1024);
        const transparent = Boolean(fallbackPayload.transparentBackground ?? input?.canvas?.transparent_background ?? true);
        const bg = String(fallbackPayload.backgroundHex || input?.canvas?.background_hex || "#ffffff");
        const out = defaultState(width, height, transparent, bg);
        const version = Number(input?.version || 0);
        if (Array.isArray(input?.layers) && input.layers.length) {
            out.layers = input.layers.map((layer, index) => normalizeLayer(layer, index, version, width, height));
        }
        out.version = 18;
        return out;
    }

    function normalizeLayer(layer, index, version, width, height) {
        const type = ["text", "shape", "image"].includes(layer?.type) ? layer.type : "text";
        const legacyCenterPosition = !layer.coordAnchor && version < 3;
        const rawX = Number(layer.x ?? (legacyCenterPosition ? width / 2 : 0));
        const rawY = Number(layer.y ?? (legacyCenterPosition ? height / 2 : 0));
        const next = createLayer({
            ...layer,
            type,
            id: layer.id || uid(),
            name: layer.name || `${type === "shape" ? "Shape" : type === "image" ? "Pixel" : "Text"} layer ${index + 1}`,
            x: legacyCenterPosition ? rawX - width / 2 : rawX,
            y: legacyCenterPosition ? rawY - height / 2 : rawY,
            coordAnchor: anchorValues.includes(layer.coordAnchor) ? layer.coordAnchor : "center",
            locked: Boolean(layer.locked ?? false),
            opacity: Number(layer.opacity ?? 1),
            rotation: Number(layer.rotation ?? 0),
            scaleX: Number(layer.scaleX ?? 1),
            scaleY: Number(layer.scaleY ?? layer.scaleX ?? 1),
            lockAspect: Boolean(layer.lockAspect ?? true),
            strokeWidth: Number(layer.strokeWidth ?? 0),
            fillTransparent: Boolean(layer.fillTransparent ?? layer.strokeTransparent ?? false),
            shadowEnabled: Boolean(layer.shadowEnabled ?? false),
            shadowOpacity: Number(layer.shadowOpacity ?? 1),
            shadowBlur: Number(layer.shadowBlur ?? 0),
            shadowOffsetX: Number(layer.shadowOffsetX ?? 0),
            shadowOffsetY: Number(layer.shadowOffsetY ?? 0),
            activeFX: type === "text" ? (layer.activeFX || null) : null,
            fxSettings: layer.fxSettings && typeof layer.fxSettings === "object" ? layer.fxSettings : {},
            manualFXEnabled: type === "text" ? Boolean(layer.manualFXEnabled ?? false) : false,
            manualFXName: String(layer.manualFXName || "fx-manual-script.js"),
            manualFXCode: String(layer.manualFXCode || defaultManualFXCode()),
            manualFXSettings: layer.manualFXSettings && typeof layer.manualFXSettings === "object" ? layer.manualFXSettings : {},
            clipToShapeId: layer.clipToShapeId || "",
        });
        if (type === "text") {
            next.fontSize = Number(layer.fontSize ?? 96);
            next.letterSpacing = Number(layer.letterSpacing ?? 0);
            next.lineHeight = Number(layer.lineHeight ?? 1.15);
            next.visible = Boolean(layer.visible ?? true);
        }
        if (type === "shape") {
            next.shapeFillCanvas = Boolean(layer.shapeFillCanvas ?? false);
            next.shapeWidth = Math.max(1, Number(layer.shapeWidth ?? 320));
            next.shapeHeight = Math.max(1, Number(layer.shapeHeight ?? 220));
            next.rectRadiusTL = Number(layer.rectRadiusTL ?? 0);
            next.rectRadiusTR = Number(layer.rectRadiusTR ?? 0);
            next.rectRadiusBR = Number(layer.rectRadiusBR ?? 0);
            next.rectRadiusBL = Number(layer.rectRadiusBL ?? 0);
            next.shapeRoundness = Number(layer.shapeRoundness ?? 0);
            next.polygonSides = clamp(Math.round(Number(layer.polygonSides ?? 5)), 5, 10);
            next.starPoints = clamp(Math.round(Number(layer.starPoints ?? 5)), 4, 96);
            next.starOuterDiameter = Math.max(1, Number(layer.starOuterDiameter ?? 320));
            next.starInnerDiameter = Math.max(1, Number(layer.starInnerDiameter ?? 150));
            next.starRoundness = Number(layer.starRoundness ?? 0);
        }
        if (type === "image") {
            next.imageNaturalWidth = Math.max(1, Number(layer.imageNaturalWidth ?? 1));
            next.imageNaturalHeight = Math.max(1, Number(layer.imageNaturalHeight ?? 1));
            next.imageWidth = Math.max(1, Number(layer.imageWidth ?? next.imageNaturalWidth ?? 320));
            next.imageHeight = Math.max(1, Number(layer.imageHeight ?? next.imageNaturalHeight ?? 320));
            next.imageImportMode = layer.imageImportMode || "original";
        }
        return next;
    }

    function syncToolbarFromState() {
        $("canvasSizeLabel").textContent = `${state.canvas.width} × ${state.canvas.height}`;
        $("transparentBackground").checked = Boolean(state.canvas.transparent_background);
        $("backgroundHex").value = toColorInput(state.canvas.background_hex);
    }

    function currentTool() { return spaceDown ? "hand" : activeTool; }

    function syncToolButtons() {
        const visibleTool = currentTool();
        for (const tool of tools) {
            const id = `tool${tool[0].toUpperCase()}${tool.slice(1)}`;
            $(id)?.classList.toggle("active", visibleTool === tool);
        }
        const cursors = {
            transform: interaction?.type === "rotate" ? "crosshair" : interaction?.type === "scale" ? "nwse-resize" : "move",
            zoom: altDown ? "zoom-out" : "zoom-in",
            hand: interaction?.type === "pan" ? "grabbing" : "grab",
        };
        const cursor = cursors[visibleTool] || "default";
        overlay.style.cursor = cursor;
        stage.style.cursor = cursor;
    }

    function toColorInput(value) {
        const raw = String(value || "#ffffff").trim();
        if (/^#[0-9a-f]{6}$/i.test(raw)) return raw;
        if (/^#[0-9a-f]{3}$/i.test(raw)) return "#" + raw.slice(1).split("").map((ch) => ch + ch).join("");
        return "#ffffff";
    }

    function hexToRgba(value, alpha = 1) {
        const hx = toColorInput(value).slice(1);
        const r = parseInt(hx.slice(0, 2), 16);
        const g = parseInt(hx.slice(2, 4), 16);
        const b = parseInt(hx.slice(4, 6), 16);
        return `rgba(${r},${g},${b},${clamp(Number(alpha ?? 1), 0, 1)})`;
    }

    function escapeHtml(value) {
        return String(value ?? "").replace(/[&<>'"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" }[ch]));
    }

    function syncStateFromToolbar() {
        state.canvas.transparent_background = Boolean($("transparentBackground").checked);
        state.canvas.background_hex = $("backgroundHex").value || "#ffffff";
        state.version = 18;
    }

    function getFont(layer) {
        const style = layer.fontStyle || "normal";
        const weight = layer.fontWeight || "400";
        const size = Math.max(1, Number(layer.fontSize || 96));
        const family = String(layer.fontFamily || "Arial").replace(/"/g, "\\\"");
        return `${style} ${weight} ${size}px "${family}"`;
    }

    function textLines(layer) { return String(layer.text || "").split(/\r?\n/); }

    function measureLayer(layer) {
        if (layer.type === "shape") return measureShapeLayer(layer);
        if (layer.type === "image") return measureImageLayer(layer);
        ctx.save();
        ctx.font = getFont(layer);
        const lines = textLines(layer);
        let width = 0;
        for (const line of lines) {
            let lineWidth = ctx.measureText(line).width;
            if (layer.letterSpacing && line.length > 1) lineWidth += (line.length - 1) * Number(layer.letterSpacing || 0);
            width = Math.max(width, lineWidth);
        }
        const lineHeightPx = Math.max(1, Number(layer.fontSize || 96) * Number(layer.lineHeight || 1.15));
        const height = Math.max(lineHeightPx, lines.length * lineHeightPx);
        ctx.restore();
        const baseMetrics = { width: Math.max(1, width), height, lineHeightPx };
        const module = activeFXModuleForLayer(layer);
        if (module?.measure) {
            try {
                const measured = module.measure(layer, baseMetrics, layer.manualFXEnabled ? (layer.manualFXSettings || {}) : (layer.fxSettings || {}), {
                    measureText: (text) => {
                        ctx.save();
                        ctx.font = getFont(layer);
                        const value = ctx.measureText(String(text || "")).width;
                        ctx.restore();
                        return value;
                    },
                });
                if (measured && Number.isFinite(measured.width) && Number.isFinite(measured.height)) {
                    return {
                        width: Math.max(1, Number(measured.width)),
                        height: Math.max(1, Number(measured.height)),
                        lineHeightPx: Number(measured.lineHeightPx || baseMetrics.lineHeightPx),
                    };
                }
            } catch (error) {
                console.warn("[TextMakerPro] FX measure failed:", error);
            }
        }
        return baseMetrics;
    }

    function measureShapeLayer(layer) {
        if (layer.shapeFillCanvas) {
            const width = Math.max(1, Number(state.canvas.width || 1024));
            const height = Math.max(1, Number(state.canvas.height || 1024));
            return { width, height, lineHeightPx: height };
        }
        if (layer.shapeKind === "star") {
            const d = Math.max(1, Number(layer.starOuterDiameter || 320));
            return { width: d, height: d, lineHeightPx: d };
        }
        const width = Math.max(1, Number(layer.shapeWidth || 320));
        const height = Math.max(1, Number(layer.shapeHeight || 220));
        return { width, height, lineHeightPx: height };
    }

    function measureImageLayer(layer) {
        const width = Math.max(1, Number(layer.imageWidth || layer.imageNaturalWidth || 1));
        const height = Math.max(1, Number(layer.imageHeight || layer.imageNaturalHeight || 1));
        return { width, height, lineHeightPx: height };
    }

    function drawTextWithLetterSpacing(context, text, x, y, letterSpacing, mode = "fill") {
        if (!letterSpacing) {
            if (mode === "stroke") context.strokeText(text, x, y);
            else context.fillText(text, x, y);
            return;
        }
        const chars = [...text];
        if (!chars.length) return;
        const originalAlign = context.textAlign;
        const total = chars.reduce((sum, ch) => sum + context.measureText(ch).width, 0) + (chars.length - 1) * letterSpacing;
        let cursor = x;
        if (context.textAlign === "center") cursor = x - total / 2;
        else if (context.textAlign === "right") cursor = x - total;
        context.textAlign = "left";
        for (const ch of chars) {
            if (mode === "stroke") context.strokeText(ch, cursor, y);
            else context.fillText(ch, cursor, y);
            cursor += context.measureText(ch).width + letterSpacing;
        }
        context.textAlign = originalAlign;
    }

    function anchorLocal(metrics, anchor) {
        const w = metrics.width / 2;
        const h = metrics.height / 2;
        switch (anchor) {
            case "top_left": return { x: -w, y: -h };
            case "top_center": return { x: 0, y: -h };
            case "top_right": return { x: w, y: -h };
            case "bottom_left": return { x: -w, y: h };
            case "bottom_center": return { x: 0, y: h };
            case "bottom_right": return { x: w, y: h };
            case "center":
            default: return { x: 0, y: 0 };
        }
    }

    function referencePoint(anchor) {
        const w = Number(state.canvas.width || 1024);
        const h = Number(state.canvas.height || 1024);
        switch (anchor) {
            case "top_left": return { x: 0, y: 0 };
            case "top_center": return { x: w / 2, y: 0 };
            case "top_right": return { x: w, y: 0 };
            case "bottom_left": return { x: 0, y: h };
            case "bottom_center": return { x: w / 2, y: h };
            case "bottom_right": return { x: w, y: h };
            case "center":
            default: return { x: w / 2, y: h / 2 };
        }
    }

    function rotateScaleVec(layer, x, y) {
        const sx = Math.max(.001, Number(layer.scaleX || 1));
        const sy = Math.max(.001, Number(layer.scaleY || 1));
        const rad = Number(layer.rotation || 0) * Math.PI / 180;
        const c = Math.cos(rad);
        const s = Math.sin(rad);
        const px = x * sx;
        const py = y * sy;
        return { x: px * c - py * s, y: px * s + py * c };
    }

    function rotateOnlyVec(deg, x, y) {
        const rad = Number(deg || 0) * Math.PI / 180;
        const c = Math.cos(rad);
        const s = Math.sin(rad);
        return { x: x * c - y * s, y: x * s + y * c };
    }

    function layerCenter(layer, metrics = null) {
        const m = metrics || measureLayer(layer);
        const anchor = anchorValues.includes(layer.coordAnchor) ? layer.coordAnchor : "center";
        const ref = referencePoint(anchor);
        const localAnchor = anchorLocal(m, anchor);
        const shiftedAnchor = rotateScaleVec(layer, localAnchor.x, localAnchor.y);
        return { x: ref.x + Number(layer.x || 0) - shiftedAnchor.x, y: ref.y + Number(layer.y || 0) - shiftedAnchor.y };
    }

    function localToCanvas(layer, local, metrics = null) {
        const m = metrics || measureLayer(layer);
        const center = layerCenter(layer, m);
        const vec = rotateScaleVec(layer, local.x, local.y);
        return { x: center.x + vec.x, y: center.y + vec.y };
    }

    function selectionLocalCorners(metrics) {
        const w = metrics.width / 2;
        const h = metrics.height / 2;
        return { tl: { x: -w, y: -h }, tr: { x: w, y: -h }, br: { x: w, y: h }, bl: { x: -w, y: h } };
    }

    function selectionCanvasCorners(layer, metrics = null) {
        const m = metrics || measureLayer(layer);
        const locals = selectionLocalCorners(m);
        const out = {};
        for (const [key, local] of Object.entries(locals)) out[key] = localToCanvas(layer, local, m);
        return out;
    }

    function setupLayerContext(context, layer) {
        context.globalAlpha = clamp(Number(layer.opacity ?? 1), 0, 1);
        context.globalCompositeOperation = layer.blend || "source-over";
        context.fillStyle = layer.fillTransparent ? "rgba(0,0,0,0)" : (layer.color || "#ffffff");
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = Number(layer.strokeWidth || 0);
        context.lineJoin = "round";
        context.lineCap = "round";
        context.miterLimit = 2;
        context.shadowColor = "transparent";
        context.shadowBlur = 0;
        context.shadowOffsetX = 0;
        context.shadowOffsetY = 0;
        context.filter = "none";
    }

    function drawLayerShadow(context, layer, drawGeometry) {
        if (!layer.shadowEnabled) return;
        const hasFill = !layer.fillTransparent;
        const hasStroke = Number(layer.strokeWidth || 0) > 0;
        if (!hasFill && !hasStroke) return;
        context.save();
        context.globalAlpha = clamp(Number(layer.opacity ?? 1), 0, 1) * clamp(Number(layer.shadowOpacity ?? 1), 0, 1);
        context.fillStyle = layer.shadowColor || "#000000";
        context.strokeStyle = layer.shadowColor || "#000000";
        context.lineWidth = Number(layer.strokeWidth || 0);
        context.shadowColor = "transparent";
        context.shadowBlur = 0;
        context.shadowOffsetX = 0;
        context.shadowOffsetY = 0;
        const blur = Math.max(0, Number(layer.shadowBlur || 0));
        try { context.filter = blur > 0 ? `blur(${blur}px)` : "none"; } catch {}
        context.translate(Number(layer.shadowOffsetX || 0), Number(layer.shadowOffsetY || 0));
        drawGeometry(true);
        context.restore();
    }

    function drawLayer(context, layer, options = {}) {
        if (!options.ignoreVisibility && !layer.visible) return;
        const metrics = measureLayer(layer);
        const center = layerCenter(layer, metrics);
        context.save();
        context.translate(center.x, center.y);
        context.rotate(Number(layer.rotation || 0) * Math.PI / 180);
        context.scale(Math.max(.001, Number(layer.scaleX || 1)), Math.max(.001, Number(layer.scaleY || 1)));
        setupLayerContext(context, layer);
        if (layer.type === "shape") drawShapeLayer(context, layer, metrics);
        else if (layer.type === "image") drawImageLayer(context, layer, metrics);
        else drawTextLayer(context, layer, metrics);
        context.restore();
    }

    function shapeLayerById(id) {
        if (!id) return null;
        const shape = state.layers.find((item) => item.id === id && item.type === "shape");
        return shape || null;
    }

    function applyShapeClip(context, shape) {
        const matrix = context.getTransform ? context.getTransform() : null;
        const metrics = measureLayer(shape);
        const center = layerCenter(shape, metrics);
        context.translate(center.x, center.y);
        context.rotate(Number(shape.rotation || 0) * Math.PI / 180);
        context.scale(Math.max(.001, Number(shape.scaleX || 1)), Math.max(.001, Number(shape.scaleY || 1)));
        buildShapePath(context, shape, metrics);
        context.clip();
        if (matrix && context.setTransform) context.setTransform(matrix);
    }

    function makeScratchCanvas(width = canvas.width, height = canvas.height) {
        const c = document.createElement("canvas");
        c.width = Math.max(1, Math.round(width));
        c.height = Math.max(1, Math.round(height));
        return c;
    }

    function drawMaskLayer(context, maskLayer) {
        if (!maskLayer || !isMaskCandidate(maskLayer)) return;
        const metrics = measureLayer(maskLayer);
        const center = layerCenter(maskLayer, metrics);
        const maskClone = { ...maskLayer, visible: true, opacity: 1, color: "#ffffff", strokeColor: "#ffffff", shadowEnabled: false, blend: "source-over" };
        context.save();
        context.translate(center.x, center.y);
        context.rotate(Number(maskClone.rotation || 0) * Math.PI / 180);
        context.scale(Math.max(.001, Number(maskClone.scaleX || 1)), Math.max(.001, Number(maskClone.scaleY || 1)));
        setupLayerContext(context, maskClone);
        context.globalAlpha = 1;
        context.globalCompositeOperation = "source-over";
        context.fillStyle = maskClone.fillTransparent ? "rgba(0,0,0,0)" : "#ffffff";
        context.strokeStyle = "#ffffff";
        if (maskClone.type === "shape") {
            buildShapePath(context, maskClone, metrics);
            if (!maskClone.fillTransparent) context.fill();
            if (Number(maskClone.strokeWidth || 0) > 0) context.stroke();
        } else {
            drawTextGeometry(context, maskClone, metrics);
        }
        context.restore();
    }

    function drawLayerClippedToAlphaMask(context, layer, maskLayer) {
        const layerCanvas = makeScratchCanvas();
        const layerCtx = layerCanvas.getContext("2d");
        const maskCanvas = makeScratchCanvas();
        const maskCtx = maskCanvas.getContext("2d");
        if (!layerCtx || !maskCtx) return;
        drawLayer(layerCtx, layer);
        drawMaskLayer(maskCtx, maskLayer);
        layerCtx.save();
        layerCtx.globalCompositeOperation = "destination-in";
        layerCtx.drawImage(maskCanvas, 0, 0);
        layerCtx.restore();
        context.save();
        context.globalCompositeOperation = layer.blend || "source-over";
        context.drawImage(layerCanvas, 0, 0);
        context.restore();
    }

    function drawLayerWithOptionalClip(context, layer) {
        const mask = layer.clipToShapeId && layer.clipToShapeId !== layer.id ? maskLayerById(layer.clipToShapeId) : null;
        if (!mask) {
            drawLayer(context, layer);
            return;
        }
        if (mask.type === "shape") {
            context.save();
            applyShapeClip(context, mask);
            drawLayer(context, layer);
            context.restore();
            return;
        }
        drawLayerClippedToAlphaMask(context, layer, mask);
    }

    function drawTextGeometry(context, layer, metrics) {
        const lines = textLines(layer);
        const lineHeight = metrics.lineHeightPx;
        const top = -metrics.height / 2;
        context.font = getFont(layer);
        context.textBaseline = "alphabetic";
        context.textAlign = layer.align || "center";

        const drawStandard = () => {
            for (let i = 0; i < lines.length; i++) {
                const y = top + i * lineHeight + Number(layer.fontSize || 96);
                const x = layer.align === "left" ? -metrics.width / 2 : layer.align === "right" ? metrics.width / 2 : 0;
                if (Number(layer.strokeWidth || 0) > 0) {
                    drawTextWithLetterSpacing(context, lines[i], x, y, Number(layer.letterSpacing || 0), "stroke");
                }
                if (!layer.fillTransparent) {
                    drawTextWithLetterSpacing(context, lines[i], x, y, Number(layer.letterSpacing || 0), "fill");
                }
            }
        };

        const module = activeFXModuleForLayer(layer);
        if (module?.apply) {
            try {
                module.apply(context, layer, layer.manualFXEnabled ? (layer.manualFXSettings || {}) : (layer.fxSettings || {}), { metrics, lines, drawTextWithLetterSpacing, textLines, clamp, getFont });
                return;
            } catch (error) {
                console.warn("[TextMakerPro] FX render failed:", error);
            }
        }
        drawStandard();
    }

    function drawTextLayer(context, layer, metrics) {
        const drawGeometry = () => drawTextGeometry(context, layer, metrics);
        drawLayerShadow(context, layer, drawGeometry);
        drawGeometry();
    }

    function drawShapeLayer(context, layer, metrics) {
        const drawGeometry = () => {
            buildShapePath(context, layer, metrics);
            if (!layer.fillTransparent) context.fill();
            if (Number(layer.strokeWidth || 0) > 0) context.stroke();
        };
        drawLayerShadow(context, layer, drawGeometry);
        drawGeometry();
    }

    function getCachedImage(src) {
        if (!src) return null;
        const cached = imageCache.get(src);
        if (cached?.loaded) return cached.img;
        if (cached) return null;
        const img = new Image();
        const entry = { img, loaded: false };
        img.onload = () => { entry.loaded = true; renderCanvas(); renderOverlay(); };
        img.onerror = () => { imageCache.delete(src); };
        imageCache.set(src, entry);
        img.src = src;
        return null;
    }

    function drawImageLayer(context, layer, metrics) {
        const img = getCachedImage(layer.imageDataUrl);
        if (!img) return;
        context.drawImage(img, -metrics.width / 2, -metrics.height / 2, metrics.width, metrics.height);
    }

    function buildShapePath(context, layer, metrics) {
        const kind = layer.shapeKind || "ellipse";
        const w = metrics.width;
        const h = metrics.height;
        context.beginPath();
        if (layer.shapeFillCanvas) {
            context.rect(-w / 2, -h / 2, w, h);
            return;
        }
        if (kind === "ellipse") {
            context.ellipse(0, 0, w / 2, h / 2, 0, 0, Math.PI * 2);
            return;
        }
        if (kind === "rect") {
            roundedRectPath(context, -w / 2, -h / 2, w, h, Number(layer.rectRadiusTL || 0), Number(layer.rectRadiusTR || 0), Number(layer.rectRadiusBR || 0), Number(layer.rectRadiusBL || 0));
            return;
        }
        if (kind === "triangle") {
            roundedPathFromPoints(context, polygonPoints(3, Math.min(w, h) / 2, -Math.PI / 2), Number(layer.shapeRoundness || 0));
            return;
        }
        if (kind === "polygon") {
            roundedPathFromPoints(context, polygonPoints(clamp(Math.round(Number(layer.polygonSides || 5)), 5, 10), Math.min(w, h) / 2, -Math.PI / 2), Number(layer.shapeRoundness || 0));
            return;
        }
        if (kind === "star") {
            roundedPathFromPoints(context, starPoints(clamp(Math.round(Number(layer.starPoints || 5)), 4, 96), Number(layer.starOuterDiameter || 320) / 2, Number(layer.starInnerDiameter || 150) / 2), Number(layer.starRoundness || 0));
            return;
        }
        context.rect(-w / 2, -h / 2, w, h);
    }

    function roundedRectPath(context, x, y, w, h, tl, tr, br, bl) {
        tl = clamp(tl, 0, Math.min(w, h) / 2); tr = clamp(tr, 0, Math.min(w, h) / 2); br = clamp(br, 0, Math.min(w, h) / 2); bl = clamp(bl, 0, Math.min(w, h) / 2);
        context.moveTo(x + tl, y);
        context.lineTo(x + w - tr, y);
        context.quadraticCurveTo(x + w, y, x + w, y + tr);
        context.lineTo(x + w, y + h - br);
        context.quadraticCurveTo(x + w, y + h, x + w - br, y + h);
        context.lineTo(x + bl, y + h);
        context.quadraticCurveTo(x, y + h, x, y + h - bl);
        context.lineTo(x, y + tl);
        context.quadraticCurveTo(x, y, x + tl, y);
        context.closePath();
    }

    function polygonPoints(sides, radius, startAngle = -Math.PI / 2) {
        const pts = [];
        for (let i = 0; i < sides; i++) {
            const a = startAngle + i * Math.PI * 2 / sides;
            pts.push({ x: Math.cos(a) * radius, y: Math.sin(a) * radius });
        }
        return pts;
    }

    function starPoints(points, outer, inner) {
        const pts = [];
        const total = Math.max(8, points * 2);
        for (let i = 0; i < total; i++) {
            const radius = i % 2 === 0 ? outer : inner;
            const a = -Math.PI / 2 + i * Math.PI * 2 / total;
            pts.push({ x: Math.cos(a) * radius, y: Math.sin(a) * radius });
        }
        return pts;
    }

    function roundedPathFromPoints(context, points, radius = 0) {
        if (!points.length) return;
        const r = Math.max(0, Number(radius || 0));
        if (r <= 0.001) {
            context.moveTo(points[0].x, points[0].y);
            for (let i = 1; i < points.length; i++) context.lineTo(points[i].x, points[i].y);
            context.closePath();
            return;
        }
        const n = points.length;
        for (let i = 0; i < n; i++) {
            const prev = points[(i - 1 + n) % n];
            const p = points[i];
            const next = points[(i + 1) % n];
            const v1 = normalizeVec(prev.x - p.x, prev.y - p.y);
            const v2 = normalizeVec(next.x - p.x, next.y - p.y);
            const d1 = Math.hypot(prev.x - p.x, prev.y - p.y);
            const d2 = Math.hypot(next.x - p.x, next.y - p.y);
            const d = Math.min(r, d1 / 2, d2 / 2);
            const start = { x: p.x + v1.x * d, y: p.y + v1.y * d };
            const end = { x: p.x + v2.x * d, y: p.y + v2.y * d };
            if (i === 0) context.moveTo(start.x, start.y);
            else context.lineTo(start.x, start.y);
            context.quadraticCurveTo(p.x, p.y, end.x, end.y);
        }
        context.closePath();
    }

    function normalizeVec(x, y) {
        const len = Math.max(1e-6, Math.hypot(x, y));
        return { x: x / len, y: y / len };
    }

    function applyZoomCss() {
        const z = clamp(Number(zoom || 1), .05, 8);
        zoom = z;
        const displayW = Math.max(1, state.canvas.width * z);
        const displayH = Math.max(1, state.canvas.height * z);
        canvasStack.style.width = `${displayW}px`;
        canvasStack.style.height = `${displayH}px`;
        const dpr = Math.max(1, window.devicePixelRatio || 1);
        overlay.width = Math.max(1, Math.round(displayW * dpr));
        overlay.height = Math.max(1, Math.round(displayH * dpr));
        overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        $("zoomReadout").textContent = `${Math.round(z * 100)}%`;
    }

    function setZoom(value, centerPoint = null) {
        const before = canvasStack.getBoundingClientRect();
        const oldZoom = zoom;
        zoom = clamp(value, .05, 8);
        applyZoomCss();
        if (centerPoint && before.width > 0 && before.height > 0) {
            const after = canvasStack.getBoundingClientRect();
            stage.scrollLeft += ((centerPoint.x - before.left) / Math.max(oldZoom, .0001)) * zoom - (centerPoint.x - after.left);
            stage.scrollTop += ((centerPoint.y - before.top) / Math.max(oldZoom, .0001)) * zoom - (centerPoint.y - after.top);
        }
        renderOverlay();
        syncToolButtons();
    }

    function zoomAtEvent(event, direction = 1) {
        event.preventDefault();
        const factor = direction < 0 ? 1 / 1.18 : 1.18;
        setZoom(zoom * factor, { x: event.clientX, y: event.clientY });
    }

    function fitZoom() {
        syncStateFromToolbar();
        const availableW = Math.max(120, stage.clientWidth - 90);
        const availableH = Math.max(120, stage.clientHeight - 90);
        const nextZoom = Math.min(availableW / state.canvas.width, availableH / state.canvas.height, 1);
        setZoom(nextZoom);
    }

    function renderCanvas({ includeBackground = true } = {}) {
        syncStateFromToolbar();
        canvas.width = state.canvas.width;
        canvas.height = state.canvas.height;
        applyZoomCss();
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (includeBackground && !state.canvas.transparent_background) {
            ctx.fillStyle = state.canvas.background_hex || "#ffffff";
            ctx.fillRect(0, 0, canvas.width, canvas.height);
        }
        for (const layer of state.layers) {
            if (layerCanRender(layer)) drawLayerWithOptionalClip(ctx, layer);
        }
    }

    function drawSelectionBox(layer, options = {}) {
        const metrics = measureLayer(layer);
        const corners = selectionCanvasCorners(layer, metrics);
        const p = (pt) => ({ x: pt.x * zoom, y: pt.y * zoom });
        const tl = p(corners.tl), tr = p(corners.tr), br = p(corners.br), bl = p(corners.bl);
        overlayCtx.save();
        overlayCtx.globalAlpha = options.dim ? .55 : 1;
        overlayCtx.strokeStyle = options.color || "#72a7ff";
        overlayCtx.lineWidth = options.lineWidth || 2;
        overlayCtx.setLineDash(options.dash || [8, 6]);
        overlayCtx.beginPath();
        overlayCtx.moveTo(tl.x, tl.y); overlayCtx.lineTo(tr.x, tr.y); overlayCtx.lineTo(br.x, br.y); overlayCtx.lineTo(bl.x, bl.y); overlayCtx.closePath(); overlayCtx.stroke();
        overlayCtx.restore();
        return { metrics, tl, tr, br, bl };
    }

    function drawRotationHandle(center, topY) {
        const rot = { x: center.x * zoom, y: topY * zoom - 34 };
        const top = { x: center.x * zoom, y: topY * zoom };
        overlayCtx.beginPath(); overlayCtx.moveTo(top.x, top.y); overlayCtx.lineTo(rot.x, rot.y); overlayCtx.stroke();
        overlayCtx.fillStyle = "#72a7ff"; overlayCtx.beginPath(); overlayCtx.arc(rot.x, rot.y, 8, 0, Math.PI * 2); overlayCtx.fill();
        return rot;
    }

    function renderOverlay() {
        const displayW = Math.max(1, state.canvas.width * zoom);
        const displayH = Math.max(1, state.canvas.height * zoom);
        overlayCtx.clearRect(0, 0, displayW, displayH);
        normalizeSelection();
        const selected = selectedLayerArray();
        if (!selected.length) return;
        overlayCtx.save();
        for (const layer of selected) {
            drawSelectionBox(layer, { dim: layer.id !== activeLayerId, color: layer.id === activeLayerId ? "#72a7ff" : "#8fb7ff", lineWidth: layer.id === activeLayerId ? 2 : 1.5 });
        }

        if (selected.length > 1) {
            const bounds = groupBoundsForIds(selected.map((layer) => layer.id));
            if (bounds) {
                overlayCtx.strokeStyle = "#72a7ff";
                overlayCtx.lineWidth = 2;
                overlayCtx.setLineDash([10, 5]);
                overlayCtx.strokeRect(bounds.minX * zoom, bounds.minY * zoom, (bounds.maxX - bounds.minX) * zoom, (bounds.maxY - bounds.minY) * zoom);
                overlayCtx.setLineDash([]);
                drawRotationHandle({ x: (bounds.minX + bounds.maxX) / 2, y: (bounds.minY + bounds.maxY) / 2 }, bounds.minY);
            }
            overlayCtx.restore();
            return;
        }

        const layer = selected[0];
        const box = drawSelectionBox(layer, { color: "#72a7ff" });
        const topCenter = localToCanvas(layer, { x: 0, y: -box.metrics.height / 2 }, box.metrics);
        const up = rotateOnlyVec(layer.rotation, 0, -1);
        const rot = { x: topCenter.x * zoom + up.x * 34, y: topCenter.y * zoom + up.y * 34 };
        overlayCtx.strokeStyle = "#72a7ff";
        overlayCtx.lineWidth = 2;
        overlayCtx.beginPath(); overlayCtx.moveTo(topCenter.x * zoom, topCenter.y * zoom); overlayCtx.lineTo(rot.x, rot.y); overlayCtx.stroke();
        overlayCtx.fillStyle = "#72a7ff"; overlayCtx.beginPath(); overlayCtx.arc(rot.x, rot.y, 8, 0, Math.PI * 2); overlayCtx.fill();
        for (const handle of [box.tl, box.tr, box.br, box.bl]) {
            overlayCtx.fillStyle = "#111318"; overlayCtx.strokeStyle = "#72a7ff"; overlayCtx.lineWidth = 2;
            overlayCtx.fillRect(handle.x - 6, handle.y - 6, 12, 12); overlayCtx.strokeRect(handle.x - 6, handle.y - 6, 12, 12);
        }
        overlayCtx.restore();
    }

    function layerSummary(layer) {
        if (layer.type === "shape") return `${shapeKindLabel(layer.shapeKind)} · ${Math.round(measureShapeLayer(layer).width)}×${Math.round(measureShapeLayer(layer).height)}`;
        if (layer.type === "image") return layer.imageDataUrl ? `${Math.round(layer.imageWidth || 0)}×${Math.round(layer.imageHeight || 0)} px` : "No image loaded";
        return firstLine(layer.text) || "Empty text";
    }

    function renderLayers() {
        normalizeSelection();
        layerList.innerHTML = "";
        if (!state.layers.length) {
            layerList.innerHTML = `<div class="empty">No layer yet</div>`;
            return;
        }
        [...state.layers].reverse().forEach((layer) => {
            const item = document.createElement("div");
            const mask = layer.clipToShapeId ? maskLayerById(layer.clipToShapeId) : null;
            const clipped = Boolean(mask);
            const selected = selectedLayerIds.has(layer.id);
            item.className = `layer-item ${layer.id === activeLayerId ? "active" : ""} ${selected ? "selected" : ""} ${clipped ? "clipped" : ""} ${soloLayerId === layer.id ? "solo" : ""} ${layer.locked ? "locked" : ""}`;
            item.draggable = !layer.locked;
            item.dataset.layerId = layer.id;
            item.innerHTML = `
                <button class="layer-visibility" title="Toggle visibility">${layer.visible ? "👁" : "—"}</button>
                <button class="layer-solo" title="Solo / mute other layers">${soloLayerId === layer.id ? "●" : "S"}</button>
                <button class="layer-lock" title="Lock / unlock layer">${layer.locked ? "🔒" : "🔓"}</button>
                <div><div class="layer-name"></div><div class="layer-meta"></div></div>
                <button class="icon layer-visible-check" title="Toggle visibility">${layer.visible ? "✓" : "×"}</button>`;
            item.querySelector(".layer-name").textContent = `${clipped ? "↳ " : ""}${layer.name || `${layer.type || "Text"} layer`}`;
            item.querySelector(".layer-meta").textContent = `${clipped ? `${layerSummary(layer)} · clipped to ${mask?.name || "mask"}` : layerSummary(layer)}${layer.locked ? " · locked" : ""}`;
            item.addEventListener("click", (event) => setActiveLayer(layer.id, { additive: event.shiftKey }));
            item.addEventListener("dragstart", (event) => {
                if (layer.locked) { event.preventDefault(); return; }
                draggedLayerId = layer.id;
                event.dataTransfer.effectAllowed = "move";
                event.dataTransfer.setData("text/plain", layer.id);
                item.classList.add("dragging");
            });
            item.addEventListener("dragend", () => {
                draggedLayerId = null;
                layerList.querySelectorAll(".drag-over-before,.drag-over-after,.drag-mask-target,.dragging").forEach((el) => {
                    el.classList.remove("drag-over-before", "drag-over-after", "drag-mask-target", "dragging");
                });
            });
            item.addEventListener("dragover", (event) => {
                if (!draggedLayerId || draggedLayerId === layer.id) return;
                event.preventDefault();
                const action = layerDropAction(item, layer, event);
                layerList.querySelectorAll(".drag-over-before,.drag-over-after,.drag-mask-target").forEach((el) => {
                    if (el !== item) el.classList.remove("drag-over-before", "drag-over-after", "drag-mask-target");
                });
                item.classList.toggle("drag-mask-target", action === "mask");
                item.classList.toggle("drag-over-before", action === "before");
                item.classList.toggle("drag-over-after", action === "after");
            });
            item.addEventListener("dragleave", () => {
                item.classList.remove("drag-over-before", "drag-over-after", "drag-mask-target");
            });
            item.addEventListener("drop", (event) => {
                if (!draggedLayerId || draggedLayerId === layer.id) return;
                event.preventDefault();
                const action = layerDropAction(item, layer, event);
                applyLayerDrop(draggedLayerId, layer.id, action);
            });
            const toggleVisibility = (event) => {
                event.stopPropagation();
                pushHistory();
                layer.visible = !layer.visible;
                renderAll({ refreshProperties: true });
            };
            item.querySelector(".layer-visibility").addEventListener("click", toggleVisibility);
            item.querySelector(".layer-visible-check").addEventListener("click", toggleVisibility);
            item.querySelector(".layer-solo").addEventListener("click", (event) => {
                event.stopPropagation();
                soloLayerId = soloLayerId === layer.id ? null : layer.id;
                renderAll({ refreshProperties: true });
            });
            item.querySelector(".layer-lock").addEventListener("click", (event) => {
                event.stopPropagation();
                pushHistory();
                layer.locked = !layer.locked;
                renderAll({ refreshProperties: true });
            });
            layerList.appendChild(item);
        });
    }

    function layerDropAction(item, targetLayer, event) {
        const rect = item.getBoundingClientRect();
        const y = (event.clientY - rect.top) / Math.max(1, rect.height);
        if (isMaskCandidate(targetLayer) && y > 0.28 && y < 0.72) return "mask";
        return y < 0.5 ? "before" : "after";
    }

    function applyLayerDrop(sourceId, targetId, action) {
        const sourceIndex = state.layers.findIndex((layer) => layer.id === sourceId);
        const targetIndex = state.layers.findIndex((layer) => layer.id === targetId);
        if (sourceIndex < 0 || targetIndex < 0 || sourceIndex === targetIndex) return;
        pushHistory();
        const source = state.layers[sourceIndex];
        const target = state.layers[targetIndex];
        if (source.locked) return;
        source.clipToShapeId = "";
        const [layer] = state.layers.splice(sourceIndex, 1);
        let nextTargetIndex = state.layers.findIndex((item) => item.id === targetId);
        if (action === "mask" && isMaskCandidate(target)) {
            layer.clipToShapeId = target.id;
            state.layers.splice(nextTargetIndex + 1, 0, layer);
        } else {
            const insertIndex = action === "before" ? nextTargetIndex + 1 : nextTargetIndex;
            state.layers.splice(clamp(insertIndex, 0, state.layers.length), 0, layer);
        }
        setSingleSelection(layer.id);
        lastPropertyLayerId = null;
        renderAll({ refreshProperties: true });
        syncFXPanelForActiveLayer();
    }

    function firstLine(text) { return String(text || "").split(/\r?\n/)[0].slice(0, 48); }
    function shapeKindLabel(kind) {
        return ({ ellipse: "Circle / oval", rect: "Rectangle", triangle: "Triangle", polygon: "Regular polygon", star: "Star" }[kind] || "Shape");
    }

    function renderProperties(force = false) {
        const layer = activeLayer();
        if (!layer) {
            propertyPanel.innerHTML = "<div class='empty'>Select or create a layer.</div>";
            lastPropertyLayerId = null;
            return;
        }
        if (!force && lastPropertyLayerId === layer.id && propertyPanel.querySelector("[data-field]")) return;
        lastPropertyLayerId = layer.id;
        const anchorOptions = anchorValues.map((value) => `<option value="${value}">${anchorLabels[value]}</option>`).join("");
        propertyPanel.innerHTML = (layer.locked ? `<div class="field-row"><p class="hint">🔒 Layer is locked. Unlock it in the Layers panel to edit or transform it.</p></div>` : "") + commonPropertiesHtml(layer, anchorOptions) + typeSpecificPropertiesHtml(layer) + shadowPropertiesHtml();
        propertyPanel.querySelectorAll("[data-field]").forEach((input) => {
            const field = input.dataset.field;
            if (input.type === "checkbox") input.checked = Boolean(layer[field]);
            else input.value = layer[field] ?? "";
            if (layer.locked && !["name", "visible"].includes(field)) input.disabled = true;
            input.addEventListener("input", () => { if (layer.locked && !["name", "visible"].includes(field)) return; updateLayerFromInput(layer, input, field); });
        });
        const loadInput = $("imageFileInput");
        const loadButton = $("loadImageButton");
        if (loadInput && loadButton) {
            if (layer.locked) loadButton.disabled = true;
            loadButton.addEventListener("click", () => { if (!layer.locked) loadInput.click(); });
            loadInput.addEventListener("change", () => handleImageFile(layer, loadInput.files?.[0]));
        }
    }

    function commonPropertiesHtml(layer, anchorOptions) {
        return `
            <div class="field-row">
                <label>Name<input data-field="name" type="text"></label>
                <label>Position anchor<select data-field="coordAnchor">${anchorOptions}</select></label>
            </div>
            <div class="field-grid three">
                <label>X<input data-field="x" type="number" step="1"></label>
                <label>Y<input data-field="y" type="number" step="1"></label>
                <label>Rotation<input data-field="rotation" type="number" step="0.1"></label>
            </div>
            <div class="field-grid three">
                <label>Scale X<input data-field="scaleX" type="number" min="0.01" step="0.01"></label>
                <label>Scale Y<input data-field="scaleY" type="number" min="0.01" step="0.01"></label>
                <label>Opacity<input data-field="opacity" type="number" min="0" max="1" step="0.01"></label>
            </div>
            <div class="field-row"><label class="inline"><input data-field="lockAspect" type="checkbox"> Lock scale ratio</label></div>
            <div class="field-grid">
                <label>Blend<select data-field="blend"><option value="source-over">Normal</option><option value="multiply">Multiply</option><option value="screen">Screen</option><option value="overlay">Overlay</option><option value="darken">Darken</option><option value="lighten">Lighten</option><option value="difference">Difference</option><option value="lighter">Add</option></select></label>
                <label class="inline" style="align-self:end"><input data-field="visible" type="checkbox"> Visible</label>
            </div>
            <div class="field-row"><label>Clipping mask<select data-field="clipToShapeId">${shapeClipOptionsHtml(layer)}</select></label></div>`;
    }

    function shapeClipOptionsHtml(layer) {
        const options = ['<option value="">None</option>'];
        for (const mask of state.layers) {
            if (!isMaskCandidate(mask) || mask.id === layer.id) continue;
            const selected = layer.clipToShapeId === mask.id ? " selected" : "";
            const prefix = mask.type === "text" ? "Text mask" : "Shape mask";
            options.push(`<option value="${escapeHtml(mask.id)}"${selected}>${prefix} — ${escapeHtml(mask.name || "Layer")}</option>`);
        }
        return options.join("");
    }

    function appearanceHtml({ includeFill = true, includeStroke = true } = {}) {
        if (!includeFill && !includeStroke) return "";
        return `<div class="field-grid three">
            ${includeFill ? `<label>Fill<input data-field="color" type="color"></label>` : `<span></span>`}
            ${includeStroke ? `<label>Stroke<input data-field="strokeColor" type="color"></label><label>Stroke px<input data-field="strokeWidth" type="number" min="0" max="100" step="1"></label>` : `<span></span><span></span>`}
        </div>${includeFill ? `<div class="field-row"><label class="inline"><input data-field="fillTransparent" type="checkbox"> Fill transparent</label></div>` : ""}`;
    }

    function typeSpecificPropertiesHtml(layer) {
        if (layer.type === "shape") return shapePropertiesHtml(layer);
        if (layer.type === "image") return imagePropertiesHtml(layer);
        return textPropertiesHtml(layer);
    }

    function textPropertiesHtml(layer) {
        return `
            <div class="field-row"><label>Text<textarea data-field="text"></textarea></label></div>
            <div class="field-grid">
                <label>Font family<select data-field="fontFamily">${fontOptionsHtml(layer.fontFamily)}</select></label>
                <label>Size<input data-field="fontSize" type="number" min="1" max="1000" step="1"></label>
            </div>
            <div class="field-grid">
                <label>Weight<select data-field="fontWeight"><option value="300">Light</option><option value="400">Regular</option><option value="600">Semi-bold</option><option value="700">Bold</option><option value="900">Black</option></select></label>
                <label>Style<select data-field="fontStyle"><option value="normal">Normal</option><option value="italic">Italic</option></select></label>
            </div>
            ${appearanceHtml()}
            <div class="field-grid">
                <label>Align<select data-field="align"><option value="left">Left</option><option value="center">Center</option><option value="right">Right</option></select></label>
                <label>Letter spacing<input data-field="letterSpacing" type="number" step="0.1"></label>
            </div>
            <div class="field-grid"><label>Line height<input data-field="lineHeight" type="number" min="0.2" max="5" step="0.05"></label><span></span></div>`;
    }

    function shapePropertiesHtml(layer) {
        const kind = layer.shapeKind || "ellipse";
        let params = `
            <div class="field-grid"><label>Width<input data-field="shapeWidth" type="number" min="1" step="1"></label><label>Height<input data-field="shapeHeight" type="number" min="1" step="1"></label></div>`;
        if (kind === "rect") {
            params += `<div class="field-grid"><label>Radius TL<input data-field="rectRadiusTL" type="number" min="0" step="1"></label><label>Radius TR<input data-field="rectRadiusTR" type="number" min="0" step="1"></label></div>
            <div class="field-grid"><label>Radius BR<input data-field="rectRadiusBR" type="number" min="0" step="1"></label><label>Radius BL<input data-field="rectRadiusBL" type="number" min="0" step="1"></label></div>`;
        }
        if (kind === "triangle") params += `<div class="field-grid"><label>Corner roundness<input data-field="shapeRoundness" type="number" min="0" step="1"></label><span></span></div>`;
        if (kind === "polygon") params += `<div class="field-grid"><label>Sides<input data-field="polygonSides" type="number" min="5" max="10" step="1"></label><label>Corner roundness<input data-field="shapeRoundness" type="number" min="0" step="1"></label></div>`;
        if (kind === "star") params = `<div class="field-grid"><label>Branches<input data-field="starPoints" type="number" min="4" max="96" step="1"></label><label>Corner roundness<input data-field="starRoundness" type="number" min="0" step="1"></label></div>
            <div class="field-grid"><label>Diameter A external<input data-field="starOuterDiameter" type="number" min="1" step="1"></label><label>Diameter B internal<input data-field="starInnerDiameter" type="number" min="1" step="1"></label></div>`;
        return `
            ${appearanceHtml()}
            <div class="field-row"><label class="inline"><input data-field="shapeFillCanvas" type="checkbox"> Canvas fill layer — exact canvas size</label></div>
            <div class="field-row"><label>Shape<select data-field="shapeKind"><option value="ellipse">Circle / oval</option><option value="rect">Square / rectangle</option><option value="triangle">Triangle</option><option value="polygon">Regular polygon</option><option value="star">Star</option></select></label></div>
            ${params}`;
    }

    function imagePropertiesHtml(layer) {
        return `
            <div class="field-row">
                <button id="loadImageButton" type="button">Load image…</button>
                <input id="imageFileInput" type="file" accept="image/*" style="display:none">
                <p class="hint">PNG/WebP transparency is preserved when the source image contains alpha.</p>
            </div>
            <div class="field-row"><label>Import size<select data-field="imageImportMode"><option value="original">Original size</option><option value="crop">Crop / cover canvas</option><option value="fit_width">Fit width</option><option value="fit_height">Fit height</option></select></label></div>
            <div class="field-grid"><label>Pixel width<input data-field="imageWidth" type="number" min="1" step="1"></label><label>Pixel height<input data-field="imageHeight" type="number" min="1" step="1"></label></div>`;
    }

    function shadowPropertiesHtml() {
        return `
            <div class="field-row"><label class="inline"><input data-field="shadowEnabled" type="checkbox"> Shadow</label></div>
            <div class="field-grid three">
                <label>Shadow color<input data-field="shadowColor" type="color"></label>
                <label>Alpha<input data-field="shadowOpacity" type="number" min="0" max="1" step="0.01"></label>
                <label>Blur<input data-field="shadowBlur" type="number" min="0" max="200" step="1"></label>
            </div>
            <div class="field-grid"><label>Offset X<input data-field="shadowOffsetX" type="number" step="1"></label><label>Offset Y<input data-field="shadowOffsetY" type="number" step="1"></label></div>`;
    }

    function updateLayerFromInput(layer, input, field) {
        pushHistory();
        if (field === "coordAnchor") {
            setCoordAnchorPreserveCenter(layer, input.value);
            updatePropertyInputs(layer);
        } else if (field === "shapeKind") {
            layer.shapeKind = input.value;
            lastPropertyLayerId = null;
        } else if (field === "imageImportMode") {
            layer.imageImportMode = input.value;
            applyImageImportMode(layer);
            updatePropertyInputs(layer);
        } else if (input.type === "checkbox") {
            layer[field] = input.checked;
            if (field === "lockAspect" && layer.lockAspect) {
                layer.scaleY = layer.scaleX;
                updatePropertyInputs(layer);
            }
            if (field === "shapeFillCanvas" && layer.shapeFillCanvas) {
                layer.coordAnchor = "center";
                layer.x = 0;
                layer.y = 0;
                layer.rotation = 0;
                layer.scaleX = 1;
                layer.scaleY = 1;
                updatePropertyInputs(layer);
            }
        } else if (input.type === "number") {
            const numberValue = Number(input.value || 0);
            layer[field] = (field === "scaleX" || field === "scaleY") ? Math.max(.01, numberValue) : numberValue;
            if ((field === "scaleX" || field === "scaleY") && layer.lockAspect) {
                layer.scaleX = layer[field];
                layer.scaleY = layer[field];
                updatePropertyInputs(layer);
            }
            if (field === "starPoints") layer.starPoints = clamp(Math.round(layer.starPoints), 4, 96);
            if (field === "polygonSides") layer.polygonSides = clamp(Math.round(layer.polygonSides), 5, 10);
        } else {
            layer[field] = input.value;
        }
        renderAll({ refreshProperties: field === "shapeKind" || field === "shapeFillCanvas" });
        syncFXPanelForActiveLayer();
    }

    function updatePropertyInputs(layer) {
        propertyPanel.querySelectorAll("[data-field]").forEach((input) => {
            const field = input.dataset.field;
            if (input.type === "checkbox") input.checked = Boolean(layer[field]);
            else if (document.activeElement !== input) input.value = layer[field] ?? "";
        });
    }

    function setCoordAnchorPreserveCenter(layer, newAnchor) {
        if (!anchorValues.includes(newAnchor) || layer.coordAnchor === newAnchor) {
            layer.coordAnchor = anchorValues.includes(newAnchor) ? newAnchor : "center";
            return;
        }
        const metrics = measureLayer(layer);
        const center = layerCenter(layer, metrics);
        layer.coordAnchor = newAnchor;
        const localAnchor = anchorLocal(metrics, newAnchor);
        const anchorVector = rotateScaleVec(layer, localAnchor.x, localAnchor.y);
        const anchorCanvas = { x: center.x + anchorVector.x, y: center.y + anchorVector.y };
        const ref = referencePoint(newAnchor);
        layer.x = round3(anchorCanvas.x - ref.x);
        layer.y = round3(anchorCanvas.y - ref.y);
    }

    function applyImageImportMode(layer) {
        const nw = Math.max(1, Number(layer.imageNaturalWidth || layer.imageWidth || 1));
        const nh = Math.max(1, Number(layer.imageNaturalHeight || layer.imageHeight || 1));
        const mode = layer.imageImportMode || "original";
        let scale = 1;
        if (mode === "fit_width") scale = Number(state.canvas.width || 1024) / nw;
        else if (mode === "fit_height") scale = Number(state.canvas.height || 1024) / nh;
        else if (mode === "crop") scale = Math.max(Number(state.canvas.width || 1024) / nw, Number(state.canvas.height || 1024) / nh);
        layer.imageWidth = Math.max(1, Math.round(nw * scale));
        layer.imageHeight = Math.max(1, Math.round(nh * scale));
        if (mode === "crop") { layer.coordAnchor = "center"; layer.x = 0; layer.y = 0; }
    }

    function handleImageFile(layer, file) {
        if (!file) return;
        pushHistory();
        const reader = new FileReader();
        reader.onload = () => {
            const dataUrl = String(reader.result || "");
            const img = new Image();
            img.onload = () => {
                layer.imageDataUrl = dataUrl;
                layer.imageNaturalWidth = img.naturalWidth || img.width || 1;
                layer.imageNaturalHeight = img.naturalHeight || img.height || 1;
                imageCache.set(dataUrl, { img, loaded: true });
                applyImageImportMode(layer);
                lastPropertyLayerId = null;
                renderAll({ refreshProperties: true });
            };
            img.src = dataUrl;
        };
        reader.readAsDataURL(file);
    }

    function renderAll(options = {}) {
        syncToolbarFromState();
        syncToolButtons();
        updateHistoryButtons();
        updateActionButtons();
        renderCanvas();
        renderOverlay();
        renderLayers();
        renderProperties(Boolean(options.refreshProperties));
    }

    function insertLayerAboveActive(layer) {
        const activeIndex = state.layers.findIndex((item) => item.id === activeLayerId);
        const insertIndex = activeIndex >= 0 ? activeIndex + 1 : state.layers.length;
        state.layers.splice(clamp(insertIndex, 0, state.layers.length), 0, layer);
        setSingleSelection(layer.id);
        lastPropertyLayerId = null;
        renderAll({ refreshProperties: true });
        syncFXPanelForActiveLayer();
    }

    function addTextLayer() {
        pushHistory();
        syncStateFromToolbar();
        const layer = createLayer({ type: "text", name: `Text layer ${state.layers.length + 1}`, text: "New text", x: 0, y: 0, coordAnchor: "center" });
        insertLayerAboveActive(layer);
    }

    function addShapeLayer() {
        pushHistory();
        syncStateFromToolbar();
        const layer = createLayer({ type: "shape", name: `Shape layer ${state.layers.length + 1}`, x: 0, y: 0, coordAnchor: "center" });
        insertLayerAboveActive(layer);
    }

    function addImageLayer() {
        pushHistory();
        syncStateFromToolbar();
        const layer = createLayer({ type: "image", name: `Pixel layer ${state.layers.length + 1}`, x: 0, y: 0, coordAnchor: "center" });
        insertLayerAboveActive(layer);
    }

    function duplicateLayer() {
        const layer = activeLayer(); if (!layer) return;
        pushHistory();
        const copy = createLayer({ ...structuredCloneSafe(layer), id: uid(), name: `${layer.name || "Layer"} copy`, x: Number(layer.x) + 24, y: Number(layer.y) + 24 });
        const idx = state.layers.findIndex((item) => item.id === layer.id);
        state.layers.splice(idx + 1, 0, copy); setSingleSelection(copy.id); lastPropertyLayerId = null;
        renderAll({ refreshProperties: true }); syncFXPanelForActiveLayer();
    }

    function deleteLayer() {
        const idx = state.layers.findIndex((layer) => layer.id === activeLayerId); if (idx < 0) return;
        if (state.layers[idx]?.locked) { window.alert("Layer is locked. Unlock it before deleting."); return; }
        pushHistory();
        state.layers.splice(idx, 1); setSingleSelection(state.layers[Math.min(idx, state.layers.length - 1)]?.id || null); normalizeSelection(); lastPropertyLayerId = null;
        renderAll({ refreshProperties: true }); syncFXPanelForActiveLayer();
    }

    function moveLayer(direction) {
        const idx = state.layers.findIndex((layer) => layer.id === activeLayerId); if (idx < 0) return;
        if (state.layers[idx]?.locked) return;
        const next = clamp(idx + direction, 0, state.layers.length - 1); if (next === idx) return;
        pushHistory();
        const [layer] = state.layers.splice(idx, 1); state.layers.splice(next, 0, layer);
        renderAll({ refreshProperties: true });
    }

    function centerLayer() {
        const layer = activeLayer(); if (!layer) return;
        pushHistory();
        syncStateFromToolbar(); layer.coordAnchor = "center"; layer.x = 0; layer.y = 0;
        renderAll({ refreshProperties: true });
    }

    function canvasPointer(event) {
        const rect = overlay.getBoundingClientRect();
        return { x: (event.clientX - rect.left) / Math.max(.0001, zoom), y: (event.clientY - rect.top) / Math.max(.0001, zoom) };
    }


    function clippedDescendantIds(baseIds) {
        const out = new Set();
        const queue = [...baseIds];
        while (queue.length) {
            const id = queue.shift();
            for (const layer of state.layers) {
                if (layer.clipToShapeId === id && !out.has(layer.id) && !baseIds.has(layer.id)) {
                    out.add(layer.id);
                    queue.push(layer.id);
                }
            }
        }
        return out;
    }

    function hasClippedChildren(id) {
        return Boolean(id && state.layers.some((layer) => layer.clipToShapeId === id));
    }

    function transformIdsForBase(baseIds) {
        const base = new Set(baseIds);
        const all = new Set(base);
        for (const id of clippedDescendantIds(base)) all.add(id);
        return [...all].filter((id) => {
            const layer = state.layers.find((item) => item.id === id);
            return Boolean(layer && !layer.locked);
        });
    }

    function groupBoundsForIds(ids) {
        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const id of ids) {
            const layer = state.layers.find((item) => item.id === id);
            if (!layer) continue;
            const corners = selectionCanvasCorners(layer, measureLayer(layer));
            for (const pt of Object.values(corners)) {
                minX = Math.min(minX, pt.x); minY = Math.min(minY, pt.y);
                maxX = Math.max(maxX, pt.x); maxY = Math.max(maxY, pt.y);
            }
        }
        if (!Number.isFinite(minX)) return null;
        return { minX, minY, maxX, maxY };
    }

    function groupCenterForIds(ids, fallbackLayer = null) {
        if (ids.length === 1 && fallbackLayer) return layerCenter(fallbackLayer, measureLayer(fallbackLayer));
        const bounds = groupBoundsForIds(ids);
        if (!bounds) return fallbackLayer ? layerCenter(fallbackLayer, measureLayer(fallbackLayer)) : { x: 0, y: 0 };
        return { x: (bounds.minX + bounds.maxX) / 2, y: (bounds.minY + bounds.maxY) / 2 };
    }

    function setLayerCenter(layer, newCenter) {
        const metrics = measureLayer(layer);
        const anchor = anchorValues.includes(layer.coordAnchor) ? layer.coordAnchor : "center";
        const ref = referencePoint(anchor);
        const localAnchor = anchorLocal(metrics, anchor);
        const shiftedAnchor = rotateScaleVec(layer, localAnchor.x, localAnchor.y);
        layer.x = round3(newCenter.x - ref.x + shiftedAnchor.x);
        layer.y = round3(newCenter.y - ref.y + shiftedAnchor.y);
    }

    function rotatePointAround(point, center, degrees) {
        const rad = Number(degrees || 0) * Math.PI / 180;
        const c = Math.cos(rad);
        const s = Math.sin(rad);
        const dx = point.x - center.x;
        const dy = point.y - center.y;
        return { x: center.x + dx * c - dy * s, y: center.y + dx * s + dy * c };
    }

    function groupRotateHandleHit(point) {
        if (selectedBaseIds().length <= 1) return false;
        const bounds = groupBoundsForIds(selectedBaseIds());
        if (!bounds) return false;
        const x = (bounds.minX + bounds.maxX) / 2;
        const y = bounds.minY - 34 / Math.max(.05, zoom);
        return Math.hypot(point.x - x, point.y - y) <= 15 / Math.max(.05, zoom);
    }

    function localPoint(layer, point, includeScale = true) {
        const metrics = measureLayer(layer);
        const center = layerCenter(layer, metrics);
        const dx = point.x - center.x;
        const dy = point.y - center.y;
        const rad = -Number(layer.rotation || 0) * Math.PI / 180;
        const c = Math.cos(rad); const s = Math.sin(rad);
        const x = dx * c - dy * s;
        const y = dx * s + dy * c;
        if (!includeScale) return { x, y };
        return { x: x / Math.max(.001, Number(layer.scaleX || 1)), y: y / Math.max(.001, Number(layer.scaleY || 1)) };
    }

    function hitScaleHandle(layer, point) {
        const m = measureLayer(layer);
        const local = localPoint(layer, point, true);
        const handles = selectionLocalCorners(m);
        const radius = Math.max(8, 12 / Math.max(.05, zoom));
        for (const [name, handle] of Object.entries(handles)) if (Math.hypot(local.x - handle.x, local.y - handle.y) <= radius) return name;
        return null;
    }

    function hitRotateHandle(layer, point) {
        const m = measureLayer(layer);
        const topCenter = localToCanvas(layer, { x: 0, y: -m.height / 2 }, m);
        const up = rotateOnlyVec(layer.rotation, 0, -1);
        const rot = { x: topCenter.x + up.x * (34 / Math.max(.05, zoom)), y: topCenter.y + up.y * (34 / Math.max(.05, zoom)) };
        return Math.hypot(point.x - rot.x, point.y - rot.y) <= 14 / Math.max(.05, zoom);
    }

    function hitTestLayer(layer, point) {
        const m = measureLayer(layer);
        const scaleHandle = hitScaleHandle(layer, point);
        if (scaleHandle) return { type: "scale", handle: scaleHandle };
        if (hitRotateHandle(layer, point)) return { type: "rotate" };
        const local = localPoint(layer, point, true);
        if (local.x >= -m.width / 2 && local.x <= m.width / 2 && local.y >= -m.height / 2 && local.y <= m.height / 2) return { type: "move" };
        return null;
    }

    function findTopLayerAt(point, options = {}) {
        const includeLocked = Boolean(options.includeLocked);
        for (let i = state.layers.length - 1; i >= 0; i--) {
            const layer = state.layers[i];
            if (!layerCanRender(layer)) continue;
            if (layer.locked && !includeLocked) continue;
            const hit = hitTestLayer(layer, point);
            if (hit) return { layer, hit };
        }
        return null;
    }

    function setTool(tool) { if (!tools.includes(tool)) return; activeTool = tool; syncToolButtons(); }

    function startMove(layer, point, pointerId, target, baseIds = null) {
        const ids = transformIdsForBase(new Set(baseIds || [layer.id]));
        if (!ids.length) return;
        const startLayers = {};
        for (const id of ids) {
            const item = state.layers.find((candidate) => candidate.id === id);
            if (item) startLayers[id] = { x: Number(item.x || 0), y: Number(item.y || 0) };
        }
        interaction = { type: "move", pointerId, target, startPoint: point, layerIds: ids, startLayers };
    }

    function startRotate(layer, point, pointerId, target, baseIds = null) {
        const base = [...new Set(baseIds || [layer.id])].filter((id) => isLayerIdValid(id));
        const ids = transformIdsForBase(new Set(base));
        if (!ids.length) return;
        const center = groupCenterForIds(ids, layer);
        const angle = Math.atan2(point.y - center.y, point.x - center.x) * 180 / Math.PI;
        const startLayers = {};
        for (const id of ids) {
            const item = state.layers.find((candidate) => candidate.id === id);
            if (!item) continue;
            startLayers[id] = {
                rotation: Number(item.rotation || 0),
                center: layerCenter(item, measureLayer(item)),
            };
        }
        interaction = { type: "rotate", pointerId, target, center, startAngle: angle, layerIds: ids, startLayers };
    }

    function startScale(layer, point, pointerId, target, handle = null) {
        const metrics = measureLayer(layer);
        const chosenHandle = handle || hitScaleHandle(layer, point) || "br";
        const locals = selectionLocalCorners(metrics);
        const center = layerCenter(layer, metrics);
        const startVector = rotateOnlyVec(-Number(layer.rotation || 0), point.x - center.x, point.y - center.y);
        interaction = { type: "scale", pointerId, target, handle: chosenHandle, metrics, center, handleLocal: locals[chosenHandle], startVector, startScaleX: Number(layer.scaleX || 1), startScaleY: Number(layer.scaleY || 1) };
    }

    function startPan(event, target) {
        interaction = { type: "pan", pointerId: event.pointerId, target, startClientX: event.clientX, startClientY: event.clientY, scrollLeft: stage.scrollLeft, scrollTop: stage.scrollTop };
        syncToolButtons();
    }

    function handlePointerDown(event) {
        const tool = currentTool();
        if (tool === "hand") { event.preventDefault(); event.currentTarget.setPointerCapture?.(event.pointerId); startPan(event, event.currentTarget); return; }
        if (event.currentTarget !== overlay) return;
        const point = canvasPointer(event);
        if (tool === "zoom") { zoomAtEvent(event, event.altKey ? -1 : 1); return; }

        const topHitItem = findTopLayerAt(point);
        const active = activeLayer();
        const activeHit = active && !active.locked && layerCanRender(active) ? hitTestLayer(active, point) : null;
        const activeHasPriority = Boolean(
            activeHit
            && selectedLayerIds.has(active.id)
            && (activeHit.type !== "move" || hasClippedChildren(active.id))
        );
        const hitItem = activeHasPriority ? { layer: active, hit: activeHit } : topHitItem;

        if (event.shiftKey && topHitItem?.layer) {
            event.preventDefault();
            setActiveLayer(topHitItem.layer.id, { additive: true });
            return;
        }

        if (selectedBaseIds().length > 1 && groupRotateHandleHit(point)) {
            const layer = activeLayer(); if (!layer || transformIdsForBase(new Set(selectedBaseIds())).length === 0) return;
            pushHistory();
            event.preventDefault(); overlay.setPointerCapture(event.pointerId);
            startRotate(layer, point, event.pointerId, overlay, selectedBaseIds());
            renderAll({ refreshProperties: true }); syncFXPanelForActiveLayer();
            return;
        }

        const layer = hitItem?.layer || activeLayer(); if (!layer) return;
        if (hitItem?.layer && !selectedLayerIds.has(hitItem.layer.id)) {
            setSingleSelection(hitItem.layer.id);
            lastPropertyLayerId = null;
        }
        if (layer.locked) {
            event.preventDefault();
            renderAll({ refreshProperties: true });
            syncFXPanelForActiveLayer();
            return;
        }
        const activeBaseIds = selectedLayerIds.has(layer.id) ? selectedBaseIds() : [layer.id];
        const hit = hitItem?.layer?.id === layer.id ? hitItem.hit : hitTestLayer(layer, point);
        if (tool !== "transform" || !hit) { renderAll({ refreshProperties: true }); syncFXPanelForActiveLayer(); return; }
        if (activeBaseIds.length > 1 && hit.type === "scale") return;
        pushHistory();
        event.preventDefault(); overlay.setPointerCapture(event.pointerId);
        if (hit.type === "scale") startScale(layer, point, event.pointerId, overlay, hit.handle);
        else if (hit.type === "rotate") startRotate(layer, point, event.pointerId, overlay, activeBaseIds);
        else startMove(layer, point, event.pointerId, overlay, activeBaseIds);
        renderAll({ refreshProperties: true }); syncFXPanelForActiveLayer();
    }

    function handlePointerMove(event) {
        if (!interaction || interaction.pointerId !== event.pointerId) return;
        if (interaction.type === "pan") {
            event.preventDefault(); stage.scrollLeft = interaction.scrollLeft - (event.clientX - interaction.startClientX); stage.scrollTop = interaction.scrollTop - (event.clientY - interaction.startClientY); return;
        }
        const layer = activeLayer(); if (!layer) return;
        const point = canvasPointer(event);
        if (interaction.type === "move") {
            const dx = point.x - interaction.startPoint.x;
            const dy = point.y - interaction.startPoint.y;
            for (const id of interaction.layerIds || [layer.id]) {
                const item = state.layers.find((candidate) => candidate.id === id);
                const start = interaction.startLayers?.[id];
                if (!item || !start) continue;
                item.x = Math.round(start.x + dx);
                item.y = Math.round(start.y + dy);
            }
        } else if (interaction.type === "rotate") {
            const angle = Math.atan2(point.y - interaction.center.y, point.x - interaction.center.x) * 180 / Math.PI;
            const delta = angle - interaction.startAngle;
            for (const id of interaction.layerIds || [layer.id]) {
                const item = state.layers.find((candidate) => candidate.id === id);
                const start = interaction.startLayers?.[id];
                if (!item || !start) continue;
                item.rotation = Math.round((start.rotation + delta) * 10) / 10;
                const nextCenter = rotatePointAround(start.center, interaction.center, delta);
                setLayerCenter(item, nextCenter);
            }
        } else if (interaction.type === "scale") {
            const vector = { x: point.x - interaction.center.x, y: point.y - interaction.center.y };
            const inv = rotateOnlyVec(-Number(layer.rotation || 0), vector.x, vector.y);
            const start = interaction.startVector || { x: interaction.handleLocal.x * interaction.startScaleX, y: interaction.handleLocal.y * interaction.startScaleY };
            let sx = interaction.startScaleX; let sy = interaction.startScaleY;
            if (Math.abs(start.x) > .0001) sx = interaction.startScaleX * Math.abs(inv.x / start.x);
            if (Math.abs(start.y) > .0001) sy = interaction.startScaleY * Math.abs(inv.y / start.y);
            sx = Math.max(.01, sx); sy = Math.max(.01, sy);
            if (layer.lockAspect) {
                const base = Math.max(1, Math.hypot(start.x, start.y));
                const now = Math.max(1, Math.hypot(inv.x, inv.y));
                const ratio = Math.max(.01, now / base);
                sx = interaction.startScaleX * ratio; sy = interaction.startScaleY * ratio;
            }
            layer.scaleX = round3(sx); layer.scaleY = round3(sy);
        }
        updatePropertyInputs(layer); renderCanvas(); renderOverlay(); renderLayers();
    }

    function endInteraction(event) {
        if (interaction?.pointerId === event.pointerId) {
            try { interaction.target?.releasePointerCapture?.(event.pointerId); } catch {}
            interaction = null; syncToolButtons();
        }
    }

    overlay.addEventListener("pointerdown", handlePointerDown);
    overlay.addEventListener("pointermove", handlePointerMove);
    overlay.addEventListener("pointerup", endInteraction);
    overlay.addEventListener("pointercancel", endInteraction);
    stage.addEventListener("pointerdown", (event) => { if (event.target === overlay) return; if (currentTool() !== "hand") return; handlePointerDown(event); });
    stage.addEventListener("pointermove", handlePointerMove);
    stage.addEventListener("pointerup", endInteraction);
    stage.addEventListener("pointercancel", endInteraction);
    stage.addEventListener("wheel", (event) => { zoomAtEvent(event, event.deltaY > 0 ? -1 : 1); }, { passive: false });

    document.addEventListener("keydown", (event) => {
        const cmd = isMac ? event.metaKey : event.ctrlKey;
        if (cmd && event.key.toLowerCase() === "z") { event.preventDefault(); event.shiftKey ? redo() : undo(); return; }
        if (cmd && event.key.toLowerCase() === "y") { event.preventDefault(); redo(); return; }
        const target = event.target;
        const typing = target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
        if (typing) return;
        if (event.key === "Alt") { altDown = true; syncToolButtons(); return; }
        if (event.code === "Space" && !event.repeat) { event.preventDefault(); previousToolBeforeSpace = activeTool; spaceDown = true; syncToolButtons(); return; }
        if (event.key.toLowerCase() === "z") { event.preventDefault(); setTool("zoom"); return; }
        if (cmd && event.shiftKey && event.key.toLowerCase() === "m") { event.preventDefault(); mergeSelectedLayers(); return; }
        if (cmd && event.altKey && event.key.toLowerCase() === "m") { event.preventDefault(); flattenAllLayers(); return; }
        if (cmd && event.shiftKey && event.key.toLowerCase() === "e") { event.preventDefault(); exportQuickPng(); return; }
        const layer = activeLayer(); if (!layer) return;
        const step = event.shiftKey ? 10 : 1;
        if (event.key === "Delete" || event.key === "Backspace") { event.preventDefault(); deleteLayer(); }
        if (cmd && event.key.toLowerCase() === "d") { event.preventDefault(); duplicateLayer(); }
        if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) {
            event.preventDefault();
            pushHistory();
            let dx = 0, dy = 0;
            if (event.key === "ArrowLeft") dx = -step;
            if (event.key === "ArrowRight") dx = step;
            if (event.key === "ArrowUp") dy = -step;
            if (event.key === "ArrowDown") dy = step;
            for (const id of transformIdsForBase(new Set(selectedBaseIds()))) {
                const item = state.layers.find((candidate) => candidate.id === id);
                if (!item) continue;
                item.x += dx;
                item.y += dy;
            }
            updatePropertyInputs(layer); renderCanvas(); renderOverlay(); renderLayers();
        }
    });

    document.addEventListener("keyup", (event) => {
        if (event.key === "Alt") { altDown = false; syncToolButtons(); return; }
        if (event.code === "Space") { event.preventDefault(); spaceDown = false; activeTool = previousToolBeforeSpace || activeTool; syncToolButtons(); }
    });

    function renderLayersToOffscreen(layers, options = {}) {
        syncStateFromToolbar();
        const offscreen = makeScratchCanvas(state.canvas.width, state.canvas.height);
        const offCtx = offscreen.getContext("2d");
        if (!offCtx) return offscreen;
        offCtx.clearRect(0, 0, offscreen.width, offscreen.height);
        if (options.includeBackground) {
            offCtx.fillStyle = state.canvas.background_hex || "#ffffff";
            offCtx.fillRect(0, 0, offscreen.width, offscreen.height);
        }
        for (const layer of layers) {
            if (!layer) continue;
            if (options.honorVisibility !== false && !layer.visible) continue;
            drawLayerWithOptionalClip(offCtx, layer);
        }
        return offscreen;
    }

    function offscreenToDataUrl(offscreen) {
        return offscreen.toDataURL("image/png");
    }

    function makeMergedPixelLayerFromOffscreen(offscreen, name) {
        return createLayer({
            type: "image",
            name,
            imageDataUrl: offscreenToDataUrl(offscreen),
            imageImportMode: "original",
            imageNaturalWidth: offscreen.width,
            imageNaturalHeight: offscreen.height,
            imageWidth: offscreen.width,
            imageHeight: offscreen.height,
            x: 0,
            y: 0,
            coordAnchor: "center",
            rotation: 0,
            scaleX: 1,
            scaleY: 1,
            clipToShapeId: "",
            activeFX: null,
            fxSettings: {},
            manualFXEnabled: false,
            manualFXSettings: {},
        });
    }

    function clearBrokenClipReferences(removedIds) {
        if (!removedIds?.size) return;
        for (const layer of state.layers) {
            if (removedIds.has(layer.clipToShapeId)) layer.clipToShapeId = "";
        }
    }

    function mergeSelectedLayers() {
        const ids = new Set(selectedLayerArray().map((layer) => layer.id));
        if (!ids.size) return;
        const sourceLayers = state.layers.filter((layer) => ids.has(layer.id) && layer.visible);
        if (sourceLayers.length < 2) { window.alert("Select at least two visible layers to merge."); return; }
        if (sourceLayers.some((layer) => layer.locked)) { window.alert("At least one selected layer is locked. Unlock it before merging."); return; }
        if (!window.confirm(`Merge ${sourceLayers.length} selected visible layers into a single pixel layer?

Transparency will be preserved.`)) return;
        pushHistory();
        const originalLayers = [...state.layers];
        const topIndex = Math.max(...originalLayers.map((layer, index) => ids.has(layer.id) ? index : -1));
        const insertIndex = originalLayers.slice(0, topIndex + 1).filter((layer) => !ids.has(layer.id)).length;
        const merged = makeMergedPixelLayerFromOffscreen(renderLayersToOffscreen(sourceLayers, { includeBackground: false, honorVisibility: true }), `Merged pixels ${Date.now()}`);
        state.layers = originalLayers.filter((layer) => !ids.has(layer.id));
        clearBrokenClipReferences(ids);
        state.layers.splice(insertIndex, 0, merged);
        soloLayerId = null;
        setSingleSelection(merged.id);
        lastPropertyLayerId = null;
        renderAll({ refreshProperties: true });
        syncFXPanelForActiveLayer();
    }

    function flattenAllLayers() {
        const sourceLayers = state.layers.filter((layer) => layer.visible);
        if (!sourceLayers.length) { window.alert("No visible layers to flatten."); return; }
        if (!window.confirm(`Flatten ${sourceLayers.length} visible layers into a single pixel layer?

Transparency will be preserved.`)) return;
        pushHistory();
        const merged = makeMergedPixelLayerFromOffscreen(renderLayersToOffscreen(sourceLayers, { includeBackground: false, honorVisibility: true }), "Flattened pixels");
        state.layers = [merged];
        soloLayerId = null;
        setSingleSelection(merged.id);
        lastPropertyLayerId = null;
        renderAll({ refreshProperties: true });
        syncFXPanelForActiveLayer();
    }

    function exportQuickPng() {
        syncStateFromToolbar();
        const sourceLayers = state.layers.filter((layer) => layerCanRender(layer));
        if (!sourceLayers.length) { window.alert("No visible layers to export."); return; }
        const modeLabel = state.canvas.transparent_background ? "transparent background" : "solid background";
        if (!window.confirm(`Export ${sourceLayers.length} visible layer(s) to one PNG?

Current mode: ${modeLabel}.`)) return;
        const offscreen = renderLayersToOffscreen(sourceLayers, { includeBackground: !state.canvas.transparent_background, honorVisibility: false });
        offscreen.toBlob((blob) => {
            if (!blob) { window.alert("Quick PNG export failed."); return; }
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            const stamp = new Date().toISOString().replace(/[:.]/g, "-");
            a.href = url;
            a.download = `TextMakerPro_export_${stamp}.png`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        }, "image/png");
    }

    function exportImageDataUrl({ layersOnly = false } = {}) {
        renderCanvas({ includeBackground: !layersOnly });
        const result = canvas.toDataURL("image/png");
        if (layersOnly) renderCanvas();
        return result;
    }
    function postToBridge(message) { const target = window.opener && !window.opener.closed ? window.opener : window.parent; target?.postMessage(message, location.origin); }
    async function saveRenderedImageToBackend(imageDataUrl) {
        const response = await fetch("/textmakerpro/render-image", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                imageDataUrl,
                canvasWidth: state.canvas.width,
                canvasHeight: state.canvas.height,
                transparentBackground: state.canvas.transparent_background,
                backgroundHex: state.canvas.background_hex,
            }),
        });
        if (!response.ok) {
            let detail = `${response.status} ${response.statusText}`;
            try {
                const payload = await response.json();
                if (payload?.error) detail = payload.error;
            } catch {}
            throw new Error(detail);
        }
        return await response.json();
    }
    async function applyToNode() {
        syncStateFromToolbar();
        const applyButton = $("apply");
        if (applyButton) applyButton.disabled = true;
        try {
            const imageDataUrl = exportImageDataUrl({ layersOnly: true });
            const saved = await saveRenderedImageToBackend(imageDataUrl);
            const imagePath = String(saved?.imagePath || "");
            if (!imagePath) throw new Error("Backend did not return imagePath");
            postToBridge({
                type: "textmakerpro:apply",
                payload: {
                    config: state,
                    imagePath,
                    imageUrl: String(saved?.imageUrl || ""),
                    imageDataUrl: "",
                    canvasWidth: state.canvas.width,
                    canvasHeight: state.canvas.height,
                    transparentBackground: state.canvas.transparent_background,
                    backgroundHex: state.canvas.background_hex,
                },
            });
            window.close();
        } catch (error) {
            console.warn("[TextMakerPro] Apply failed:", error);
            window.alert(`TextMakerPro could not save the rendered PNG.\n${error?.message || error}`);
            if (applyButton) applyButton.disabled = false;
        }
    }
    function cancelEditor() { postToBridge({ type: "textmakerpro:cancel" }); window.close(); }

    function syncControlLocks(locks = {}) {
        $("transparentBackground").disabled = !!locks.transparent_background;
        $("backgroundHex").disabled = !!locks.background_hex;
    }
    function applyNodeControls(payload) {
        const changed = payload.changed || ["canvas_width", "canvas_height", "transparent_background", "background_hex"];
        if (changed.includes("canvas_width")) state.canvas.width = payload.canvasWidth;
        if (changed.includes("canvas_height")) state.canvas.height = payload.canvasHeight;
        if (changed.includes("transparent_background")) state.canvas.transparent_background = payload.transparentBackground;
        if (changed.includes("background_hex")) state.canvas.background_hex = payload.backgroundHex;
        syncControlLocks(payload.locks);
        syncToolbarFromState(); fitZoom(); renderAll({ refreshProperties: true });
    }
    function initFromPayload(payload) {
        const config = payload?.config && typeof payload.config === "object" ? payload.config : {};
        state = normalizeConfig(config, payload || {});
        syncControlLocks(payload.locks);
        setSingleSelection(state.layers[0]?.id || null);
        normalizeSelection();
        lastPropertyLayerId = null;
        history.undo = []; history.redo = [];
        syncToolbarFromState(); preloadStateFXModules(); fitZoom(); renderAll({ refreshProperties: true }); syncFXPanelForActiveLayer(); updateHistoryButtons();
    }

    $("transparentBackground").addEventListener("input", () => { pushHistory(); syncStateFromToolbar(); renderCanvas(); renderOverlay(); });
    $("backgroundHex").addEventListener("input", () => { pushHistory(); syncStateFromToolbar(); renderCanvas(); renderOverlay(); });
    $("toolTransform").addEventListener("click", () => setTool("transform"));
    $("toolZoom").addEventListener("click", () => setTool("zoom"));
    $("toolHand").addEventListener("click", () => setTool("hand"));
    toolFXBtn?.addEventListener("click", () => setFXPanelOpen(!appRoot?.classList.contains("fx-open")));
    refreshFXBtn?.addEventListener("click", () => reloadFXRegistry({ forceModuleReload: true }));
    manualFXEnabled?.addEventListener("change", () => {
        const layer = activeLayer(); if (!layer || layer.type !== "text") return;
        pushHistory(); syncLayerFromManualFXFields(layer);
        if (layer.manualFXEnabled) requestManualFXModule(layer, { forceReload: true });
        syncFXPanelForActiveLayer(); renderCanvas(); renderOverlay();
    });
    manualFXName?.addEventListener("change", () => { const layer = activeLayer(); if (!layer || layer.type !== "text") return; pushHistory(); syncLayerFromManualFXFields(layer); });
    manualFXCode?.addEventListener("change", () => { const layer = activeLayer(); if (!layer || layer.type !== "text") return; pushHistory(); syncLayerFromManualFXFields(layer); if (layer.manualFXEnabled) requestManualFXModule(layer, { forceReload: true }); });
    testManualFXBtn?.addEventListener("click", () => {
        const layer = activeLayer(); if (!layer || layer.type !== "text") return;
        pushHistory(); if (manualFXEnabled) manualFXEnabled.checked = true; syncLayerFromManualFXFields(layer);
        manualFXCache.clear(); requestManualFXModule(layer, { forceReload: true }); syncFXPanelForActiveLayer(); renderCanvas(); renderOverlay();
    });
    saveManualFXBtn?.addEventListener("click", saveManualFXScript);
    deleteSavedFXBtn?.addEventListener("click", deleteSavedFXScript);
    fxSelector?.addEventListener("change", () => {
        const layer = activeLayer(); if (!layer || layer.type !== "text") return;
        pushHistory(); layer.manualFXEnabled = false; layer.activeFX = fxSelector.value || null; layer.fxSettings = {};
        if (layer.activeFX) { setFXPanelOpen(true); requestFXModule(layer.activeFX); }
        syncManualFXFields(layer); renderFXControls(layer); renderCanvas(); renderOverlay();
    });
    $("zoomReset").addEventListener("click", () => setZoom(1));
    $("zoomFit").addEventListener("click", fitZoom);
    $("undoAction")?.addEventListener("click", undo);
    $("redoAction")?.addEventListener("click", redo);
    $("addText").addEventListener("click", addTextLayer);
    $("addShape")?.addEventListener("click", addShapeLayer);
    $("addImage")?.addEventListener("click", addImageLayer);
    $("duplicateLayer").addEventListener("click", duplicateLayer);
    $("deleteLayer").addEventListener("click", deleteLayer);
    $("layerUp").addEventListener("click", () => moveLayer(1));
    $("layerDown").addEventListener("click", () => moveLayer(-1));
    $("centerLayer").addEventListener("click", centerLayer);
    $("mergeSelected")?.addEventListener("click", mergeSelectedLayers);
    $("flattenAll")?.addEventListener("click", flattenAllLayers);
    $("quickExportPng")?.addEventListener("click", exportQuickPng);
    $("apply").addEventListener("click", applyToNode);
    $("cancel").addEventListener("click", cancelEditor);

    window.addEventListener("message", (event) => { if (event.origin !== location.origin || (event.source !== window.opener && event.source !== window.parent)) return; const data = event.data || {}; if (data.type === "textmakerpro:init") initFromPayload(data.payload || {}); if (data.type === "textmakerpro:controls") applyNodeControls(data.payload || {}); });
    window.addEventListener("resize", () => renderOverlay());

    async function boot() {
        await Promise.allSettled([reloadFXRegistry(), refreshFonts()]);
        syncToolbarFromState(); preloadStateFXModules(); fitZoom(); renderAll({ refreshProperties: true }); syncFXPanelForActiveLayer(); updateHistoryButtons(); postToBridge({ type: "textmakerpro:ready" });
    }

    boot().catch((error) => {
        console.warn("[TextMakerPro] Boot failed:", error);
        setupFXSelector(); syncToolbarFromState(); fitZoom(); renderAll({ refreshProperties: true }); updateHistoryButtons(); postToBridge({ type: "textmakerpro:ready" });
    });
})();
