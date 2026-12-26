import { api } from "./bridge.js";
import { renderPrompt } from "./prompt-editor.js";
import { bindState, escHtml, jsonOrError, MAX_SEED, randSeed } from "./prompt-utils.js";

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

function createOllama({ node, computeOutput, syncWidgets, syncWidgetsDebounced, renderAppGroups }) {
    const settings = bindState(node, "metaprompt_ollama_settings");
    let blocksPane, ollamaPane, tabBtns;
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

    function mount(right) {
        blocksPane = document.createElement("div");
        blocksPane.className = "lsm-tab-pane lsm-blocks-pane";
        blocksPane.append(...right.childNodes);
        const tabs = document.createElement("div");
        tabs.className = "lsm-tabs";
        tabs.innerHTML = `
            <button class="lsm-tab-btn active" data-tab="blocks">Blocks</button>
            <button class="lsm-tab-btn" data-tab="ollama">Ollama</button>
        `;
        ollamaPane = document.createElement("div");
        ollamaPane.className = "lsm-tab-pane lsm-ollama-pane lsm-hidden";
        right.append(tabs, blocksPane, ollamaPane);
        tabBtns = tabs.querySelectorAll(".lsm-tab-btn");
        tabBtns.forEach(btn => btn.addEventListener("click", () => {
            activeTab = btn.dataset.tab;
            renderTab();
        }));
    }

    function renderTab() {
        const showOllama = activeTab === "ollama";
        tabBtns.forEach(btn => btn.classList.toggle("active", btn.dataset.tab === activeTab));
        blocksPane.classList.toggle("lsm-hidden", showOllama);
        ollamaPane.classList.toggle("lsm-hidden", !showOllama);
        if (showOllama) renderOllamaPanel();
        else renderAppGroups();
    }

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
        if (!ollamaPane) return;
        const sourcePrompt = computeOutput() === "—" ? "" : computeOutput();
        ollamaPane.innerHTML = `
            <div class="lsm-ollama-card">
                <div class="lsm-ollama-card-head">Ollama prompt enrichment</div>
                <div class="lsm-ollama-card-body">
                    <div class="lsm-row lsm-ollama-enable-row">
                        <input id="mpo-enable-${escHtml(node.id)}" class="lsm-ollama-enable-check" type="checkbox" ${ollamaState.enabled ? "checked" : ""} />
                        <label for="mpo-enable-${escHtml(node.id)}" class="lsm-ollama-enable-label">Enable Ollama enrichment on SpaghUI run</label>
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

        const pane = ollamaPane;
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

    function refreshIfActive() {
        if (activeTab === "ollama") renderOllamaPanel();
    }

    node._metapromptRestoreOllama = settings => {
        applyOllamaSettings(settings);
        refreshIfActive();
        syncWidgets();
    };
    if (settings.initial) applyOllamaSettings(settings.initial);
    refreshOllamaPresets({ rerender: false });

    return {
        mount, renderTab, refreshIfActive,
        status: () => ollamaState.enabled ? " · Ollama ON" : " · Ollama OFF",
        sync: () => settings.write(sanitizeOllamaSettings()),
        tickSeed() {
            if (!ollamaState.enabled || ollamaState.seedMode !== "randomize") return false;
            ollamaState.seed = String(randSeed());
            return true;
        },
    };
}

export const replaceFields = true;
export function render(panel, context) {
    renderPrompt(panel, context, createOllama);
}
