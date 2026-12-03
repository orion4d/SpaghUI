// --- START OF FILE image_to_prompt_ollama.js ---
// ImageToPrompt Ollama - Orion4D_MetaPrompt
// Dedicated APP for Ollama vision captioning / batch folder.
// v18: simplified to one connected IMAGE input; multi-image merge UI removed.
"use strict";

import { app, api, makeProxy } from "./bridge.js";


const NODE_TYPE = "PyCodeMax_ImageToPromptOllama";
const DEFAULT_URL = "http://127.0.0.1:11434";
const DEFAULT_BATCH_FOLDER = "{PACKAGE}/vision_inputs";
const DEFAULT_SYSTEM = "You are a precise visual captioner. You must describe only the attached image. Never invent scenery, characters, objects, lighting or style that are not visible. Return only one clean image prompt.";
const DEFAULT_INSTRUCTION = "Describe the attached image accurately. First identify the main visible subject. Then add only visible details: background, pose, colors, lighting, framing, texture, style and camera view.";
const MAX_SEED = 2147483647;

function ensureCSS() {
    if (document.getElementById("itp-ollama-style")) return;
    const s = document.createElement("style");
    s.id = "itp-ollama-style";
    s.textContent = `
.itp-node-root{width:100%;box-sizing:border-box;display:flex;flex-direction:column;gap:7px;padding:7px;font-family:Arial,Helvetica,sans-serif;color:#d7dee8;font-size:12px;user-select:none}
.itp-node-top{display:flex;align-items:center;gap:7px}.itp-node-title{flex:1;font-size:11px;opacity:.65;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.itp-node-open{background:#1e3a8a;border:1px solid #3b82f6;border-radius:8px;color:#dbeafe;padding:5px 10px;cursor:pointer;font-size:12px;white-space:nowrap}.itp-node-open:hover{background:#2451b5;border-color:#60a5fa}
.itp-node-row{display:flex;align-items:center;gap:6px;min-width:0}.itp-node-check{width:16px;height:16px;accent-color:#22c55e}.itp-node-label{font-size:10px;opacity:.65;white-space:nowrap}.itp-node-input{flex:1;min-width:0;background:#0b1020;border:1px solid #334155;color:#dbeafe;border-radius:7px;padding:5px 7px;font-size:11px;font-family:Consolas,Monaco,monospace;box-sizing:border-box}.itp-node-preview{background:#0b1020;border:1px solid #243044;border-radius:9px;color:#8fd3ff;padding:7px 9px;min-height:38px;max-height:78px;overflow:auto;white-space:pre-wrap;word-break:break-word;line-height:1.35;font-size:11px;user-select:text}.itp-node-footer{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:10px;opacity:.58}
.itp-backdrop{position:fixed;inset:0;z-index:9999;background:rgba(2,6,23,.68);backdrop-filter:blur(2px);display:flex;align-items:center;justify-content:center}.itp-panel{width:min(1220px,96vw);height:min(900px,92vh);min-width:min(720px,96vw);min-height:min(520px,92vh);max-width:calc(100vw - 24px);max-height:calc(100vh - 24px);resize:both;background:#0f172a;color:#f8fafc;border:1px solid #334155;border-radius:18px;box-shadow:0 28px 90px rgba(0,0,0,.55);display:flex;flex-direction:column;overflow:hidden;font-family:Arial,Helvetica,sans-serif;font-size:13px;position:relative}.itp-panel::after{content:"";position:absolute;right:7px;bottom:7px;width:16px;height:16px;pointer-events:none;opacity:.55;background:linear-gradient(135deg,transparent 0 45%,#64748b 46% 54%,transparent 55% 100%),linear-gradient(135deg,transparent 0 65%,#64748b 66% 74%,transparent 75% 100%)}
.itp-header{height:56px;display:flex;align-items:center;gap:12px;padding:0 16px;background:#111827;border-bottom:1px solid #273449}.itp-title{font-size:15px;font-weight:700;flex:1;letter-spacing:.2px}.itp-subtitle{font-size:11px;opacity:.55;font-weight:400;margin-left:8px}.itp-close{width:34px;height:34px;border-radius:9px;border:1px solid #475569;background:#1e293b;color:#e2e8f0;cursor:pointer;font-size:18px;line-height:1}.itp-close:hover{background:#334155}.itp-btn{background:#1e293b;border:1px solid #475569;color:#e2e8f0;border-radius:9px;padding:7px 11px;cursor:pointer;font-size:12px;white-space:nowrap}.itp-btn:hover{background:#334155;border-color:#64748b}.itp-btn.primary{background:#1d4ed8;border-color:#3b82f6;color:#fff}.itp-btn.primary:hover{background:#2563eb}.itp-btn.danger{border-color:#7f1d1d;color:#fecaca}.itp-btn.danger:hover{background:#3f1010}.itp-body{flex:1;min-height:0;display:grid;grid-template-columns:360px 1fr;overflow:hidden}.itp-left{border-right:1px solid #273449;background:#0b1222;padding:14px;display:flex;flex-direction:column;gap:12px;min-width:0;overflow:auto}.itp-right{padding:14px;overflow:auto;display:flex;flex-direction:column;gap:12px;min-width:0}.itp-tabs{display:flex;gap:8px;border-bottom:1px solid #273449;padding-bottom:10px}.itp-tab{background:#0b1222;border:1px solid #334155;color:#e2e8f0;border-radius:10px;padding:8px 12px;cursor:pointer}.itp-tab.active{background:#1d4ed8;border-color:#3b82f6;color:#fff}.itp-hidden{display:none!important}
@media(max-width:900px){.itp-body{grid-template-columns:1fr}.itp-left{border-right:none;border-bottom:1px solid #273449;max-height:44vh}}
.itp-card{background:#111827;border:1px solid #273449;border-radius:14px;overflow:hidden}.itp-card-head{display:flex;align-items:center;gap:8px;padding:10px 12px;background:#162033;font-size:12px;font-weight:700;opacity:.88}.itp-card-body{padding:12px;display:flex;flex-direction:column;gap:10px}.itp-row{display:flex;align-items:center;gap:8px;min-width:0}.itp-row.wrap{flex-wrap:wrap}.itp-label{font-size:11px;opacity:.64;white-space:nowrap}.itp-input,.itp-textarea,.itp-select{background:#0b1020;border:1px solid #334155;color:#e2e8f0;border-radius:9px;padding:7px 9px;outline:none;min-width:0;font-size:12px;box-sizing:border-box}.itp-input:focus,.itp-textarea:focus,.itp-select:focus{border-color:#60a5fa}.itp-input.flex,.itp-textarea.flex{flex:1;width:100%}.itp-textarea{resize:vertical;font-family:Arial,Helvetica,sans-serif;line-height:1.4}.itp-mono{font-family:Consolas,Monaco,monospace}.itp-info{font-size:11px;opacity:.55;line-height:1.45}.itp-info code{background:#1e293b;border:1px solid #334155;color:#93c5fd;border-radius:4px;padding:1px 4px;font-size:10px}.itp-warning{background:#422006;border:1px solid #a16207;color:#fde68a;border-radius:9px;padding:9px 11px;font-size:12px;line-height:1.35}.itp-ok{background:#052e16;border:1px solid #16a34a;color:#bbf7d0;border-radius:9px;padding:9px 11px;font-size:12px;line-height:1.35}.itp-list{background:#080d19;border:1px solid #273449;border-radius:10px;max-height:210px;overflow:auto;display:flex;flex-direction:column}.itp-list-item{display:flex;align-items:center;gap:7px;padding:6px 9px;border-bottom:1px solid #162033;font-size:12px}.itp-list-item:last-child{border-bottom:none}.itp-pill{display:inline-block;padding:2px 7px;border-radius:999px;background:#1e293b;border:1px solid #334155;color:#cbd5e1;font-size:10px}.itp-bigcheck{display:flex;align-items:center;gap:12px;background:#0b1020;border:1px solid #334155;border-radius:12px;padding:13px 14px}.itp-bigcheck input{width:22px;height:22px;accent-color:#22c55e}.itp-bigcheck strong{font-size:15px}.itp-preview{min-height:118px;color:#93c5fd;background:#080d19;border-color:#273449;font-size:13px}.itp-disabled{opacity:.5}.itp-two{display:grid;grid-template-columns:1fr 1fr;gap:10px}@media(max-width:1050px){.itp-two{grid-template-columns:1fr}}
`;
    document.head.appendChild(s);
}

function stopComfyEvents(el){
    // Important: do NOT use capture:true here.
    // Capture-phase stopPropagation on the DOM widget root can prevent child controls
    // such as the Open APP button from receiving their own click events in SpaghUI.
    const events=["pointerdown","pointerup","mousedown","mouseup","click","dblclick","wheel","contextmenu","keydown","keyup","input","change"];
    const stop=e=>e.stopPropagation();
    for(const ev of events) el.addEventListener(ev,stop,{capture:false});
}
function safeDirty(node){
    try{
        if(node && typeof node.setDirtyCanvas==="function") node.setDirtyCanvas(true,true);
        else if(app?.canvas && typeof app.canvas.setDirty==="function") app.canvas.setDirty(true,true);
    }catch(e){
        // SpaghUI can briefly expose nodes before the graph is fully initialized.
        // Avoid breaking the UI during workflow/image metadata restoration.
        console.debug("[ImageToPrompt Ollama] deferred dirty canvas", e);
    }
}
function debounce(fn,ms=250){let t;return(...args)=>{clearTimeout(t);t=setTimeout(()=>fn(...args),ms)}}
function escapeHtml(s){return String(s??"").replace(/[&<>'"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"}[c]))}
function randSeed(){return Math.floor(Math.random()*MAX_SEED)}
function parseSerializedObject(raw){
    if(raw==null)return null;
    if(typeof raw==="object"&&!Array.isArray(raw))return Object.keys(raw).length?raw:null;
    if(typeof raw!=="string")return null;
    const txt=raw.trim(); if(!txt||txt==="{}")return null;
    try{const p=JSON.parse(txt);return p&&typeof p==="object"&&!Array.isArray(p)&&Object.keys(p).length?p:null}catch{return null}
}
function readSerializedObject(node, info, propObjectName, propJsonName, widgetName){
    const widgets=node.widgets||[]; const idx=widgets.findIndex(w=>w.name===widgetName);
    const candidates=[info?.properties?.[propObjectName],info?.properties?.[propJsonName],node.properties?.[propObjectName],node.properties?.[propJsonName],idx>=0?info?.widgets_values?.[idx]:undefined,idx>=0?node.widgets_values?.[idx]:undefined,idx>=0?widgets[idx]?.value:undefined];
    for(const raw of candidates){const p=parseSerializedObject(raw); if(p)return p}
    return null;
}
function hideWidget(w){
    if(!w)return; w.hidden=true; w.disabled=false; w.type="hidden"; w.options=w.options||{}; w.options.hidden=true; w.computeSize=()=>[0,-4]; w.draw=()=>{};
}
function setWidgetValue(node,w,value){
    if(!w)return; w.value=value; const idx=node.widgets?.indexOf(w)??-1; if(idx>=0){node.widgets_values=node.widgets_values||[]; node.widgets_values[idx]=value;}
}
function connectedImageCount(node){
    const inp=node.inputs?.find(i=>i.name==="image_1");
    return inp&&inp.link!=null ? 1 : 0;
}
function sanitizeState(s={}){
    const out = {
        version:1,
        customRoot:String(s.customRoot??""),
        useBatchFolder:!!s.useBatchFolder,
        batchFolderPath:String(s.batchFolderPath||DEFAULT_BATCH_FOLDER),
        batchRecursive:!!s.batchRecursive,
        batchMaxImages:String(s.batchMaxImages??"50"),
        batchExtensions:String(Array.isArray(s.batchExtensions)?s.batchExtensions.join(","):s.batchExtensions||"png,jpg,jpeg,webp"),
        processingMode:"single",
        scannedFiles:Array.isArray(s.scannedFiles)?s.scannedFiles.slice(0,200):[],
        scannedCount:Number(s.scannedCount||0),
    };
    return out;
}
function sanitizeSettings(s={}){return{
    version:1,
    enabled:!!s.enabled,
    url:String(s.url||DEFAULT_URL),
    model:String(s.model||""),
    apiMode:String(s.apiMode||"auto"),
    temperature:String(s.temperature??"0.3"),
    maxTokens:String(s.maxTokens??"512"),
    keepAlive:String(s.keepAlive||"5m"),
    timeoutSec:String(s.timeoutSec??"300"),
    seedMode:String(s.seedMode||"off"),
    seedValue:String(s.seedValue??"0"),
    retryIfUnchanged:s.retryIfUnchanged!==false,
    fallbackOnEmpty:s.fallbackOnEmpty!==false,
    fallbackMode:String(s.fallbackMode||"return_empty"),
    systemPrompt:String(s.systemPrompt||DEFAULT_SYSTEM),
    instruction:String(s.instruction||DEFAULT_INSTRUCTION),
    models:Array.isArray(s.models)?s.models:[],
    presets:Array.isArray(s.presets)?s.presets:[],
    presetName:String(s.presetName||""),
    presetsFolder:String(s.presetsFolder||""),
    status:String(s.status||"Idle"),
}}

function initNode(){
    const node=this;
    let wState=node.widgets?.find(w=>w.name==="vision_state_json")||node.addWidget("text","vision_state_json","{}",()=>{}, {hidden:true});
    let wSettings=node.widgets?.find(w=>w.name==="vision_settings_json")||node.addWidget("text","vision_settings_json","{}",()=>{}, {hidden:true});
    let wUseBatch=node.widgets?.find(w=>w.name==="use_batch_folder");
    let wBatchPath=node.widgets?.find(w=>w.name==="batch_folder_path");
    [wState,wSettings,wUseBatch,wBatchPath].forEach(hideWidget);

    let state=sanitizeState({
        useBatchFolder:!!wUseBatch?.value,
        batchFolderPath:String(wBatchPath?.value||DEFAULT_BATCH_FOLDER),
    });
    let settings=sanitizeSettings({});
    let appDom=null;
    let activeTab="source";
    let comfyRoot="";

    const mini=document.createElement("div");
    mini.className="itp-node-root";
    mini.innerHTML=`
        <div class="itp-node-top"><div class="itp-node-title">🖼️ ImageToPrompt Ollama</div><button class="itp-node-open">Open APP</button></div>
        <label class="itp-node-row"><input class="itp-node-check itp-mini-batch" type="checkbox"><span class="itp-node-label">Use batch folder</span></label>
        <div class="itp-node-row"><span class="itp-node-label">Folder</span><input class="itp-node-input itp-mini-path" value="${escapeHtml(DEFAULT_BATCH_FOLDER)}"></div>
        <div class="itp-node-preview">Vision prompt output appears after SpaghUI run.</div>
        <div class="itp-node-footer"><span class="itp-node-status">Vision OFF</span></div>
    `;
    node.addDOMWidget("image_to_prompt_ollama_compact_ui","div",mini,{});
    node.size=[420,220];
    stopComfyEvents(mini);

    const miniOpen=mini.querySelector(".itp-node-open");
    const miniBatch=mini.querySelector(".itp-mini-batch");
    const miniPath=mini.querySelector(".itp-mini-path");
    const miniPreview=mini.querySelector(".itp-node-preview");
    const miniStatus=mini.querySelector(".itp-node-status");

    const triggerOpen=e=>{
        if(e){ e.preventDefault(); e.stopPropagation(); }
        try{ openApp(); }catch(err){ console.error("[ImageToPrompt Ollama] Open APP failed:", err); alert(`ImageToPrompt Ollama APP failed to open:\n${err?.message||err}`); }
    };
    miniOpen.addEventListener("click",triggerOpen);
    miniOpen.addEventListener("pointerup",triggerOpen);
    miniOpen.onclick=triggerOpen;
    miniBatch.addEventListener("change",()=>{state.useBatchFolder=miniBatch.checked;sync();});
    miniPath.addEventListener("input",debounce(()=>{state.batchFolderPath=miniPath.value;sync();},250));

    const oldConn=node.onConnectionsChange;
    node.onConnectionsChange=function(...args){if(oldConn)oldConn.apply(this,args);updateMini(); if(appDom)renderApp();};

    api.fetchApi("/orion4d/metaprompt/vision_comfy_root").then(r=>r.json()).then(d=>{
        comfyRoot=d.root||"";
        if(!state.batchFolderPath) state.batchFolderPath=d.vision_inputs||DEFAULT_BATCH_FOLDER;
        if(appDom)renderApp();
    }).catch(()=>{});

    function updateMini(){
        miniBatch.checked=!!state.useBatchFolder;
        miniPath.value=state.batchFolderPath||DEFAULT_BATCH_FOLDER;
        const conn=connectedImageCount(node);
        const source=state.useBatchFolder?`Batch folder ON · ${state.scannedCount||0} scanned`:(conn?"1 connected image":"No image connected");
        const enabled=settings.enabled?"Vision ON":"Vision OFF";
        miniStatus.textContent=`${source} · ${enabled}`;
        miniPreview.textContent=state.useBatchFolder
            ? `Batch folder: ${state.batchFolderPath||DEFAULT_BATCH_FOLDER}`
            : (conn?"One image connected. Ready for image-to-prompt.":"Connect one image or enable batch folder.");
    }
    function sync(){
        state=sanitizeState(state); settings=sanitizeSettings(settings);
        const stateJson=JSON.stringify(state);
        const settingsJson=JSON.stringify(settings);
        [wState,wSettings,wUseBatch,wBatchPath].forEach(hideWidget);
        setWidgetValue(node,wState,stateJson);
        setWidgetValue(node,wSettings,settingsJson);
        setWidgetValue(node,wUseBatch,!!state.useBatchFolder);
        setWidgetValue(node,wBatchPath,state.batchFolderPath||DEFAULT_BATCH_FOLDER);
        node.properties=node.properties||{};
        node.properties.vision_state=state;
        node.properties.vision_state_json=stateJson;
        node.properties.vision_settings=settings;
        node.properties.vision_settings_json=settingsJson;
        updateMini();
        safeDirty(node);
    }
    const syncDebounced=debounce(sync,250);
    node._itpBeforeQueue=()=>{
        if(settings.seedMode==="randomize") settings.seedValue=String(randSeed());
        sync();
    };
    node._itpRestoreState=(s)=>{state=sanitizeState({...state,...s});sync();};
    node._itpRestoreSettings=(s)=>{settings=sanitizeSettings({...settings,...s});sync();};

    async function refreshModels(){
        settings.status="Fetching models..."; if(appDom)renderApp();
        try{
            const res=await api.fetchApi(`/orion4d/metaprompt/vision_models?url=${encodeURIComponent(settings.url||DEFAULT_URL)}`);
            const models=await res.json();
            if(!res.ok)throw new Error(models.error||"Model refresh failed");
            settings.models=Array.isArray(models)?models:[];
            if(settings.models.length&&!settings.models.includes(settings.model))settings.model=settings.models[0];
            settings.status=`${settings.models.length} model(s)`;
        }catch(e){settings.status=`Error: ${e.message||e}`;}
        sync(); if(appDom)renderApp();
    }
    async function refreshPresets(){
        try{const res=await api.fetchApi("/orion4d/metaprompt/vision_presets");const d=await res.json();settings.presets=d.presets||[];settings.presetsFolder=d.folder||"";}catch(e){console.warn(e)}
        sync(); if(appDom)renderApp();
    }
    async function loadPreset(){
        if(!settings.presetName)return;
        const res=await api.fetchApi(`/orion4d/metaprompt/vision_preset?name=${encodeURIComponent(settings.presetName)}`);
        const d=await res.json(); if(!res.ok){alert(d.error||"Preset load failed");return;}
        settings=sanitizeSettings({...settings,...d,presets:settings.presets,presetsFolder:settings.presetsFolder,presetName:settings.presetName});
        sync(); renderApp();
    }
    async function savePreset(){
        const name=appDom?.presetName?.value?.trim()||settings.presetName||"Vision preset";
        const res=await api.fetchApi("/orion4d/metaprompt/vision_preset_save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name,settings:sanitizeSettings(settings)})});
        const d=await res.json(); if(!res.ok){alert(d.error||"Preset save failed");return;}
        settings.presetName=d.name||name; await refreshPresets();
    }
    async function deletePreset(){
        if(!settings.presetName)return;
        if(!confirm(`Delete preset "${settings.presetName}"?`))return;
        const res=await api.fetchApi("/orion4d/metaprompt/vision_preset_delete",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({name:settings.presetName})});
        const d=await res.json(); if(!res.ok){alert(d.error||"Preset delete failed");return;}
        settings.presetName=""; await refreshPresets();
    }
    async function scanFolder(){
        try{
            const q=new URLSearchParams({path:state.batchFolderPath||DEFAULT_BATCH_FOLDER,root:state.customRoot||"",recursive:String(!!state.batchRecursive),max:String(state.batchMaxImages||50),extensions:String(state.batchExtensions||"png,jpg,jpeg,webp")});
            const res=await api.fetchApi(`/orion4d/metaprompt/vision_scan_folder?${q}`); const d=await res.json();
            if(!res.ok)throw new Error(d.error||"Scan failed");
            state.scannedFiles=d.files||[]; state.scannedCount=d.count||0;
        }catch(e){alert(e.message||e); state.scannedFiles=[]; state.scannedCount=0;}
        sync(); renderApp();
    }

    function openApp(){
        if(appDom){appDom.backdrop.style.display="flex";renderApp();return;}
        const backdrop=document.createElement("div");
        backdrop.className="itp-backdrop";
        backdrop.innerHTML=`
            <div class="itp-panel" tabindex="-1">
                <div class="itp-header"><div class="itp-title">🖼️ ImageToPrompt Ollama <span class="itp-subtitle">Ollama vision prompt builder</span></div><button class="itp-btn primary itp-saveclose">Save & Close</button><button class="itp-close" title="Close">×</button></div>
                <div class="itp-body"><div class="itp-left"></div><div class="itp-right"></div></div>
            </div>`;
        document.body.appendChild(backdrop); stopComfyEvents(backdrop);
        appDom={backdrop,panel:backdrop.querySelector(".itp-panel"),left:backdrop.querySelector(".itp-left"),right:backdrop.querySelector(".itp-right")};
        backdrop.querySelector(".itp-saveclose").addEventListener("click",()=>{sync();backdrop.style.display="none";});
        backdrop.querySelector(".itp-close").addEventListener("click",()=>{sync();backdrop.style.display="none";});
        backdrop.addEventListener("click",e=>{if(e.target===backdrop){sync();backdrop.style.display="none";}});
        refreshPresets(); try{ renderApp(); }catch(e){ console.error("[ImageToPrompt Ollama] render failed:",e); alert(`ImageToPrompt Ollama render failed:\n${e?.message||e}`); }
    }

    function renderLeft(){
        if(!appDom)return;
        const conn=connectedImageCount(node);
        appDom.left.innerHTML=`
            <div class="itp-card"><div class="itp-card-head">Source status</div><div class="itp-card-body">
                <div class="itp-row"><span class="itp-label">Image</span><span class="itp-pill">${conn?"connected":"empty"}</span></div>
                <div class="itp-info">Connect one image, or activate batch folder.</div>
            </div></div>
            <div class="itp-card"><div class="itp-card-head">Current output mode</div><div class="itp-card-body">
                <div class="itp-info">${state.useBatchFolder?"Batch folder mode has priority over the connected image.":"Single connected image input is used."}</div>
                <textarea class="itp-textarea itp-preview" readonly>${state.useBatchFolder?`Batch folder: ${state.batchFolderPath}
Scanned images: ${state.scannedCount||0}`:`Connected image: ${conn?"yes":"no"}
Processing mode: single image caption`}</textarea>
            </div></div>`;
    }

    function renderApp(){
        if(!appDom)return;
        renderLeft();
        appDom.right.innerHTML=`<div class="itp-tabs"><button class="itp-tab ${activeTab==="source"?"active":""}" data-tab="source">Source</button><button class="itp-tab ${activeTab==="vision"?"active":""}" data-tab="vision">Ollama Vision</button></div><div class="itp-pane"></div>`;
        appDom.right.querySelectorAll(".itp-tab").forEach(btn=>btn.addEventListener("click",()=>{activeTab=btn.dataset.tab;renderApp();}));
        const pane=appDom.right.querySelector(".itp-pane");
        if(activeTab==="source") renderSourcePane(pane); else renderVisionPane(pane);
    }

    function renderSourcePane(pane){
        const conn=connectedImageCount(node);
        pane.innerHTML=`
            <div class="itp-card"><div class="itp-card-head">Batch folder</div><div class="itp-card-body">
                <label class="itp-bigcheck"><input class="itp-use-batch" type="checkbox" ${state.useBatchFolder?"checked":""}><strong>Use batch folder</strong></label>
                ${state.useBatchFolder?`<div class="itp-warning">Batch folder mode is active. The connected image input is ignored.</div>`:""}
                <div class="itp-row"><span class="itp-label">Folder path</span><input class="itp-input flex itp-batch-path itp-mono" value="${escapeHtml(state.batchFolderPath)}"></div>
                <div class="itp-row wrap"><label class="itp-row"><input class="itp-recursive" type="checkbox" ${state.batchRecursive?"checked":""}> <span class="itp-label">Recursive</span></label><span class="itp-label">Max images</span><input class="itp-input itp-max" style="width:90px" value="${escapeHtml(state.batchMaxImages)}"><span class="itp-label">Extensions</span><input class="itp-input itp-exts" style="width:190px" value="${escapeHtml(state.batchExtensions)}"><button class="itp-btn itp-scan">Scan folder</button></div>
                <div class="itp-list">${(state.scannedFiles||[]).length?state.scannedFiles.map((f,i)=>`<div class="itp-list-item"><span class="itp-pill">${i+1}</span><span>${escapeHtml(f.name||f.path_token||"")}</span></div>`).join(""):`<div class="itp-list-item">No folder scan yet.</div>`}</div>
            </div></div>
            <div class="itp-card"><div class="itp-card-head">Processing mode</div><div class="itp-card-body">
                <div class="itp-row"><span class="itp-label">Mode</span><span class="itp-pill">Single image caption</span><span class="itp-pill">${conn?"1 connected image":"no connected image"}</span></div>
                <div class="itp-info">v18 keeps this node intentionally simple: one connected IMAGE input, one vision request. Multi-image merge was removed because it is slow and unreliable with local vision models.</div>
            </div></div>`;
        pane.querySelector(".itp-use-batch").addEventListener("change",e=>{state.useBatchFolder=e.target.checked;sync();renderApp();});
        pane.querySelector(".itp-batch-path").addEventListener("input",debounce(e=>{state.batchFolderPath=e.target.value;sync();},200));
        pane.querySelector(".itp-recursive").addEventListener("change",e=>{state.batchRecursive=e.target.checked;sync();});
        pane.querySelector(".itp-max").addEventListener("input",debounce(e=>{state.batchMaxImages=e.target.value;sync();},200));
        pane.querySelector(".itp-exts").addEventListener("input",debounce(e=>{state.batchExtensions=e.target.value;sync();},200));
        pane.querySelector(".itp-scan").addEventListener("click",scanFolder);
    }

    function renderVisionPane(pane){
        const modelOptions=[`<option value="">No model loaded</option>`].concat((settings.models||[]).map(m=>`<option value="${escapeHtml(m)}" ${settings.model===m?"selected":""}>${escapeHtml(m)}</option>`)).join("");
        const presetOptions=[`<option value="">Select preset...</option>`].concat((settings.presets||[]).map(p=>`<option value="${escapeHtml(p)}" ${settings.presetName===p?"selected":""}>${escapeHtml(p)}</option>`)).join("");
        pane.innerHTML=`
            <div class="itp-card"><div class="itp-card-head">Image-to-prompt generation</div><div class="itp-card-body">
                <label class="itp-bigcheck"><input class="itp-enable" type="checkbox" ${settings.enabled?"checked":""}><strong>Enable image-to-prompt on SpaghUI run</strong></label>
                ${settings.enabled?`<div class="itp-ok">Vision generation is enabled. The node calls Ollama during SpaghUI run.</div>`:`<div class="itp-warning">Vision generation is disabled. The node outputs an empty prompt.</div>`}
            </div></div>
            <div class="itp-card"><div class="itp-card-head">Preset folder</div><div class="itp-card-body">
                <div class="itp-row wrap"><span class="itp-label">Preset</span><select class="itp-select itp-preset">${presetOptions}</select><input class="itp-input itp-preset-name" placeholder="Preset name" value="${escapeHtml(settings.presetName)}"><button class="itp-btn itp-load">Load</button><button class="itp-btn primary itp-save">Save</button><button class="itp-btn danger itp-delete">Delete</button><button class="itp-btn itp-refresh-presets">Refresh</button></div>
                <div class="itp-info">Presets are stored in <code>Orion4D_MetaPrompt/vision_presets</code>. They save vision/Ollama settings only, never images or folder paths.</div>
                <div class="itp-info itp-mono">${escapeHtml(settings.presetsFolder||"")}</div>
            </div></div>
            <div class="itp-card"><div class="itp-card-head">Connection and model</div><div class="itp-card-body">
                <div class="itp-row"><span class="itp-label">URL</span><input class="itp-input flex itp-url itp-mono" value="${escapeHtml(settings.url)}"><button class="itp-btn itp-refresh-models">Refresh models</button><span class="itp-pill">${escapeHtml(settings.status||"Idle")}</span></div>
                <div class="itp-row wrap"><span class="itp-label">Model</span><select class="itp-select itp-model">${modelOptions}</select><span class="itp-label">API mode</span><select class="itp-select itp-api"><option value="auto" ${settings.apiMode==="auto"?"selected":""}>Auto: Generate → Chat</option><option value="chat" ${settings.apiMode==="chat"?"selected":""}>Chat API</option><option value="generate" ${settings.apiMode==="generate"?"selected":""}>Generate API</option></select></div>
                <div class="itp-row wrap"><span class="itp-label">Temperature</span><input class="itp-input itp-temp" style="width:90px" value="${escapeHtml(settings.temperature)}"><span class="itp-label">Max tokens</span><input class="itp-input itp-maxtok" style="width:100px" value="${escapeHtml(settings.maxTokens)}"><span class="itp-label">Keep alive</span><input class="itp-input itp-keep" style="width:90px" value="${escapeHtml(settings.keepAlive)}"><span class="itp-label">Timeout</span><input class="itp-input itp-timeout" style="width:90px" value="${escapeHtml(settings.timeoutSec)}"></div>
                <div class="itp-row wrap"><span class="itp-label">Vision seed</span><select class="itp-select itp-seed-mode"><option value="off" ${settings.seedMode==="off"?"selected":""}>Off</option><option value="fixed" ${settings.seedMode==="fixed"?"selected":""}>Fixed</option><option value="randomize" ${settings.seedMode==="randomize"?"selected":""}>Randomize</option></select><input class="itp-input itp-seed" style="width:140px" value="${escapeHtml(settings.seedValue)}"><button class="itp-btn itp-dice">🎲</button><label class="itp-row"><input class="itp-retry" type="checkbox" ${settings.retryIfUnchanged?"checked":""}> <span class="itp-label">Retry if empty</span></label><label class="itp-row"><input class="itp-fallback" type="checkbox" ${settings.fallbackOnEmpty?"checked":""}> <span class="itp-label">Fallback if empty</span></label></div>
                <div class="itp-row"><span class="itp-label">Fallback mode</span><select class="itp-select itp-fallback-mode"><option value="return_empty" ${settings.fallbackMode==="return_empty"?"selected":""}>Return empty</option><option value="generic_caption" ${settings.fallbackMode==="generic_caption"?"selected":""}>Return generic caption</option><option value="source_placeholder" ${settings.fallbackMode==="source_placeholder"?"selected":""}>Return placeholder</option></select></div><div class="itp-info">v18 uses one connected image only. The official <code>ollama</code> Python client is used first, then raw HTTP fallback. Recommended for faithful captioning: Temperature 0.2–0.4, seed Off.</div>
            </div></div>
            <div class="itp-card"><div class="itp-card-head">Prompt engineering</div><div class="itp-card-body">
                <div class="itp-label">System prompt</div><textarea class="itp-textarea flex itp-system" rows="5">${escapeHtml(settings.systemPrompt)}</textarea>
                <div class="itp-label">Vision instruction</div><textarea class="itp-textarea flex itp-instruction" rows="6">${escapeHtml(settings.instruction)}</textarea>
            </div></div>`;
        pane.querySelector(".itp-enable").addEventListener("change",e=>{settings.enabled=e.target.checked;sync();renderApp();});
        pane.querySelector(".itp-preset").addEventListener("change",e=>{settings.presetName=e.target.value;sync();renderApp();});
        appDom.presetName=pane.querySelector(".itp-preset-name");
        appDom.presetName.addEventListener("input",debounce(e=>{settings.presetName=e.target.value;sync();},200));
        pane.querySelector(".itp-load").addEventListener("click",loadPreset);
        pane.querySelector(".itp-save").addEventListener("click",savePreset);
        pane.querySelector(".itp-delete").addEventListener("click",deletePreset);
        pane.querySelector(".itp-refresh-presets").addEventListener("click",refreshPresets);
        pane.querySelector(".itp-refresh-models").addEventListener("click",refreshModels);
        pane.querySelector(".itp-url").addEventListener("input",debounce(e=>{settings.url=e.target.value;sync();},200));
        pane.querySelector(".itp-model").addEventListener("change",e=>{settings.model=e.target.value;sync();});
        pane.querySelector(".itp-api").addEventListener("change",e=>{settings.apiMode=e.target.value;sync();});
        pane.querySelector(".itp-temp").addEventListener("input",debounce(e=>{settings.temperature=e.target.value;sync();},200));
        pane.querySelector(".itp-maxtok").addEventListener("input",debounce(e=>{settings.maxTokens=e.target.value;sync();},200));
        pane.querySelector(".itp-keep").addEventListener("input",debounce(e=>{settings.keepAlive=e.target.value;sync();},200));
        pane.querySelector(".itp-timeout").addEventListener("input",debounce(e=>{settings.timeoutSec=e.target.value;sync();},200));
        pane.querySelector(".itp-seed-mode").addEventListener("change",e=>{settings.seedMode=e.target.value;sync();});
        pane.querySelector(".itp-seed").addEventListener("input",debounce(e=>{settings.seedValue=e.target.value;sync();},200));
        pane.querySelector(".itp-dice").addEventListener("click",()=>{settings.seedValue=String(randSeed());sync();renderApp();});
        pane.querySelector(".itp-retry").addEventListener("change",e=>{settings.retryIfUnchanged=e.target.checked;sync();});
        pane.querySelector(".itp-fallback").addEventListener("change",e=>{settings.fallbackOnEmpty=e.target.checked;sync();});
        pane.querySelector(".itp-fallback-mode").addEventListener("change",e=>{settings.fallbackMode=e.target.value;sync();});
        pane.querySelector(".itp-system").addEventListener("input",debounce(e=>{settings.systemPrompt=e.target.value;sync();},200));
        pane.querySelector(".itp-instruction").addEventListener("input",debounce(e=>{settings.instruction=e.target.value;sync();},200));
    }

    sync();
}
// --- END OF FILE image_to_prompt_ollama.js ---

export const replaceFields = true;
export function render(panel, context) {
  ensureCSS();
  const node = makeProxy(panel, context);
  initNode.call(node);
  try { node._itpRestoreState(JSON.parse(context.params.vision_state_json || "{}")); } catch {}
  try { node._itpRestoreSettings(JSON.parse(context.params.vision_settings_json || "{}")); } catch {}
  node.activate();
}
