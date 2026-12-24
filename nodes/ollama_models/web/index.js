export function render(panel, context) {
  let alive = true;
  const box = document.createElement("div");
  box.style.cssText = "display:flex;gap:5px;margin:5px 0";
  const select = document.createElement("select");
  select.style.cssText = "flex:1;min-width:0";
  select.setAttribute("aria-label","Ollama installed model");
  const refresh = document.createElement("button");
  refresh.type="button";refresh.textContent="↻";refresh.title="Refresh models";
  const hint=document.createElement("div");hint.style.cssText="font-size:11px;opacity:.8";
  hint.setAttribute("role","status");
  box.append(select,refresh);panel.append(box,hint);
  select.disabled=context.isConnected("model");
  context.onDispose(()=>{alive=false;});
  for(const event of ["pointerdown","wheel","dblclick"]) panel.addEventListener(event,e=>e.stopPropagation());
  async function list(){
    hint.textContent="Reading Ollama models...";
    try{
      const response=await fetch("/api/ollama-models/list",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({host:context.getParams().host})});
      const data=await response.json();if(!response.ok)throw new Error(data.error);
      if(!alive)return;
      const current=context.getParams().model||"";
      const names=data.models.map(m=>m.name||m.model);
      select.replaceChildren();
      const entries=[...new Set(["",...names,...(current?[current]:[])])];
      for(const name of entries){const option=document.createElement("option");option.value=name;option.textContent=name||"Choose installed model";select.append(option);}
      select.value=current;hint.textContent=names.length+" installed model(s)";
    }catch(error){if(alive)hint.textContent=error.message;}
  }
  if (["ollama_generate","ollama_load_model","ollama_model_info","ollama_models"].includes(context.type)) {
    const get=document.createElement("button");
    get.type="button";get.textContent="Get model…";
    get.disabled=select.disabled;
    box.insertBefore(get,refresh);
    get.onclick=async()=>{
      const {host,model}=context.getParams();
      const tag=window.prompt("Ollama model name and tag",model || "")?.trim();
      if(!tag || !window.confirm("Download "+tag+" via Ollama at "+host+"? This can use several GB."))return;
      get.disabled=refresh.disabled=select.disabled=true;
      hint.textContent="Downloading "+tag+" via Ollama…";
      try {
        const response=await fetch("/api/ollama-models/pull",{method:"POST",headers:{"Content-Type":"application/json"},
          body:JSON.stringify({host,model:tag,confirmed:true})});
        const data=await response.json();
        if(!response.ok || data.error)throw new Error(data.error || "Download failed");
        if(!alive || context.getParams().host!==host)return;
        if(context.getParams().model===model && !context.isConnected("model"))context.setParam("model",tag);
        if(alive)await list();
      }catch(error){if(alive)hint.textContent=error.message;}
      finally{if(alive){refresh.disabled=false;get.disabled=select.disabled=context.isConnected("model");}}
    };
  }
  refresh.onclick=list;
  select.onchange=()=>context.setParam("model",select.value);
  list();
}
