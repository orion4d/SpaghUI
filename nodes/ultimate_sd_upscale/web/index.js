export function render(panel, context) {
 let alive = true;
 context.onDispose(() => { alive = false; });
 const row = document.createElement("div");
 row.style.cssText = "display:flex;gap:4px;margin:5px 0";
 const select = document.createElement("select");
 select.style.cssText = "flex:1;min-width:0";
 select.setAttribute("aria-label", "Upscale model file");
 const browse = document.createElement("button");
 browse.type = "button"; browse.textContent = "Browse...";
 const refresh = document.createElement("button");
 refresh.type = "button"; refresh.textContent = "↻"; refresh.title = "Refresh upscale models";
 const hint = document.createElement("div");
 hint.style.cssText = "font-size:11px;opacity:.8;overflow-wrap:anywhere";
 hint.setAttribute("role", "status");
 row.append(select, browse, refresh); panel.append(row, hint);
 async function post(url, body = {}) {
  const response = await fetch(url, {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const value = await response.json(); if (!response.ok) throw new Error(value.error); return value;
 }
 async function list() {
  try {
   const {files} = await post("/api/ultimate-sd-upscale/models"); if (!alive) return;
   const current = context.getParams().upscale_model || "";
   select.replaceChildren();
   const choices = [["","Lanczos (no upscale model)"], ...files.map(path => [path,path.split("/").at(-1)])];
   if (current && !files.includes(current)) choices.push([current,current.split(/[\\/]/).at(-1)]);
   for (const [value,label] of choices) { const option = document.createElement("option"); option.value=value;option.textContent=label;select.append(option); }
   select.value=current;select.disabled=context.isConnected("upscale_model");
   hint.textContent="Initial upscale model (optional). Use Upscale by = 1 to refine an already upscaled image.";
  } catch (error) { if (alive) hint.textContent=error.message; }
 }
 select.onchange=()=>context.setParam("upscale_model",select.value);
 browse.onclick=async()=>{
  browse.disabled=true;
  try { const result=await post("/api/ultimate-sd-upscale/pick",{path:context.getParams().upscale_model});if(alive&&result.path)context.setParam("upscale_model",result.path); }
  catch(error){if(alive)hint.textContent=error.message;}
  finally{if(alive)browse.disabled=false;}
 };
 refresh.onclick=list;
 for(const event of ["pointerdown","wheel","dblclick"])panel.addEventListener(event,event=>event.stopPropagation());
 list();
}
