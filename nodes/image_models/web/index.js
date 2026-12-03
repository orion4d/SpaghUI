export const hiddenFields=["transformer_path","text_encoder_path","vae_path"];
export function render(panel,context){
 if(context.type!=="flux_klein")return;
 let alive=true, listingRevision=0;
 let currentVariant=context.getParams().variant;
 context.onDispose(()=>{alive=false;});
 const kind={flux_klein:"klein"}[context.type];
 const hint=document.createElement("div");hint.setAttribute("role","status");
 hint.style.cssText="font-size:11px;opacity:.8;margin:5px 0;overflow-wrap:anywhere";
 const controls=[];
 async function post(url,body){
  const response=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data=await response.json();if(!response.ok)throw new Error(data.error);return data;
 }
 for(const [key,label] of [["transformer_path","Model"],["text_encoder_path","Text encoder"],["vae_path","VAE"]]){
  const title=document.createElement("label");title.textContent=label;title.style.cssText="font-size:12px;display:block;margin-top:5px";
  const row=document.createElement("div");row.style.cssText="display:flex;gap:4px";
  const select=document.createElement("select");select.style.cssText="flex:1;min-width:0";select.setAttribute("aria-label",label+" file");
  const browse=document.createElement("button");browse.type="button";browse.textContent="Browse...";
  const input=document.createElement("input");input.type="text";input.placeholder=label+" path (optional)";
  input.style.cssText="width:100%;font-size:11px;min-width:0;margin-top:3px";
  input.value=context.getParams()[key]||"";input.setAttribute("aria-label",label+" path");
  select.onchange=()=>context.setParam(key,select.value);input.onchange=()=>context.setParam(key,input.value.trim());
  browse.onclick=async()=>{browse.disabled=true;try{const value=await post("/api/image-models/pick",{path:context.getParams()[key]||""});if(alive&&value.path)context.setParam(key,value.path);}catch(e){if(alive)hint.textContent=e.message;}finally{if(alive)browse.disabled=false;}};
  row.append(select,browse);panel.append(title,row,input);controls.push({key,select});
 }
 const release=document.createElement("button");release.type="button";release.textContent="Release image models";
 release.onclick=async()=>{try{await post("/api/image-models/release",{});if(alive)hint.textContent="Models released.";}catch(e){if(alive)hint.textContent=e.message;}};
 const refresh=document.createElement("button");refresh.type="button";refresh.textContent="Refresh files";
 panel.append(hint,refresh,release);
 for(const event of ["pointerdown","wheel","dblclick"])panel.addEventListener(event,e=>e.stopPropagation());
 async function list(){
  const revision=++listingRevision;
  try{
   const params=context.getParams(),data=await post("/api/image-models/files",{kind,variant:params.variant});if(!alive||revision!==listingRevision)return;
   for(const {key,select} of controls){
    const current=params[key]||"";select.replaceChildren();
    const options=[["","Auto: "+data.defaults[key].split("/").at(-1)],...data.files[key].map(n=>[n,n.split("/").at(-1)])];
    if(current&&!data.files[key].includes(current))options.push([current,current.split(/[\\/]/).at(-1)]);
    for(const [value,label]of options){const option=document.createElement("option");option.value=value;option.textContent=label;select.append(option);}
    select.value=current;
   }
   hint.textContent="Local checkpoints • "+(kind==="moss"?"SFT: 40 steps, CFG 3":kind==="klein"?"Distilled: 4 steps, CFG 1":kind==="zimage"?"Turbo: 9 steps / CFG 0; Base: 28 / CFG 4":"Turbo: 8 steps / CFG 1; Standard: 28 / CFG 4");
  }catch(error){if(alive)hint.textContent=error.message;}
 }
 const timer=setInterval(()=>{const variant=context.getParams().variant;if(variant!==currentVariant){currentVariant=variant;list();}},300);
 context.onDispose(()=>clearInterval(timer));
 refresh.onclick=list;list();
}
