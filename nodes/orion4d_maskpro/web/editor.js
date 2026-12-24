import { createSamSelection } from "./sam-selection.js";
import { loadInputs, paintBuffer, loadImage } from "./images.js";
// Orion4D MaskPro — Editor (full, with: 2048px brush, custom PNG transparency+rotation,
// brush grid picker, hand tool, magic wand, wheel zoom at cursor, undo/redo,
// global tools, BiRefNet and SAM 3.1 cutout panel, export opaque PNG).
(() => {

  // ---------- helpers
  const $ = (id)=>document.getElementById(id);
  const {t:translate,message}=window.MaskProI18n;
  const qs=(s,r=document)=>r.querySelector(s);
  const qsa=(s,r=document)=>Array.from(r.querySelectorAll(s));
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  const lerp=(a,b,t)=>a+(b-a)*t;


  // ---------- DOM
  const canImg=$("img"), canOv=$("overlay");
  const ctxI=canImg.getContext("2d",{willReadFrequently:true});
  const ctxO=canOv.getContext("2d",{willReadFrequently:true});
  const appMain=$("app"), center=$("center"), stageOuter=$("stageOuter"), stage=$("stage");
  const resizer=$("resizer"), statusEl=$("status");
  const toolPalette=$("toolPalette"), rightbar=$("toolSettings");

  // top global bar
  const zoomEl=$("zoom"), zoomSlider=$("zoomSlider"), maskOnlyEl=$("maskOnly");
  const minZoom=+zoomEl.min/100, maxZoom=+zoomEl.max/100;
  const outline=window.createMaskProOutline(center,canOv);
  const clearBtn=$("clear"), clearSelectionBtn=$("clearSelection"), fillSelectionBtn=$("fillSelection"), invertBtn=$("invert"), exportBtn=$("export"), saveBtn=$("saveClose");
  const applyBlurBtn=$("applyBlur"), applySmoothBtn=$("applySmooth"), applyImgThresholdBtn=$("applyImgThreshold");
  const applyMaskThresholdBtn=$("applyMaskThreshold"), applyDilateBtn=$("applyDilate"), applyErodeBtn=$("applyErode");
  const aiToggle=$("aiToggle"), aiTools=$("aiTools"), aiEngine=$("aiEngine"), aiModelFile=$("aiModelFile"), aiKeepCurrentMask=$("aiKeepCurrentMask"), aiApply=$("aiApply"), aiStatus=$("aiStatus");

  // palette buttons
  const toolboxBtn=$("toolboxBtn"), eraseToggleBtn=$("eraseToggle");

  // brush & selection tools
  const brushSize=$("brush"), brushHard=$("hard"), brushOpacity=$("opacity"), brushSmooth=$("smooth");
  const brushSpacing=$("brushSpacing");
  const brushShapeRound=$("brushShapeRound"), shapeSquare=$("brushShapeSquare"), shapeCustom=$("brushShapeCustom"); brushSpacing.value = 1;
  const customRow=$("customBrushRow"), customRow2=$("customBrushRow2"), customRow3=$("customBrushRow3"), customRowPicker=$("customBrushRowPicker");
  const customList=$("customBrushList"), reloadBrush=$("reloadBrushes"), customName=$("customBrushName"), loadBrush=$("loadBrush");
  const customRot=$("customRot"), customRotVal=$("customRotVal"), openBrushGrid=$("openBrushGrid");
  const gridModal=$("brushGridModal"), gridClose=$("brushGridClose"), gridRefresh=$("brushGridRefresh"), gridWrap=$("brushGrid");
  const lassoAutofill=$("lassoAutofill"), polyAutofill=$("polyAutofill"), ellAutofill=$("ellAutofill"), ellCenter=$("ellCenter");
  const rectAutofill=$("rectAutofill"), rectCenter=$("rectCenter"), gradRadial=$("gradRadial");
  const wandAdd=$("wandAdd"), wandSub=$("wandSub");
  const selectionPrefixes={lasso:'lasso',poly:'poly',ellipse:'ell',rect:'rect'};
  function addSelection(){
    const prefix=selectionPrefixes[tool];
    return shiftHeld || (prefix && !$(prefix+'Autofill').checked && $(prefix+'Add').checked);
  }

  const sessionId = new URLSearchParams(location.search).get("session");
  const session = window.opener?.spaghMaskPro?.session(sessionId);

  // ---------- constants & state
  const BRUSH_MAX=2048, STROKE_MAX_OPACITY=255;
  let W=0, H=0, zoom=1, tool="brush", alphaBuf=null, currentSelection=null, hasActiveSelection=false;
  let drawing=false, panning=false, hHeld=false, ctrlHeld=false, altHeld=false, shiftHeld=false, qHeld=false, panStart={x:0,y:0,sl:0,st:0}, trackingMove=false;
  let movingSelection=false, moveSelStart={x:0,y:0};
  let cursorX=0, cursorY=0, lastX=null, lastY=null, startX=0, startY=0;
  const lassoPts=[], polyPts=[]; let polyActive=false; let curX=0, curY=0;
  let ERASE=false; const setEraseUI=()=>{eraseToggleBtn.classList.toggle('on',ERASE);$('brushPaint').classList.toggle('on',!ERASE);qs('[data-tool="brush"]').classList.toggle('erase-mode',ERASE);};

  let originalBackgroundImage = null;
  let strokeBuffer = null;
  let layerEditor = null, aiBusy = true;
  let samPreview=null, previewTimer=null, previewRevision=0;
  const samSelection=createSamSelection(canOv,()=>forceTool("sam"),msg=>message(aiStatus,msg),scheduleSamPreview);
  // history
  const undoStack=[], redoStack=[], MAX_HIST=50;
  const snapshot=()=>layerEditor ? layerEditor.snapshot() : new Uint8ClampedArray(alphaBuf);
  const restore=state=>{ if(layerEditor) layerEditor.restore(state); else alphaBuf.set(state); refreshOverlay(); };
  const pushHistory=()=>{ if(!alphaBuf) return; discardSamPreview(); undoStack.push(snapshot()); if(undoStack.length>MAX_HIST) undoStack.shift(); redoStack.length=0; };
  const undo=()=>{ if(!undoStack.length || drawing || aiBusy || layerEditor?.busy()) return; redoStack.push(snapshot()); restore(undoStack.pop()); };
  const redo=()=>{ if(!redoStack.length || drawing || aiBusy || layerEditor?.busy()) return; undoStack.push(snapshot()); restore(redoStack.pop()); };
  const pixelEditable=()=>!aiBusy && (!layerEditor || layerEditor.pixelEditable());
  const visibleMask=()=>layerEditor ? layerEditor.composite() : alphaBuf;

  // ---------- layout & drawing
  let stageOffsetX = 0;
  let stageOffsetY = 0;

  function updateStageLayout(){
    if(!W || !H || !stage || !stageOuter || !center) return;
    const sw = Math.max(1, W * zoom);
    const sh = Math.max(1, H * zoom);
    const vw = Math.max(1, center.clientWidth || Math.floor(center.getBoundingClientRect().width) || 1);
    const vh = Math.max(1, center.clientHeight || Math.floor(center.getBoundingClientRect().height) || 1);

    // The scroll container keeps the scaled size; the actual canvas is translated manually.
    // This avoids the classic transform/flex bug where a scaled image returns to the left after F5.
    stageOffsetX = Math.max(0, (vw - sw) / 2);
    stageOffsetY = 0;

    stageOuter.style.width = `${Math.ceil(Math.max(vw, sw))}px`;
    stageOuter.style.height = `${Math.ceil(Math.max(vh, sh))}px`;
    stage.style.left = `${stageOffsetX}px`;
    stage.style.top = `${stageOffsetY}px`;
    stage.style.transformOrigin = "0 0";
    stage.style.transform = `scale(${zoom})`;
    if(tool==="sam") samSelection.draw();
    stage.classList.toggle('pixelated', zoom >= 4);
    if(layerEditor){refreshOverlay();layerEditor.syncView();}
  }

  function setSize(w,h){W=w;H=h;canImg.width=W;canImg.height=H;canOv.width=W;canOv.height=H; updateStageLayout();}
  function drawBackground(img){ctxI.clearRect(0,0,W,H); if(img) ctxI.drawImage(img,0,0,W,H);}

  function setZoom(z) {
    zoom = clamp(z, minZoom, maxZoom);
    zoomEl.value = Math.round(zoom*100);
    zoomSlider.value = Math.round(zoomSlider.max*Math.log(zoom/minZoom)/Math.log(maxZoom/minZoom));
    zoomSlider.setAttribute('aria-valuetext', zoomEl.value+' %');
    updateStageLayout();
  }

  function applyZoom(z, centerPoint = null){
    if (!centerPoint) {
      centerPoint = { x: center.clientWidth/2, y: Math.min(center.clientHeight,H*zoom)/2, scrollX: center.scrollLeft, scrollY: center.scrollTop };
    }

    const oldZoom = zoom || 1;
    const oldOffX = stageOffsetX || 0;
    const oldOffY = stageOffsetY || 0;
    const focusImgX = (centerPoint.scrollX + centerPoint.x - oldOffX) / oldZoom;
    const focusImgY = (centerPoint.scrollY + centerPoint.y - oldOffY) / oldZoom;

    setZoom(z);
    center.scrollLeft = Math.max(0, focusImgX * zoom + stageOffsetX - centerPoint.x);
    center.scrollTop = Math.max(0, focusImgY * zoom + stageOffsetY - centerPoint.y);
    layerEditor?.syncView();
  }
  function centerTopView(){
    requestAnimationFrame(()=>{
      updateStageLayout();
      center.scrollLeft = 0;
      center.scrollTop = 0;
    });
  }

  function fitToViewport(){
    const vb=center.getBoundingClientRect(), padX=56, padY=32;
    setZoom(Math.min((vb.width-padX)/W,(vb.height-padY)/H));
    centerTopView();
  }

  function screenToImage(cx,cy){ const r=canOv.getBoundingClientRect(); return [(cx-r.left)/zoom, (cy-r.top)/zoom]; }

  (function(){
    let dragging=false,startX=0,startW=340;
    resizer.addEventListener("mousedown",(e)=>{dragging=true;startX=e.clientX;startW=parseInt(getComputedStyle(appMain).getPropertyValue('--global-width'))||340;document.body.style.cursor="col-resize";e.preventDefault();});
    window.addEventListener("mousemove",(e)=>{if(!dragging)return;const dx=e.clientX-startX;const w=clamp(startW-dx,220,680);window.MaskProLayout.setGlobalWidth(w);});
    window.addEventListener("mouseup",()=>{dragging=false;document.body.style.cursor="";});
  })();

  window.addEventListener("resize",()=>{ requestAnimationFrame(updateStageLayout); });
  window.addEventListener('maskpro:layout',updateStageLayout);
  new ResizeObserver(()=>requestAnimationFrame(updateStageLayout)).observe(center);

  center.addEventListener("wheel",(e)=>{
    e.preventDefault();
    const rect = center.getBoundingClientRect();
    const centerPoint = { x: e.clientX - rect.left, y: e.clientY - rect.top, scrollX: center.scrollLeft, scrollY: center.scrollTop };
    const newZoom = zoom * (e.deltaY > 0 ? 0.95 : 1.05);
    applyZoom(newZoom, centerPoint);
  },{passive:false});

  function updateSelectionEdges(){
    hasActiveSelection = currentSelection?.some(value => value >= 128) || false;
    outline.setMask(hasActiveSelection ? currentSelection : null);
    window.MaskProLayout.selection(hasActiveSelection);
  }
  function getCurrentBrushSize() {
      let size = parseInt(brushSize?.value, 10);
      if (shapeCustom.checked && customBrushImg) {
          return size || Math.max(customBrushImg.width, customBrushImg.height);
      }
      return size || 20;
  }

  function drawBrushGhost(){
    if(tool!=="brush"||drawing) return;
    const op=0.35; ctxO.save(); ctxO.globalAlpha=op;
    const size = getCurrentBrushSize();

    if(shapeCustom.checked && customBrushImg){
      const finalSize=Math.min(BRUSH_MAX, size);
      const scale=finalSize/Math.max(customBrushImg.width,customBrushImg.height);
      const bw=Math.max(1,Math.round(customBrushImg.width*scale)), bh=Math.max(1,Math.round(customBrushImg.height*scale));
      const rot=(parseFloat(customRot?.value)||0)*Math.PI/180;
      ctxO.translate(cursorX,cursorY); ctxO.rotate(rot); ctxO.drawImage(customBrushImg,-bw/2,-bh/2,bw,bh);
    }else if(shapeSquare?.checked){
      const s=Math.min(BRUSH_MAX,size);
      ctxO.fillStyle="#00d0ff55"; ctxO.fillRect(cursorX-s/2,cursorY-s/2,s,s);
    }else{
      const r=Math.min(BRUSH_MAX,size/2);
      ctxO.beginPath(); ctxO.arc(cursorX,cursorY,r,0,Math.PI*2); ctxO.fillStyle="#00d0ff55"; ctxO.fill();
    }
    ctxO.restore();
  }
  function nearPolygonStart(x,y){
    return polyPts.length>=3 && Math.hypot(x-polyPts[0].x,y-polyPts[0].y)*zoom<=9;
  }
  function finishPolygon(){
    const sel=rasterPolygon(polyPts);
    const feather=Number($('polyFeather').value);
    if(feather>0) blurBufferInPlace(sel,W,H,feather);
    if(polyAutofill.checked){pushHistory();applySelection(sel,1,false);}
    else combineSelection(sel);
    polyPts.length=0;polyActive=false;refreshOverlay();
  }
  function drawSelectionPreview(){
    let path=null;
    const snapped=polyActive && !hHeld && nearPolygonStart(curX,curY);
    if ((drawing && tool==="lasso") || polyActive) {
      const points=polyActive ? polyPts : lassoPts;
      path=new Path2D();
      for (const p of points) path.lineTo(p.x,p.y);
      if (snapped) path.closePath();
      else if (polyActive && !hHeld) path.lineTo(curX,curY);
    } else if (drawing && (tool==="ellipse" || tool==="rect")) {
      path=shapePath();
    } else if (drawing && tool==="grad") {
      path=new Path2D(); path.moveTo(startX,startY); path.lineTo(curX,curY);
    }
    outline.draw(path,polyActive ? polyPts[0] : null,snapped ? {x:curX,y:curY} : null);
  }

  function shapePath(){
    const centered=altHeld || (tool==="rect" ? rectCenter : ellCenter).checked;
    let w=Math.abs(curX-startX), h=Math.abs(curY-startY);
    if(ctrlHeld) w=h=Math.max(w,h);
    const x=centered || curX<startX ? startX-w : startX;
    const y=centered || curY<startY ? startY-h : startY;
    if(centered){w*=2; h*=2;}
    const path=new Path2D(), radius=+$("rectRadius").value;
    if(tool==="ellipse") path.ellipse(x+w/2,y+h/2,w/2,h/2,0,0,Math.PI*2);
    else if(radius && w>radius*2 && h>radius*2 && path.roundRect) path.roundRect(x,y,w,h,radius);
    else path.rect(x,y,w,h);
    return path;
  }
  function refreshOverlay(){
    ctxO.clearRect(0,0,W,H);
    if(!alphaBuf) return;

    const isMaskOnly = maskOnlyEl.checked;
    drawSelectionPreview();
    if (layerEditor) {
      layerEditor.render(isMaskOnly,zoom,strokeBuffer ? {buffer:strokeBuffer,erase:ERASE} : samPreview);
      drawBrushGhost();
      return;
    }
    drawBackground(isMaskOnly ? null : originalBackgroundImage);
    const id=ctxO.createImageData(W,H), d=id.data;
    const maskOpacity = isMaskOnly ? 1.0 : 0.5;
    for(let i=0;i<alphaBuf.length;i++){
      const A=alphaBuf[i];
      if (A > 0) {
        const p=i*4;
        if(isMaskOnly) {
          d[p]=d[p+1]=d[p+2]=A; d[p+3]=255;
        } else {
          d[p]=255;d[p+1]=0;d[p+2]=0;d[p+3]=Math.round(A * maskOpacity);
        }
      }
    }

    if (strokeBuffer) {
      for (let i=0; i<strokeBuffer.length; i++) {
        const A = strokeBuffer[i];
        if (A > 0) {
          const p=i*4;
          const strokeAlpha = A / 255;
          if(isMaskOnly) {
            const currentVal = d[p];
            const finalVal = clamp(currentVal + strokeAlpha * (255 - currentVal), 0, 255);
            d[p] = d[p+1] = d[p+2] = finalVal;
            d[p+3] = 255;
          } else {
            d[p] = 255; d[p+1]=0; d[p+2]=0;
            d[p+3] = clamp(d[p+3] + strokeAlpha * (255 - d[p+3]) * maskOpacity, 0, 255);
          }
        }
      }
    }

    ctxO.putImageData(id,0,0);
    drawBrushGhost();
  }
  function gaussianKernel1D(s){const r=Math.max(1,Math.ceil(s*3)),w=new Float32Array(r*2+1),s2=2*s*s;let sum=0;for(let i=-r,j=0;i<=r;i++,j++){const v=Math.exp(-(i*i)/s2);w[j]=v;sum+=v;}for(let j=0;j<w.length;j++)w[j]/=sum;return{w,r};}
  function blurBufferInPlace(buf,w,h,s){if(!(s>0))return;const {w:ker,r}=gaussianKernel1D(s);const tmp=new Float32Array(w*h);
    for(let y=0;y<h;y++){const row=y*w;for(let x=0;x<w;x++){let acc=0;for(let k=-r;k<=r;k++){const xx=clamp(x+k,0,w-1);acc+=buf[row+xx]*ker[k+r];}tmp[row+x]=acc;}}
    for(let x=0;x<w;x++){for(let y=0;y<h;y++){let acc=0;for(let k=-r;k<=r;k++){const yy=clamp(y+k,0,h-1);acc+=tmp[yy*w+x]*ker[k+r];}buf[y*w+x]=acc|0;}}}
  function applySelection(sel,op01,erase){
    if(!pixelEditable()) return;
    layerEditor?.invalidatePixels();
    const opa=clamp(op01,0,1)*255;
    for(let i=0;i<sel.length;i++){ if(sel[i]>0){ const val=(sel[i]/255)*opa; alphaBuf[i]=erase?clamp(alphaBuf[i]-val,0,255):clamp(alphaBuf[i]+val,0,255); } }
  }

  let modelRequest=0;
  const chosenModels=new Map();
  const useSam=()=>aiEngine.value!=="birefnet";
  const isInteractive=()=>aiEngine.value==="sam31_interactive";
  const engineKey=()=>useSam()?"sam31":"birefnet";
  function syncSamTool(){
    const use=isInteractive() && aiTools.classList.contains("open") && aiTools.open && !$("globalSettings").hidden;
    if(use && tool!=="sam") forceTool("sam");
    if(!use && tool==="sam") forceTool("brush");
  }

  function showModelLocation(){
    const path=aiModelFile.selectedOptions[0]?.dataset.location || "";
    $("samLocation").textContent=$("samLocation").title=aiModelFile.title=path;
  }
  function showModels(models){
    aiModelFile.replaceChildren();
    for(const {path,name,location} of models){
      const option=new Option(name,path);
      if(location) option.dataset.location=option.title=location;
      aiModelFile.add(option);
    }
    const previous=chosenModels.get(engineKey());
    if(models.some(item=>item.path===previous)) aiModelFile.value=previous;
    showModelLocation();
    if(!models.length){
      aiModelFile.add(new Option(translate("No model found"),""));
      message(aiStatus,useSam()?"Choose a SAM 3.1 Multiplex .safetensors file.":"No model found");
    }else message(aiStatus,"Models ready · {0}",models.length);
    if(isInteractive()) scheduleSamPreview();
  }

  async function populateAIModels(){
    discardSamPreview();
    const request=++modelRequest;
    $("samSettings").hidden=!useSam();
    $("samInteractive").hidden=!isInteractive();
    $("samText").hidden=isInteractive();
    aiModelFile.replaceChildren(new Option(translate("Loading…"),""));
    showModelLocation();
    message(aiStatus,"Loading…");
    try{
      const response=await fetch(useSam()?"/api/maskpro/sam31":"/api/birefnet/models",{cache:"no-store"});
      if(!response.ok) throw new Error(translate("Model list error"));
      const {models}=await response.json();
      if(request===modelRequest) showModels(models);
    }catch(err){
      if(request!==modelRequest) return;
      aiModelFile.replaceChildren(new Option(translate("Model list error"),""));
      message(aiStatus,String(err?.message||err));
    }
  }

  $("aiGetModels").onclick=()=>{
    const app=window.opener;
    if(!app || app.closed) return message(aiStatus,"Reopen MaskPro from SpaghUI.");
    app.dispatchEvent(new app.CustomEvent("spaghui:maskpro-models",{detail:engineKey()}));
    app.focus();
    window.addEventListener("focus",populateAIModels,{once:true});
  };
  $("samBrowse").onclick=async()=>{
    $("aiControls").disabled=aiToggle.disabled=true;
    try{
      const response=await fetch("/api/maskpro/sam31/pick",{
        method:"POST",headers:{"Content-Type":"application/json"},body:"{}"
      });
      const result=await response.json();
      if(!response.ok) throw new Error(result.error||translate("Model list error"));
      if(result.models){
        ++modelRequest;
        chosenModels.delete("sam31");
        showModels(result.models);
      }
    }catch(err){
      message(aiStatus,String(err?.message||err));
    }finally{
      $("aiControls").disabled=aiToggle.disabled=false;
    }
  };

  function samSettings(path,silent=false){
    for(const input of $("samSettings").querySelectorAll("input[required]")){
      if(!input.closest("[hidden]") && !(silent?input.validity.valid:input.reportValidity())) return null;
    }
    const common={path,device:$("samDevice").value,expand:$("samExpand").valueAsNumber,
      feather:$("samFeather").valueAsNumber,invert:$("samInvert").checked};
    if(isInteractive()){
      const selection=samSelection.value(silent);
      return selection?{...common,selection,refine:$("samRefine").checked}:null;
    }
    const prompt=$("samPrompt").value.trim();
    if(!prompt){
      message(aiStatus,"Enter a short English description.");
      $("samPrompt").focus();
      return null;
    }
    return {...common,prompt,threshold:$("samThreshold").valueAsNumber,
      order:$("samOrder").value,index:$("samIndex").valueAsNumber};
  }

  function rasterSelection(path){
    const t=document.createElement("canvas"); t.width=W; t.height=H;
    const tc=t.getContext("2d");
    tc.fill(path);
    const rgba=tc.getImageData(0,0,W,H).data, sel=new Uint8ClampedArray(W*H);
    for(let i=0;i<sel.length;i++) sel[i]=rgba[4*i+3];
    return sel;
  }
  function rasterPolygon(points){
    const path=new Path2D();
    for(const p of points) path.lineTo(p.x,p.y);
    path.closePath();
    return rasterSelection(path);
  }
  function rasterGradientLinear(x0,y0,x1,y1){ const t=document.createElement("canvas");t.width=W;t.height=H;const tc=t.getContext("2d",{willReadFrequently:true}); const g=tc.createLinearGradient(x0,y0,x1,y1); g.addColorStop(0,"#fff"); g.addColorStop(1,"#000"); tc.fillStyle=g; tc.fillRect(0,0,W,H); const d=tc.getImageData(0,0,W,H).data, out=new Uint8ClampedArray(W*H); for(let i=0,j=0;i<d.length;i+=4,j++) out[j]=d[i]; return out; }
  function rasterGradientRadial(x0,y0,x1,y1){ const r=Math.max(1,Math.hypot(x1-x0,y1-y0)); const t=document.createElement("canvas");t.width=W;t.height=H;const tc=t.getContext("2d",{willReadFrequently:true}); const g=tc.createRadialGradient(x0,y0,0,x0,y0,r); g.addColorStop(0,"#fff"); g.addColorStop(1,"#000"); tc.fillStyle=g; tc.fillRect(0,0,W,H); const d=tc.getImageData(0,0,W,H).data, out=new Uint8ClampedArray(W*H); for(let i=0,j=0;i<d.length;i+=4,j++) out[j]=d[i]; return out; }

  function stampCircle(ix,iy){ if(!strokeBuffer) return; const size=getCurrentBrushSize(), r=size/2, hard=parseInt(brushHard?.value,10), op=parseInt(brushOpacity?.value,10); const hard01=clamp(hard/100,0,1), maxA=clamp(op/100,0,1)*STROKE_MAX_OPACITY, r2=r*r, soft=r*(1-hard01); const minx=Math.max(0,Math.floor(ix-r)),maxx=Math.min(W-1,Math.ceil(ix+r)), miny=Math.max(0,Math.floor(iy-r)),maxy=Math.min(H-1,Math.ceil(iy+r)); for(let y=miny;y<=maxy;y++){const dy=y-iy; for(let x=minx;x<=maxx;x++){const dx=x-ix; const d2=dx*dx+dy*dy; if(d2>r2) continue; const d=Math.sqrt(d2); let fall=1.0; if(soft>0.1 && d>r-soft){ const v=(d-(r-soft))/soft; fall=1-v;} fall=fall*fall; const add=maxA*fall, k=y*W+x; strokeBuffer[k]=Math.max(strokeBuffer[k],add);}}}
  function stampSquare(ix,iy){ if(!strokeBuffer) return; const s=getCurrentBrushSize(), half=s/2, hard=parseInt(brushHard?.value,10), op=parseInt(brushOpacity?.value,10); const hard01=clamp(hard/100,0,1), maxA=clamp(op/100,0,1)*STROKE_MAX_OPACITY, soft=half*(1-hard01); const minx=Math.max(0,Math.floor(ix-half)),maxx=Math.min(W-1,Math.ceil(ix+half)),miny=Math.max(0,Math.floor(iy-half)),maxy=Math.min(H-1,Math.ceil(iy+half)); for(let y=miny;y<=maxy;y++){const dy=y-iy; for(let x=minx;x<=maxx;x++){const dx=x-ix; const dist=Math.max(Math.abs(dx),Math.abs(dy)); if(dist>half) continue; let fall=1.0; if(soft>0.1 && dist>half-soft){ const v=(dist-(half-soft))/soft; fall=1-v; } fall=fall*fall; const add=maxA*fall, k=y*W+x; strokeBuffer[k]=Math.max(strokeBuffer[k],add); }}}
  let customBrushImg=null;
  function stampCustom(ix,iy){ if(!strokeBuffer){ return; } if(!customBrushImg){ stampCircle(ix,iy); return; } const size=getCurrentBrushSize(), scale=size/Math.max(customBrushImg.width,customBrushImg.height); const bw=Math.max(1,Math.round(customBrushImg.width*scale)), bh=Math.max(1,Math.round(customBrushImg.height*scale)), rot=(parseFloat(customRot?.value)||0)*Math.PI/180; const pw=Math.ceil(Math.hypot(bw,bh)), ph=pw; const p=document.createElement("canvas"); p.width=pw; p.height=ph; const pc=p.getContext("2d",{willReadFrequently:true}); pc.translate(pw/2,ph/2); pc.rotate(rot); pc.drawImage(customBrushImg,-bw/2,-bh/2,bw,bh); const t=document.createElement("canvas"); t.width=bw; t.height=bh; const tc=t.getContext("2d",{willReadFrequently:true}); const sx=(pw-bw)/2, sy=(ph-bh)/2; tc.drawImage(p,-sx,-sy); const d=tc.getImageData(0,0,bw,bh).data, maxA=clamp((parseInt(brushOpacity?.value,10)||100)/100,0,1)*STROKE_MAX_OPACITY; for(let y=0;y<bh;y++){ const yy=Math.round(iy-bh/2+y); if(yy<0||yy>=H) continue; for(let x=0;x<bw;x++){ const xx=Math.round(ix-bw/2+x); if(xx<0||xx>=W) continue; const dp=(y*bw+x)*4; const r=d[dp], g=d[dp+1], b=d[dp+2], a=d[dp+3]/255, lum=(r+g+b)/(3*255), weight=(1-lum)*a; if(weight<=0) continue; const add=maxA*weight, k=yy*W+xx; strokeBuffer[k]=Math.max(strokeBuffer[k],add); } } }
  function brushMove(ix,iy){ const smoothing=(parseInt(brushSmooth?.value,10)||0)/100; if(lastX==null){lastX=ix;lastY=iy;} const smx=lerp(lastX,ix,1-smoothing), smy=lerp(lastY,iy,1-smoothing); const spacing=(parseInt(brushSpacing?.value,10)||1)/100; const step=Math.max(1, getCurrentBrushSize() * spacing); const d=Math.hypot(smx-lastX,smy-lastY), nx=(smx-lastX)/d||0, ny=(smy-lastY)/d||0; const useRound=brushShapeRound.checked, useSquare=shapeSquare.checked, useCustom=shapeCustom.checked; for(let t=0;t<=d;t+=step){ const sx=lastX+nx*t, sy=lastY+ny*t; if(useCustom) stampCustom(sx,sy); else if(useSquare) stampSquare(sx,sy); else stampCircle(sx,sy); } lastX=smx; lastY=smy; }

  let beforeTransform='brush';
  function forceTool(name) {
    if(drawing || panning || aiBusy || layerEditor?.busy()) return;
    if(name==='transform' && tool!==name)beforeTransform=tool;
    const switching=name!==tool;
    if(switching) layerEditor?.toolChanged(name);
    tool = name;
    samSelection.setActive(tool==="sam");
    if(switching && tool==="sam") scheduleSamPreview();
    else if(switching) discardSamPreview();
    window.MaskProLayout.setTool(tool);
    center.classList.toggle('is-hand',hHeld || tool==='hand');
    message(statusEl,'');
    if(tool === "hand") canOv.style.cursor = "grab";
    else if(tool==='pen' && layerEditor)canOv.style.cursor=layerEditor.vectorCursor('pen');
    else if(tool === "zoom") canOv.style.cursor = altHeld ? "zoom-out" : "zoom-in";
    else if(tool) canOv.style.cursor = "crosshair";
    else canOv.style.cursor = "default";
    if(tool!=='poly'){polyActive = false; polyPts.length = 0;}
    refreshOverlay();
  }
  function setTool(name){forceTool(name);}
  qsa('[data-tool]',toolPalette).forEach(el=>{
    el.addEventListener('click',e=>{if(e.detail!==2){window.MaskProLayout.beginToolClick(el.dataset.tool);forceTool(el.dataset.tool==='lasso' ? $('lassoMode').value : el.dataset.tool);}});
    el.addEventListener('dblclick',e=>{e.preventDefault();if(!drawing&&!aiBusy&&!layerEditor?.busy())window.MaskProLayout.toggleSpecs(tool);});
  });
  qsa('[data-path-mode]').forEach(el=>el.addEventListener('click',()=>forceTool(el.dataset.pathMode)));
  function toggleErase(){if(tool!=='brush')return;ERASE=!ERASE;setEraseUI();refreshOverlay();}
  eraseToggleBtn.addEventListener('click',()=>{ERASE=true;setEraseUI();forceTool('brush');});
  $('brushPaint').addEventListener('click',()=>{ERASE=false;setEraseUI();forceTool('brush');});
  $('lassoMode').addEventListener('change',()=>forceTool($('lassoMode').value));
  $('handFit').onclick=fitToViewport;$('handActual').onclick=()=>applyZoom(1);$('handCenter').onclick=centerTopView;
  $('navFit').onclick=fitToViewport;
  $('navActual').onclick=()=>applyZoom(1);
  $('navIn').onclick=()=>applyZoom(zoom*1.25);
  $('navOut').onclick=()=>applyZoom(zoom/1.25);
  $('navMap').addEventListener('wheel',e=>{
    e.preventDefault();applyZoom(zoom*(e.deltaY>0 ? .9 : 1/.9));
  },{passive:false});

  [brushShapeRound,shapeSquare,shapeCustom].forEach(r=>{r.addEventListener("change",()=>{ const on=shapeCustom.checked; customRow.style.display=customRow2.style.display=customRow3.style.display=customRowPicker.style.display=on?"flex":"none"; refreshOverlay();});});
  let bundled;
  async function brushNames(){
    bundled ??= await (await fetch("./brushes.json")).json();
    const response=await fetch("/api/maskpro/brushes",{cache:"no-store"});
    const custom=response.ok ? (await response.json()).files : [];
    return [...new Set([...Object.keys(bundled),...custom])];
  }
  function brushURL(name){
    return Object.hasOwn(bundled,name) ? bundled[name] : "/api/maskpro/brushes/"+encodeURIComponent(name);
  }
  async function listBrushes(){ const items=await brushNames(); customList.innerHTML=""; if(!items.length){ const o=document.createElement("option"); o.value=""; message(o,"No brushes"); customList.appendChild(o); } else { for(const f of items){ const o=document.createElement("option"); o.value=f; o.textContent=f; customList.appendChild(o); } } }
  reloadBrush.addEventListener("click", listBrushes); customList.addEventListener("change",()=> customName.value=customList.value);
  async function loadCustomBrushByName(name){ const img=await loadImage(brushURL(name)); customBrushImg=img; message(statusEl,"Custom brush loaded · {0}",(img.naturalWidth||img.width)+"×"+(img.naturalHeight||img.height)); refreshOverlay(); }
  loadBrush.addEventListener("click", async ()=>{ if(!customName.value) return; try{ await loadCustomBrushByName(customName.value); }catch{ message(statusEl,"Failed to load custom brush."); } });
  function openBrushPicker(){ gridWrap.innerHTML = ""; gridModal.style.display = "flex"; fillBrushGrid(); }
  async function fillBrushGrid(){ try{ const files=await brushNames(); gridWrap.innerHTML=""; files.forEach(f=>{ const card=document.createElement("button"); card.className="btn"; card.style.cssText="padding:6px;display:flex;flex-direction:column;gap:6px;align-items:center;justify-content:center;background:#1a1f26;border-color:#232a34"; const img=new Image(); img.src=brushURL(f); img.width=96; img.height=96; img.style.objectFit="contain"; img.style.background="#ffffff"; img.loading="lazy"; const cap=document.createElement("div"); cap.textContent=f; cap.style.maxWidth="110px"; cap.style.whiteSpace="nowrap"; cap.style.overflow="hidden"; cap.style.textOverflow="ellipsis"; cap.className="muted"; card.appendChild(img); card.appendChild(cap); card.addEventListener("click", async()=>{ customName.value=f; gridModal.style.display="none"; try{ await loadCustomBrushByName(f); shapeCustom.checked=true; customRow.style.display=customRow2.style.display=customRow3.style.display=customRowPicker.style.display="flex"; forceTool("brush"); } catch{ statusEl.textContent="Failed to load brush."; } }); gridWrap.appendChild(card); }); }catch{} }
  openBrushGrid?.addEventListener("click", openBrushPicker); gridRefresh?.addEventListener("click", fillBrushGrid); gridClose?.addEventListener("click", ()=> gridModal.style.display="none"); gridModal?.addEventListener("click",(e)=>{ if(e.target===gridModal) gridModal.style.display="none"; });
  toolboxBtn.addEventListener('click',()=>window.MaskProLayout.toggleGlobal());

  function onMove(e){
    if(trackingMove && e.currentTarget===center) return;
    const [ix,iy]=screenToImage(e.clientX,e.clientY);
    const insideSel = hasActiveSelection && currentSelection[Math.floor(iy)*W+Math.floor(ix)] >= 128;

    if (panning) {
      center.scrollLeft=panStart.sl-(e.clientX-panStart.x);
      center.scrollTop=panStart.st-(e.clientY-panStart.y);
      return;
    }
    if(tool==="sam")return;
    if(hHeld && !drawing && !layerEditor?.busy())return;
    if(layerEditor?.moveVector(e,ix,iy)) return;

    if ((qHeld && insideSel) || (e.buttons === 2 && insideSel && !tool)) canOv.style.cursor="move";
    else if(hHeld || tool === "hand") canOv.style.cursor="grab";
    else if(tool==="zoom") canOv.style.cursor=altHeld?"zoom-out":"zoom-in";
    else if(tool) canOv.style.cursor="crosshair";
    else canOv.style.cursor="default";

    cursorX=ix; cursorY=iy;
    if(movingSelection){
      const dx=Math.round(ix-moveSelStart.x), dy=Math.round(iy-moveSelStart.y);
      if(dx===0 && dy===0) return;
      const temp=new Uint8ClampedArray(W*H);
      for(let y=0; y<H; y++){ for(let x=0; x<W; x++){
        const nx=x-dx, ny=y-dy;
        if(nx>=0&&nx<W&&ny>=0&&ny<H) temp[y*W+x]=currentSelection[ny*W+nx];
      }}
      currentSelection.set(temp);
      moveSelStart={x:ix,y:iy};
      updateSelectionEdges();
    }
    else if(tool==="brush"&&drawing){brushMove(clamp(ix,0,W-1),clamp(iy,0,H-1));}
    else if(tool==="lasso"&&drawing){ const last=lassoPts.at(-1); const lx=clamp(ix,0,W), ly=clamp(iy,0,H); if(!last||Math.hypot(lx-last.x,ly-last.y)*zoom>1.2) lassoPts.push({x:lx,y:ly});}
    else if(tool==="poly"&&polyActive){curX=ix;curY=iy;}
    else if((tool==="ellipse"||tool==="rect"||tool==="grad")&&drawing){curX=ix;curY=iy;}

    if(tool==="brush") requestAnimationFrame(refreshOverlay);
    else if(drawing || polyActive || movingSelection) drawSelectionPreview();
  }
  function startPointer(e){
    if(!alphaBuf || aiBusy || (e.target!==canOv && !hHeld && !['hand','transform'].includes(tool))) return;
    if (panning || movingSelection || drawing) return;
    if(e.button===1)return;

    const [ix,iy]=screenToImage(e.clientX,e.clientY);
    const insideSel = hasActiveSelection && currentSelection[Math.floor(iy)*W+Math.floor(ix)] >= 128;

    if (hHeld || tool === "hand") {
      e.preventDefault();
      panning=true;center.classList.add('is-panning');
      center.setPointerCapture(e.pointerId);
      panStart={x:e.clientX,y:e.clientY,sl:center.scrollLeft,st:center.scrollTop};
    } else if(tool==="sam"){
      samSelection.start(e);
      return;
    } else if(layerEditor?.startVector(e,tool==='transform'?ix:clamp(ix,0,W),tool==='transform'?iy:clamp(iy,0,H))) {
      e.preventDefault(); canOv.setPointerCapture?.(e.pointerId);
      trackingMove=true; window.addEventListener("pointermove",onMove,{passive:false}); return;
    } else if(e.button===2){
      e.preventDefault();
      if(tool==="poly"&&polyActive&&polyPts.length>=3){
        finishPolygon();
      } else if (insideSel) {
        movingSelection = true;
        moveSelStart = {x:ix, y:iy};
      }
    } else if(e.button === 0){
      if(qHeld && insideSel){
        movingSelection = true;
        moveSelStart = {x:ix, y:iy};
      } else if(tool==="zoom"){
        const rect = center.getBoundingClientRect();
        const centerPoint = { x: e.clientX - rect.left, y: e.clientY - rect.top, scrollX: center.scrollLeft, scrollY: center.scrollTop };
        const newZoom = zoom * (altHeld ? 0.8 : 1.25);
        applyZoom(newZoom, centerPoint);
      } else if(tool){
        if(!pixelEditable()) return;
        if(tool!=='grad' && hasActiveSelection && !insideSel && !addSelection() && !polyActive){
          clearSelectionBtn.click();
          // A click deselects. A drag can start a replacement in the same gesture.
          if(!['lasso','ellipse','rect'].includes(tool) || $(selectionPrefixes[tool]+'Autofill').checked) return;
        }
        cursorX=ix;cursorY=iy;
        if(tool==="brush"){pushHistory();drawing=true;strokeBuffer=new Uint8ClampedArray(W*H);lastX=null;lastY=null;brushMove(clamp(ix,0,W-1),clamp(iy,0,H-1));}
        else if(tool==="lasso"){drawing=true;lassoPts.length=0;lassoPts.push({x:clamp(ix,0,W),y:clamp(iy,0,H)});refreshOverlay();}
        else if(tool==="poly"){
          if(polyActive && nearPolygonStart(ix,iy))finishPolygon();
          else {
            polyActive=true;polyPts.push({x:ix,y:iy});curX=ix;curY=iy;
            drawSelectionPreview();
          }
        }
        else if(tool==="ellipse"||tool==="rect"||tool==="grad"){drawing=true;startX=curX=ix;startY=curY=iy;refreshOverlay();}
        else if(tool==="wand"){ pushHistory(); handleWandClick(ix,iy); }
      }
    }
    trackingMove=true; window.addEventListener("pointermove",onMove,{passive:false});
  }
  function combineSelection(newSel){
    if(!addSelection()){
      currentSelection.fill(0);
    }
    if(shiftHeld && ctrlHeld) { // Subtract
      for(let i=0; i<currentSelection.length; i++) currentSelection[i] = clamp(currentSelection[i] - newSel[i], 0, 255);
    } else { // Add or new
      for(let i=0; i<currentSelection.length; i++) currentSelection[i] = Math.max(currentSelection[i],newSel[i]);
    }
    updateSelectionEdges();
  }
  function stopTracking(){
    panning=false;
    center.classList.remove('is-panning');
    trackingMove=false;
    window.removeEventListener('pointermove',onMove);
  }
  window.addEventListener('pointercancel',()=>{
    layerEditor?.cancelTransform();
    stopTracking();
  });
  window.addEventListener("pointerup",(e)=>{
    if(panning){stopTracking();onMove(e);return;}
    if(tool==="sam")return;
    if(layerEditor?.endVector()) {
      if(trackingMove){trackingMove=false;window.removeEventListener('pointermove',onMove);}
      return;
    }
    if(tool==="brush" && drawing && strokeBuffer){
      layerEditor?.invalidatePixels();
      for(let i=0; i < alphaBuf.length; i++){
        if (strokeBuffer[i] > 0) {
            const strokeAlpha = strokeBuffer[i] / STROKE_MAX_OPACITY;
            if (ERASE) {
                alphaBuf[i] = clamp(alphaBuf[i] * (1 - strokeAlpha), 0, 255);
            } else {
                alphaBuf[i] = clamp(alphaBuf[i] + strokeAlpha * (255 - alphaBuf[i]), 0, 255);
            }
        }
      } strokeBuffer = null;
    }
    if(movingSelection){movingSelection=false;}
    if(!drawing) {
      if(trackingMove){trackingMove=false; window.removeEventListener("pointermove",onMove,{passive:false});}
      return;
    }
    drawing=false;
    let sel;
    if(tool==="lasso"&&lassoPts.length>=3){
      sel=rasterPolygon(lassoPts);
      const sig=parseFloat(qs("#lassoFeather").value)||0; if(sig>0) blurBufferInPlace(sel,W,H,sig);
      if(lassoAutofill.checked){ pushHistory(); applySelection(sel,1.0,false); } else { combineSelection(sel); }
      lassoPts.length=0;
    } else if(tool==="ellipse"||tool==="rect"){
      const isRect=tool==="rect";
      sel=rasterSelection(shapePath());
      const featherEl=isRect?qs("#rectFeather"):qs("#ellFeather"); const autofillEl=isRect?rectAutofill:ellAutofill;
      const sig=parseFloat(featherEl.value)||0; if(sig>0) blurBufferInPlace(sel,W,H,sig);
      if(autofillEl.checked){ pushHistory(); applySelection(sel,1.0,false); } else { combineSelection(sel); }
    } else if(tool==="grad"){
      pushHistory();
      sel=gradRadial.checked?rasterGradientRadial(startX,startY,curX,curY):rasterGradientLinear(startX,startY,curX,curY);
      if(hasActiveSelection){
        for(let i=0;i<sel.length;i++)sel[i]=sel[i]*currentSelection[i]/255;
      }
      const opa=(parseInt(qs("#gradOpacity").value,10)||100)/100; applySelection(sel,opa,false);
    }
    polyActive=false; refreshOverlay();
    if(trackingMove){trackingMove=false; window.removeEventListener("pointermove",onMove,{passive:false});}
  });
  center.addEventListener("pointerdown",startPointer);
  center.addEventListener("pointermove", onMove, {passive:false});
  [center,canOv].forEach(el=>el.addEventListener("contextmenu",e=>e.preventDefault()));

  function getImageRGBA(){ return ctxI.getImageData(0,0,W,H); }
  function floodFrom(x0,y0,tol,avgK){
    const src=getImageRGBA(), d=src.data;
    function sampleAvg(x,y,k){ let r=0,g=0,b=0,c=0, r0=x-(k>>1), c0=y-(k>>1); for(let j=0;j<k;j++){ const yy=clamp(c0+j,0,H-1); for(let i=0;i<k;i++){ const xx=clamp(r0+i,0,W-1); const p=(yy*W+xx)*4; r+=d[p]; g+=d[p+1]; b+=d[p+2]; c++; } } return [r/c,g/c,b/c]; }
    const [sr,sg,sb]=sampleAvg(x0|0,y0|0,avgK);
    const seen=new Uint8Array(W*H), out=new Uint8ClampedArray(W*H), q=[x0|0,y0|0];
    while(q.length){ const y=q.pop(), x=q.pop(); if(x<0||y<0||x>=W||y>=H) continue; const idx=y*W+x; if(seen[idx]) continue; seen[idx]=1; const p=idx*4; const r=d[p], g=d[p+1], b=d[p+2]; const dist=Math.abs(r-sr)+Math.abs(g-sg)+Math.abs(b-sb); if(dist<=tol){ out[idx]=255; q.push(x+1,y,x-1,y,x,y+1,x,y-1); } }
    const s=parseFloat(qs("#wandSmooth").value)||0; if(s>0) blurBufferInPlace(out,W,H,s);
    return out;
  }
  function handleWandClick(ix,iy){ const tol=parseInt(qs("#wandTol").value,10)||0, k=parseInt(qs("#wandAvg").value,10)||3; const sel=floodFrom(ix,iy,tol,k); applySelection(sel,1.0,wandSub.checked); refreshOverlay(); }

  function temporaryHand(on){
    if(hHeld===on)return;
    hHeld=on;
    center.classList.toggle('is-hand',on||tool==='hand');
    window.MaskProLayout.temporaryHand(on);
    if(polyActive)drawSelectionPreview();
    if(!on && !panning)layerEditor?.modifiers({ctrlKey:ctrlHeld,altKey:altHeld,shiftKey:shiftHeld});
  }
  window.addEventListener('blur',()=>{
    ctrlHeld=altHeld=shiftHeld=qHeld=false;
    if(panning || layerEditor?.transforming()){layerEditor?.cancelTransform();stopTracking();}
    temporaryHand(false);
  });
  window.addEventListener("keydown",(e)=>{
    if(tool==="sam" && e.key==="Escape" && samSelection.cancel()){e.preventDefault();return;}
    if(e.target.matches('input[type="number"],input[type="text"],input:not([type]),textarea,[contenteditable="true"]')) return;
    if(aiBusy) return;
    if(e.code==='Space'){
      e.preventDefault();
      if(!drawing && !layerEditor?.busy())temporaryHand(true);
      return;
    }
    if((e.ctrlKey || e.metaKey) && e.key.toLowerCase()==='d'){
      e.preventDefault();
      if(!drawing && !layerEditor?.busy()){
        polyActive=false;polyPts.length=0;movingSelection=false;
        clearSelectionBtn.click();layerEditor?.deselect();
      }
      return;
    }
    if(e.repeat || hHeld)return;
    if(e.key==='Enter' && tool==='transform'){
      e.preventDefault();
      if(layerEditor?.transforming()){layerEditor.endVector();stopTracking();}
      forceTool(beforeTransform);
      return;
    }
    if(e.key.toLowerCase()==='h' && !e.ctrlKey && !e.metaKey && !e.altKey){
      e.preventDefault();setTool('hand');return;
    }
    ctrlHeld=e.ctrlKey; altHeld=e.altKey; shiftHeld=e.shiftKey;
    if(['Control','Meta','Alt','Shift'].includes(e.key))layerEditor?.modifiers(e);
    const k=e.key.toLowerCase();
    if(k==="q") qHeld=true;
    if(tool==="zoom" && altHeld) canOv.style.cursor="zoom-out";
    if(e.target.tagName==="SELECT")return;
    if(ctrlHeld&&(k==="z")&&!shiftHeld){e.preventDefault();undo();return;}
    if(ctrlHeld&&(k==="y"||(shiftHeld&&k==="z"))){e.preventDefault();redo();return;}
    if(tool==="sam"){
      if(k==="backspace" || k==="delete"){e.preventDefault();samSelection.undo();return;}
      if(k==="escape"){e.preventDefault();forceTool("brush");return;}
      if(k==="enter" && e.target.tagName!=="BUTTON"){e.preventDefault();aiApply.click();return;}
    }
    if(layerEditor?.key(e)){e.preventDefault();return;}
    if(ctrlHeld || e.metaKey) return;
    if(k==='t'){e.preventDefault();window.MaskProLayout.toggleGlobal();return;}
    if(e.key==="Escape"){
      if(polyActive || (tool==="lasso" && drawing)){
        polyPts.length=lassoPts.length=0;
        polyActive=drawing=false;
        drawSelectionPreview();
      } else clearSelectionBtn.click();
      return;
    }
    if(k==="a"){fillSelectionBtn.click();}
    if("blkesgwz".includes(k)){ e.preventDefault(); setTool({b:'brush',l:'lasso',k:'poly',e:'ellipse',s:'rect',g:'grad',w:'wand',z:'zoom'}[k]); }
    if(k==="m"){maskOnlyEl.checked=!maskOnlyEl.checked; refreshOverlay();}
    if(k==="x"){toggleErase();}
    if(k==="c"){clearBtn.click();}
    if(k==="i"){invertBtn.click();}
  });
  window.addEventListener("keyup",(e)=>{
    if(e.code==='Space'){temporaryHand(false);return;}
    ctrlHeld=e.ctrlKey; altHeld=e.altKey; shiftHeld=e.shiftKey;
    if(['Control','Meta','Alt','Shift'].includes(e.key))layerEditor?.modifiers(e);
    if(e.key.toLowerCase()==="q") qHeld=false;
    if(tool==="zoom" && !altHeld) canOv.style.cursor="zoom-in";
  });

  zoomSlider.addEventListener("input",()=>{
    const z=minZoom*(maxZoom/minZoom)**(zoomSlider.value/zoomSlider.max);
    applyZoom(Math.round(z*100)/100);
  });
  zoomEl.addEventListener("change",()=>applyZoom(zoomEl.value ? +zoomEl.value/100 : zoom));
  zoomEl.addEventListener("keydown",e=>{
    if(e.key==="Escape") zoomEl.value=Math.round(zoom*100);
    if(e.key==="Enter" || e.key==="Escape") zoomEl.blur();
  });
  maskOnlyEl.addEventListener("change",refreshOverlay);
  [clearBtn,invertBtn,fillSelectionBtn,applyBlurBtn,applySmoothBtn,applyDilateBtn,applyErodeBtn,applyImgThresholdBtn,applyMaskThresholdBtn,aiApply].forEach(button=>{
    button?.addEventListener('click',e=>{if(!alphaBuf || drawing || layerEditor?.busy() || !pixelEditable()){e.preventDefault();e.stopImmediatePropagation();}else layerEditor?.invalidatePixels();},true);
  });
  clearBtn.addEventListener("click",()=>{pushHistory(); alphaBuf.fill(0); refreshOverlay();});
  clearSelectionBtn.addEventListener("click",()=>{ if(currentSelection) currentSelection.fill(0); updateSelectionEdges(); refreshOverlay(); });
  fillSelectionBtn.addEventListener("click", () => { if(!hasActiveSelection) return; pushHistory(); applySelection(currentSelection, 1.0, false); refreshOverlay(); });
  invertBtn.addEventListener("click",()=>{pushHistory(); for(let i=0;i<alphaBuf.length;i++) alphaBuf[i]=255-alphaBuf[i]; refreshOverlay();});

  function morphology(buf,w,h,rad,isDilate){
    const r=Math.max(1,rad|0); const out=new Uint8ClampedArray(buf.length);
    for(let y=0;y<h;y++){ for(let x=0;x<w;x++){ let best=isDilate?0:255;
      for(let dy=-r;dy<=r;dy++){ const yy=y+dy; if(yy<0||yy>=h) continue; const span=Math.floor(Math.sqrt(r*r-dy*dy));
        for(let dx=-span;dx<=span;dx++){ const xx=x+dx; if(xx<0||xx>=w) continue; const v=buf[yy*w+xx]; if(isDilate){ if(v>best) best=v; } else { if(v<best) best=v; } } }
      out[y*w+x]=best; } }
    buf.set(out);
  }
  applyBlurBtn.addEventListener("click",()=>{const s=parseFloat(qs("#blurSigma").value)||0; if(s>0){pushHistory(); blurBufferInPlace(alphaBuf,W,H,s); refreshOverlay();}});
  applySmoothBtn.addEventListener("click",()=>{ const r=parseInt(qs("#smoothSigma").value,10)||1; pushHistory(); morphology(alphaBuf,W,H,r,false); morphology(alphaBuf,W,H,r,true); morphology(alphaBuf,W,H,r,true); morphology(alphaBuf,W,H,r,false); refreshOverlay(); });
  applyDilateBtn.addEventListener("click",()=>{const r=parseInt(qs("#dilateRadius").value,10)||1; pushHistory(); morphology(alphaBuf,W,H,r,true); refreshOverlay();});
  applyErodeBtn.addEventListener("click",()=>{const r=parseInt(qs("#erodeRadius").value,10)||1; pushHistory(); morphology(alphaBuf,W,H,r,false);refreshOverlay();});
  applyImgThresholdBtn.addEventListener("click",()=>{ pushHistory(); const d=ctxI.getImageData(0,0,W,H).data; const t=parseInt(qs("#imgThreshold").value,10); for(let i=0, j=0; i<d.length; i+=4, j++) alphaBuf[j]=(d[i]*0.299+d[i+1]*0.587+d[i+2]*0.114)>t?255:0; refreshOverlay(); });
  applyMaskThresholdBtn.addEventListener("click",()=>{ pushHistory(); const t=parseInt(qs("#maskThreshold").value, 10); for(let i=0; i<alphaBuf.length; i++) alphaBuf[i]=alphaBuf[i]>t?255:0; refreshOverlay(); });

  aiToggle?.addEventListener("click", async ()=>{
    const open=!aiTools?.classList.contains("open");
    aiTools?.classList.toggle("open", open);
    aiToggle.classList.toggle("on", open);
    aiToggle.setAttribute("aria-expanded", open ? "true" : "false");
    syncSamTool();
    if(open) await populateAIModels();
  });
  aiEngine.addEventListener("change",()=>{aiEngine.blur();syncSamTool();populateAIModels();});
  aiTools.addEventListener("toggle",syncSamTool);
  const dock=$("globalSettings");
  let dockHidden=dock.hidden;
  window.addEventListener("maskpro:layout",()=>{
    if(dockHidden===dock.hidden) return;
    dockHidden=dock.hidden;
    syncSamTool();
  });
  $("aiReload").addEventListener("click",populateAIModels);
  aiModelFile.addEventListener("change",()=>{
    chosenModels.set(engineKey(),aiModelFile.value);
    showModelLocation();
    if(isInteractive()) scheduleSamPreview();
  });
  $("samPrompt").addEventListener("keydown",event=>{
    if(event.key==="Enter" && !event.isComposing){event.preventDefault();aiApply.click();}
  });
  // The source is immutable for the lifetime of this editor session.
  let sourcePNG=null, activeCutout=null;
  async function requestCutout({url,settings}){
    if(!originalBackgroundImage) throw new Error("Connect an image to use AI cutout.");
    if(!sourcePNG){
      const input=document.createElement("canvas");
      input.width=W; input.height=H;
      input.getContext("2d").drawImage(originalBackgroundImage,0,0);
      sourcePNG=await new Promise(resolve=>input.toBlob(resolve,"image/png"));
      if(!sourcePNG) throw new Error("PNG encoding failed");
    }
    const headers=settings?{"X-MaskPro-Settings":encodeURIComponent(JSON.stringify(settings))}:{};
    const response=await fetch(url,{method:"POST",headers,body:sourcePNG});
    if(!response.ok){
      const error=await response.json().catch(()=>({}));
      throw new Error(error.error || "HTTP "+response.status);
    }
    const resultURL=URL.createObjectURL(await response.blob());
    try{
      const image=await loadImage(resultURL);
      if(image.naturalWidth!==W || image.naturalHeight!==H) throw new Error("Invalid mask size.");
      return {buffer:paintBuffer(image,true,W,H),count:response.headers.get("X-SAM-Count")};
    }finally{URL.revokeObjectURL(resultURL);}
  }

  function cutoutJob(model,settings){
    const url=settings?"/api/maskpro/sam31"+(isInteractive()?"/interactive":""):
      "/api/maskpro/cutout?model="+encodeURIComponent(model);
    return {url,settings,key:JSON.stringify([url,settings])};
  }

  // Aborting a fetch does not release the server's GPU lock. Wait for the
  // current request, skip superseded edits and let Apply join a matching job.
  async function runCutout(job,revision){
    if(activeCutout){
      if(activeCutout.key===job.key) return activeCutout.promise;
      await activeCutout.promise.catch(()=>{});
      if(revision!==undefined && revision!==previewRevision) return null;
    }
    const promise=requestCutout(job);
    activeCutout={key:job.key,promise};
    try{return await promise;}
    finally{activeCutout=null;}
  }

  function discardSamPreview(){
    ++previewRevision;
    clearTimeout(previewTimer);
    const redraw=!!samPreview;
    samPreview=null;
    message($("samPreviewStatus"),"");
    if(redraw) refreshOverlay();
  }

  function displaySamPreview(job,result){
    const buffer=layerEditor.prepareMask(result.buffer,aiKeepCurrentMask.checked);
    samPreview={key:job.key,result,canvas:maskCanvas(buffer)};
    refreshOverlay();
    message($("samPreviewStatus"),"Preview · {0} object(s). Apply to keep the mask.",result.count);
  }

  function scheduleSamPreview(){
    const previous=samPreview;
    discardSamPreview();
    if(tool!=="sam" || !isInteractive() || !$("samAuto").checked || aiBusy || !aiModelFile.value) return;
    const settings=samSettings(aiModelFile.value,true);
    if(!settings || !pixelEditable()) return;
    const job=cutoutJob(aiModelFile.value,settings);
    if(previous?.key===job.key){
      displaySamPreview(job,previous.result);
      return;
    }
    const revision=previewRevision;
    message($("samPreviewStatus"),"Updating preview…");
    previewTimer=setTimeout(async()=>{
      try{
        const result=await runCutout(job,revision);
        if(revision===previewRevision) displaySamPreview(job,result);
      }catch(err){
        if(revision===previewRevision) message($("samPreviewStatus"),String(err?.message||err));
      }
    },180);
  }

  $("samSettings").addEventListener("input",()=>{
    if(isInteractive()) scheduleSamPreview();
  });
  aiKeepCurrentMask.addEventListener("change",()=>{
    if(isInteractive()) scheduleSamPreview();
  });

  aiApply.addEventListener("click",async ()=>{
    if(!pixelEditable()) return;
    const sam=useSam(), model=aiModelFile.value;
    if(!model){
      message(aiStatus,sam?"Choose a SAM 3.1 Multiplex .safetensors file.":"No AI model selected.");
      return;
    }
    const settings=sam?samSettings(model):null;
    if(sam && !settings) return;
    const job=cutoutJob(model,settings);
    const ready=samPreview?.key===job.key?samPreview.result:null;
    discardSamPreview();
    aiBusy=true;
    $("aiControls").disabled=true;
    aiToggle.disabled=true;
    const report=(msg,...args)=>{
      message(statusEl,msg,...args);
      message(aiStatus,msg,...args);
    };
    try{
      const keepCurrentMask=aiKeepCurrentMask.checked;
      const label=sam?"SAM 3.1":aiModelFile.selectedOptions[0].textContent;
      report(translate("AI cutout in progress")+" · "+label);
      const result=ready || await runCutout(job);
      const buffer=layerEditor.prepareMask(result.buffer,keepCurrentMask);
      pushHistory();
      alphaBuf.set(buffer);
      layerEditor.invalidatePixels();
      refreshOverlay();
      if(sam) report("SAM 3.1 · Objects found · {0}",result.count);
      else report(translate("AI cutout complete")+" · "+label+(keepCurrentMask?" · "+translate("Merge with current mask"):""));
    }catch(err){
      report(String(err?.message||err));
    }finally{
      aiBusy=false;
      $("aiControls").disabled=false;
      aiToggle.disabled=false;
      layerEditor?.changed();
    }
  });

  function maskCanvas(buffer){
    const out=document.createElement('canvas');out.width=W;out.height=H;
    const context=out.getContext('2d'),image=context.createImageData(W,H),d=image.data;
    for(let i=0,p=0;i<W*H;i++,p+=4){const g=buffer[i];d[p]=d[p+1]=d[p+2]=g;d[p+3]=255;}
    context.putImageData(image,0,0);return out;
  }
  function readyToExport(){
    if(!alphaBuf || aiBusy || drawing || layerEditor?.busy()){message(statusEl,'Finish the current action before saving.');return false;}return true;
  }
  exportBtn.addEventListener('click',()=>{
    if(!readyToExport()) return;
    maskCanvas(visibleMask()).toBlob(blob=>{if(!blob)return;const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='mask.png';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);},'image/png');
  });
  saveBtn.addEventListener('click',async()=>{
    if(!readyToExport()) return;
    aiBusy=true;saveBtn.disabled=true;
    try{
      if(!session || window.opener.closed) throw new Error("Reopen MaskPro from the original node.");
      const paint=maskCanvas(visibleMask()).toDataURL("image/png");
      const project=layerEditor.serialize();
      const body=JSON.stringify({project,paint});
      if(new Blob([body]).size>160*1024*1024) throw new Error("Project exceeds 160 MiB. Reduce the number of pixel layers.");
      const response=await fetch("/api/maskpro/projects",{method:"POST",headers:{"Content-Type":"application/json"},body});
      const result=await response.json();
      if(!response.ok || !result.id) throw new Error(result.error || "MaskPro save failed");
      session.apply(result.id);
      message(statusEl,"Mask and layers saved.");
      window.close();
    }catch(error){message(statusEl,String(error.message||error));}
    finally{aiBusy=false;saveBtn.disabled=false;}
  });

  (async function init(){
    try{
      if(!session) throw new Error("Open MaskPro using Edit Mask on the SpaghUI node.");
      await listBrushes().catch(error=>message(statusEl,error.message));
      const {image,mask,width,height}=await loadInputs(session);
      originalBackgroundImage=image;
      setSize(width,height);
      drawBackground(image);
      alphaBuf=paintBuffer(mask,!!session.project,W,H);
      currentSelection=new Uint8ClampedArray(W*H);
      layerEditor = window.createMaskProLayerEditor({
        width:W,height:H,initial:alphaBuf,
        activeChanged:buffer=>{discardSamPreview();alphaBuf=buffer;strokeBuffer=null;currentSelection.fill(0);hasActiveSelection=false;outline.setMask(null);window.MaskProLayout.selection(false);polyActive=false;polyPts.length=0;},
        history:pushHistory,refresh:refreshOverlay,tool:forceTool,currentTool:()=>tool,zoom:()=>zoom,busy:()=>drawing||aiBusy||layerEditor?.transforming()
      });
      let warning;
      if(session.project){
        try{
          const projectResponse=await fetch("/api/maskpro/projects/"+session.project+"/layers");
          if(!projectResponse.ok) throw new Error(`HTTP ${projectResponse.status}`);
          layerEditor.load(await projectResponse.json());
        }catch(error){warning=error;}
      }

      qsa(".setting-group").forEach(group => {
        const range = group.querySelector("input[type=range]");
        const number = group.querySelector("input[type=number]");
        if (range && number) {
          range.addEventListener("input", () => number.value = range.value);
          number.addEventListener("change", () => range.value = number.value);
        }
      });
      const spacingRange = qs("#brushSpacing");
      const spacingVal = qs("#brushSpacingVal");
      if(spacingRange && spacingVal) {
        spacingRange.addEventListener("input", () => spacingVal.value = spacingRange.value);
        spacingVal.addEventListener("change", () => spacingRange.value = spacingVal.value);
      }
      customRot.addEventListener("input", () => qs("#customRotVal").textContent = `${customRot.value}°`);
      qs("#customRotVal").textContent = `${customRot.value}°`;

      aiBusy=false;
      forceTool("brush"); setEraseUI();
      if(warning) message(statusEl,'Layers unavailable ({0}). Restored the merged mask.',translate(warning.message));
      fitToViewport(); centerTopView(); refreshOverlay();
    }catch(e){ message(statusEl,String(e?.message||e)); }
  })();

})();
