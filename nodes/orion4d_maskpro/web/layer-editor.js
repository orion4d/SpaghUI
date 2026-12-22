/* Native SVG display keeps fills, curves and editing guides sharp at any zoom. */
(() => {
  const api = window.MaskProLayers, $ = id => document.getElementById(id);
  const {t,message}=window.MaskProI18n;
  function displayName(layer){
    if(layer.customName)return layer.name;
    if(layer.type==='image')return t('Background');
    const generated=/^(Masque pixels|Path) (\d+)$/.exec(layer.name);
    if(generated && layer.id==='layer-'+generated[2])return t(generated[1])+' '+generated[2];
    return layer.name==='Shape Builder' ? t(layer.name) : layer.name;
  }
  const ns = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs = {}) => { const node = document.createElementNS(ns, tag); Object.entries(attrs).forEach(([k,v]) => node.setAttribute(k, v)); return node; };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  window.createMaskProLayerEditor = function(hooks) {
    const doc = new api.Document(hooks.width, hooks.height, hooks.initial);
    const cache = new Map();
    const protectionCache = new Map();
    let pathSelection = [], penHover = null, lastPointer = null;
    let building = null, selectedPath = null, selectedPoint = -1, selectedSegment = -1, gesture = null, builder = null;
    let hover = -1, builderDrag = false, lastRegion = -1, builderSignature = '', settingHistory = false;
    const svg = el('svg', { id: 'maskLayers', width: doc.width, height: doc.height, viewBox: `0 0 ${doc.width} ${doc.height}`, 'aria-hidden': 'true' });
    Object.assign(svg.style, { position: 'absolute', left: '0', top: '0', pointerEvents: 'none' });
    $('stage').insertBefore(svg, $('overlay'));
    const guides = el('svg', { id: 'pathGuides', width: doc.width, height: doc.height, viewBox: `0 0 ${doc.width} ${doc.height}`, 'aria-hidden': 'true' });
    Object.assign(guides.style, { position: 'absolute', left: '0', top: '0', pointerEvents: 'none', overflow: 'visible' });
    $('stage').appendChild(guides);
    const status = (source,...args) => message($('status'),source,...args);
    const surface=layer=>pixelSurface(layer).canvas;
    const view=window.createMaskProView({doc,surface,refresh:hooks.refresh});
    const transform=window.createMaskTransform({
      doc,el,guides,status,zoom:hooks.zoom,history:hooks.history,refresh:hooks.refresh,source:surface,
      commit:layer=>{ cache.delete(layer.id); view.invalidate(); }
    });
    const shown = layer => layer.visible;
    function endSolo() {
      if(doc.soloVisibility)doc.layers.forEach(l=>{if(Object.prototype.hasOwnProperty.call(doc.soloVisibility,l.id))l.visible=!!doc.soloVisibility[l.id];});
      doc.soloId=null;doc.soloVisibility=null;
    }
    const writable = type => doc.active?.type === type && !doc.active.locked && shown(doc.active);
    function reset() { building = null; selectedPath = null; selectedPoint = -1; selectedSegment=-1; gesture = null; builder = null; hover = -1; builderDrag = false; builderSignature = ''; pathSelection=[]; penHover=null; }
    function bindActive() {
      transform.reset();
      hooks.activeChanged(writable('pixel') ? doc.active.pixels : new Uint8ClampedArray(doc.width * doc.height));
    }
    function changed() { cache.clear(); transform.reset(); builderSignature = ''; hooks.refresh(); renderList(); }
    function select(id) {
      if (hooks.busy() || gesture || builderDrag) return;
      reset(); doc.activeId = id; bindActive();
      // Keep the clicked button alive for the native double-click event.
      $('layerList').querySelectorAll('.layer-row').forEach(row=>{
        row.classList.toggle('selected',row.dataset.layerId===id);
        row.classList.remove('path-selected');
      });
      syncLayerControls();hooks.refresh();
    }
    function renderList() {
      view.invalidate();
      const list = $('layerList'); list.replaceChildren();
      [...doc.layers].reverse().forEach(layer => {
        const row = document.createElement('div'); row.className = `layer-row${doc.activeId === layer.id ? ' selected' : ''}${pathSelection.some(item=>item.layer===layer)?' path-selected':''}${doc.soloId===layer.id?' solo':''}${!shown(layer)?' dimmed':''}`;
        row.dataset.layerId=layer.id;
        const controls=document.createElement('div');controls.className='layer-controls';
        function control(label,title,pressed,action,disabled=false) {
          const button=document.createElement('button');button.type='button';button.className='layer-control';button.innerHTML=label;
          button.title=title;button.setAttribute('aria-label',title);button.setAttribute('aria-pressed',String(pressed));button.disabled=disabled;
          button.onclick=()=>{if(hooks.busy()||gesture||builderDrag)return;hooks.history();action();reset();bindActive();changed();};controls.appendChild(button);return button;
        }
        const eye='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>'+(layer.visible?'':'<path d="m3 3 18 18"/>')+'</svg>';
        const label=displayName(layer);
        control(eye,t('Show / hide {0}',label),layer.visible,()=>{layer.visible=!layer.visible;});
        control('M',t('Isolate {0}',label),doc.soloId===layer.id,()=>{
          const previous=doc.soloId;endSolo();
          if(previous!==layer.id){doc.soloId=layer.id;doc.soloVisibility=Object.fromEntries(doc.layers.map(l=>[l.id,l.visible]));doc.layers.forEach(l=>l.visible=l===layer);}
        });
        control('P',t('Protect transparency of {0}',label),layer.protectTransparency,()=>{
          layer.protectTransparency=!layer.protectTransparency;protectionCache.delete(layer.id);
          if(layer.protectTransparency){
            if(layer.type==='pixel'){let binary='';for(let i=0;i<layer.pixels.length;i+=8192)binary+=String.fromCharCode(...layer.pixels.subarray(i,i+8192).map(v=>v?255:0));layer.protectionPixels=btoa(binary);}
            else {
              let coverage=null;const s=scope();
              api.paintGroups(layer.paths).forEach(paths=>{
                const filled=paths.filter(p=>p.closed&&p.fill);if(!filled.length)return;
                const geometry=api.toPaper(s,filled);
                if(paths[0].gray>0)coverage=coverage?coverage.unite(geometry,{insert:false}):geometry;
                else if(coverage)coverage=coverage.subtract(geometry,{insert:false});
              });
              layer.protectionPaths=coverage?api.fromPaper(coverage,100,`protection-${layer.id}`):[];
            }
          }else{delete layer.protectionPixels;delete layer.protectionPaths;}
        },layer.locked);
        const name = document.createElement('button'); name.className = 'layer-name';name.title=label;
        name.textContent = `${layer.locked ? '🔒' : layer.type === 'path' ? '✒' : '▦'} ${label}`;
        name.addEventListener('click', () => select(layer.id));
        name.addEventListener('dblclick', () => {
          if (layer.locked || hooks.busy()) return;
          const input = document.createElement('input'); input.value = displayName(layer); input.className = 'layer-rename';
          input.maxLength=36;input.setAttribute('aria-label',t('Layer name'));
          name.replaceWith(input);input.focus();input.select();
          let done = false;
          const finish = save => {
            if(done)return;
            done=true;
            const next=input.value.trim().slice(0,36);
            if(save && next && next!==displayName(layer)){
              hooks.history();layer.name=next;layer.customName=true;
            }
            renderList();
          };
          input.addEventListener('blur', () => finish(true)); input.addEventListener('keydown', e => { e.stopPropagation(); if (e.key === 'Enter') finish(true); if (e.key === 'Escape') finish(false); });
        });
        const thumb=document.createElement('canvas');
        thumb.className='layer-thumb'; thumb.width=76; thumb.height=64;
        thumb.title=label; thumb.onclick=()=>select(layer.id);
        row.append(controls,thumb,name); list.appendChild(row);
      });
      syncLayerControls();
    }
    function syncLayerControls(){
      const editable = doc.active && !doc.active.locked;
      ['layerDelete', 'layerDuplicate', 'layerUp', 'layerDown'].forEach(id => $(id).disabled = !editable);
      $('layerOpacity').disabled = !editable; $('layerOpacity').value = doc.active?.opacity ?? 100;
      $('layerOpacityValue').textContent = `${$('layerOpacity').value}%`;
      $('layerUp').disabled = !editable || doc.layers.indexOf(doc.active) === doc.layers.length - 1;
      $('layerDown').disabled = !editable || doc.layers.indexOf(doc.active) <= 1;
      $('layerHint').textContent = t(!editable ? 'Protected layer · view only.' : doc.active.type === 'path' ? 'Use Shape Builder (F) to turn regions into a pixel mask.' : 'Pixel mask · raster tools edit this layer.');
      ['clear', 'invert', 'fillSelection', 'applyBlur', 'applySmooth', 'applyDilate', 'applyErode', 'applyImgThreshold', 'applyMaskThreshold', 'aiApply'].forEach(id => { if ($(id)) $(id).disabled = !writable('pixel'); });
      $('removeLegacyFill').hidden = !writable('path') || !doc.active.paths.some(p => p.fill);
    }
    function add(type) { if (hooks.busy() || gesture) return; hooks.history(); endSolo(); reset(); doc.add(type); bindActive(); changed(); }
    $('layerAddPixel').onclick = () => add('pixel');
    $('layerAddPath').onclick = () => { add('path'); hooks.tool('pen'); };
    $('layerDelete').onclick = () => {
      if (!doc.active || doc.active.locked || hooks.busy()) return;
      hooks.history(); if(doc.soloId===doc.activeId)endSolo();doc.layers.splice(doc.layers.indexOf(doc.active), 1);
      doc.activeId = doc.layers.at(-1).id; reset(); bindActive(); changed();
    };
    $('layerDuplicate').onclick = () => {
      if (!doc.active || doc.active.locked || hooks.busy()) return;
      hooks.history(); endSolo();const original = doc.active, copy = doc.add(original.type, original.pixels);
      const suffix=' '+t('copy');
      copy.name=displayName(original).slice(0,36-suffix.length)+suffix;copy.customName=true;copy.opacity=original.opacity;
      copy.protectTransparency=original.protectTransparency;copy.protectionPixels=original.protectionPixels;
      if(original.protectionPaths)copy.protectionPaths=JSON.parse(JSON.stringify(original.protectionPaths));
      if (original.paths) copy.paths = JSON.parse(JSON.stringify(original.paths));
      reset(); bindActive(); changed();
    };
    function reorder(delta) {
      const i = doc.layers.indexOf(doc.active), j = i + delta;
      if (i < 1 || j < 1 || j >= doc.layers.length || hooks.busy()) return;
      hooks.history(); [doc.layers[i],doc.layers[j]] = [doc.layers[j],doc.layers[i]]; reset(); changed();
    }
    $('layerUp').onclick = () => reorder(1); $('layerDown').onclick = () => reorder(-1);
    $('layerOpacity').addEventListener('input', () => {
      if (!doc.active || doc.active.locked || hooks.busy()) return;
      if (!settingHistory) { hooks.history(); settingHistory = true; }
      doc.active.opacity = +$('layerOpacity').value; $('layerOpacityValue').textContent = `${doc.active.opacity}%`; hooks.refresh();
    });
    $('layerOpacity').addEventListener('change', () => { settingHistory = false; changed(); });
    // Build the same pixels for a temporary SAM preview and its eventual commit.
    function prepareMask(buffer, keep) {
      const layer = doc.active;
      const allowed = layer.protectTransparency && protectionPixels(layer);
      if (!keep && !allowed) return buffer;
      const result = new Uint8ClampedArray(buffer.length);
      for (let i=0; i<result.length; i++) {
        if (allowed && !allowed[i]) continue;
        result[i] = keep ? Math.max(buffer[i], layer.pixels[i]) : buffer[i];
      }
      return result;
    }
    function pixelSurface(layer, preview) {
      if (preview?.canvas) return preview;
      if (cache.has(layer.id) && !preview) return cache.get(layer.id);
      const c = document.createElement('canvas'); c.width = doc.width; c.height = doc.height;
      const ctx = c.getContext('2d'), image = ctx.createImageData(c.width,c.height);
      for (let i = 0; i < layer.pixels.length; i++) {
        let value = layer.pixels[i];
        if (preview?.buffer[i] && (!layer.protectTransparency || protectionPixels(layer)?.[i])) { const a = preview.buffer[i] / 255; value = preview.erase ? value * (1-a) : value + a * (255-value); }
        const p = i * 4; image.data[p] = image.data[p+1] = image.data[p+2] = value; image.data[p+3] = 255;
      }
      ctx.putImageData(image,0,0); const entry = { canvas: c };
      if (!preview) cache.set(layer.id, entry); return entry;
    }
    // Older projects can still contain explicit vector fills. New paths are guides only.
    const contributes = layer => shown(layer) && (layer.type === 'pixel' || layer.paths?.some(p => p.closed && p.fill));
    function render(maskOnly, zoom, preview) {
      applyProtection();
      const defs = el('defs'), filter = el('filter', { id: 'maskRed', x: '0%', y: '0%', width: '100%', height: '100%', 'color-interpolation-filters': 'sRGB' });
      filter.appendChild(el('feColorMatrix', { type: 'matrix', values: view.matrix() })); defs.appendChild(filter);
      const group = el('g', maskOnly ? {} : { filter: 'url(#maskRed)' }); group.style.isolation = 'isolate';
      group.appendChild(el('rect', { width: doc.width, height: doc.height, fill: '#000' }));
      doc.layers.filter(contributes).forEach(layer => {
        const child = el('g', { opacity: layer.opacity / 100 });
        if(layer.protectTransparency && layer.type==='path') {
          const clip=el('clipPath',{id:`protect-${layer.id}`,clipPathUnits:'userSpaceOnUse'});
          api.paintGroups(layer.protectionPaths||[]).forEach(paths=>clip.appendChild(el('path',{d:paths.map(api.pathData).join(' '),'clip-rule':'evenodd'})));
          defs.appendChild(clip);child.setAttribute('clip-path',`url(#protect-${layer.id})`);
        }
        if (layer.type === 'pixel') {
          child.style.mixBlendMode = 'lighten';
          const pixels = el('foreignObject', { width: doc.width, height: doc.height });
          const moving=layer===doc.active && transform.preview();
          if(moving) pixels.setAttribute('transform',moving.matrix.toString());
          pixels.appendChild(moving ? moving.bitmap : pixelSurface(layer, layer === doc.active ? preview : null).canvas);
          child.appendChild(pixels);
        } else api.paintGroups(layer.paths).forEach(paths => {
          const filled = paths.filter(p => p.closed && p.fill);
          if (filled.length) { const g = Math.round(clamp(paths[0].gray,0,100) * 255 / 100); child.appendChild(el('path', { d: filled.map(api.pathData).join(' '), fill: `rgb(${g},${g},${g})`, 'fill-rule': 'evenodd' })); }
        });
        group.appendChild(child);
      });
      svg.replaceChildren(defs, group); renderGuides(zoom); bindImageVisibility(maskOnly);
      if(previousMaskOnly!==maskOnly){previousMaskOnly=maskOnly;view.invalidate();}
    }
    let previousMaskOnly=null;
    function bindImageVisibility(maskOnly) {
      $('img').style.visibility = maskOnly || !shown(doc.layers[0]) ? 'hidden' : 'visible';
      $('stage').style.background = 'repeating-conic-gradient(#222 0% 25%,#333 0% 50%) 0/16px 16px';
    }
    function guidePath(d, color = '#67e8f9', fill = 'none') {
      return el('path', { d, fill, stroke: color, 'stroke-width': 1 / hooks.zoom(), 'fill-rule': 'evenodd' });
    }
    function renderGuides(zoom) {
      guides.replaceChildren(); const tool = hooks.currentTool();
      if(tool==='transform'){transform.render();return;}
      if (tool === 'builder') {
        builderSources().forEach(layer => layer.paths.forEach(path => {
          guides.appendChild(guidePath(api.pathData(path), '#22d3ee'));
        }));
        builder?.regions.forEach((region,i) => {
          const selected = builder.selected.has(i);
          if (selected || i === hover) guides.appendChild(guidePath(region.pathData, selected ? '#34d399' : '#facc15', selected ? '#34d39955' : '#facc1533'));
        });
        $('builderValidate').disabled = !builder?.selected.size;
        return;
      }
      if (!['pen','pathSelect','pointSelect','segmentSelect','pointConvert','pointAdd','pointDelete'].includes(tool)) return;
      const r = 3.5 / zoom;
      const layers=tool==='pathSelect'?doc.layers.filter(l=>l.type==='path'&&shown(l)):doc.active?.type==='path'&&shown(doc.active)?[doc.active]:[];
      layers.flatMap(l=>l.paths).forEach(path => {
        const active = tool==='pathSelect' ? pathSelection.some(item=>item.paths.includes(path)) : path === selectedPath || path === building;
        guides.appendChild(guidePath(api.pathData(path), '#22d3ee'));
        if(path===selectedPath&&selectedSegment>=0){const a=path.points[selectedSegment],b=path.points[(selectedSegment+1)%path.points.length];if(a&&b)guides.appendChild(guidePath(api.pathData({points:[a,b],closed:false}),'#facc15'));}
        path.points.forEach((p,i) => {
          if (active && i===selectedPoint && tool!=='pathSelect') ['in','out'].forEach(key => {
            if (Math.hypot(p[key].x-p.x,p[key].y-p.y) < .01) return;
            guides.appendChild(guidePath(`M${p.x},${p.y}L${p[key].x},${p[key].y}`));
            guides.appendChild(el('circle', { cx:p[key].x, cy:p[key].y, r:r*.75, fill:'#fff', stroke:'#22d3ee', 'stroke-width':1/hooks.zoom() }));
          });
          guides.appendChild(el('rect', { x:p.x-r, y:p.y-r, width:r*2, height:r*2, fill:active && i===selectedPoint ? '#22d3ee' : '#fff', stroke:active && i===selectedPoint ? '#fff' : '#7c3aed', 'stroke-width':1/hooks.zoom() }));
        });
      });
      if(tool==='pathSelect')drawSelectionFrame();
      else if(penHover?.point){const p=penHover.point;guides.appendChild(el('circle',{cx:p.x,cy:p.y,r:6/zoom,fill:'none',stroke:'#22d3ee','stroke-width':1/zoom,'data-snap':penHover.mode}));}
    }
    function protectionPixels(layer) {
      if(!layer.protectionPixels)return null;
      let entry=protectionCache.get(layer.id);
      if(entry?.source!==layer.protectionPixels){entry={source:layer.protectionPixels,pixels:Uint8Array.from(atob(layer.protectionPixels),c=>c.charCodeAt(0))};protectionCache.set(layer.id,entry);}
      return entry.pixels;
    }
    function applyProtection() {
      doc.layers.filter(l=>l.type==='pixel'&&l.protectTransparency).forEach(layer=>{
        const allowed=protectionPixels(layer);if(!allowed)return;
        let dirty=false;for(let i=0;i<layer.pixels.length;i++)if(!allowed[i]&&layer.pixels[i]){layer.pixels[i]=0;dirty=true;}
        if(dirty)cache.delete(layer.id);
      });
    }
    function composite() {
      applyProtection();
      const c = document.createElement('canvas'); c.width = doc.width; c.height = doc.height;
      const ctx = c.getContext('2d', { willReadFrequently: true }); ctx.fillStyle = '#000'; ctx.fillRect(0,0,c.width,c.height);
      cache.clear();
      doc.layers.filter(contributes).forEach(layer => {
        ctx.save(); ctx.globalAlpha = layer.opacity / 100;
        if (layer.type === 'pixel') { ctx.globalCompositeOperation = 'lighten'; ctx.drawImage(pixelSurface(layer).canvas,0,0); }
        else {
          // Apply layer opacity once to the completed layer, as SVG group opacity
          // does. Per-path alpha would darken intersections twice on export.
          const surface=document.createElement('canvas');surface.width=c.width;surface.height=c.height;
          const vectorContext=surface.getContext('2d');
          api.paintGroups(layer.paths).forEach(paths => {
            const filled = paths.filter(p => p.closed && p.fill);
            if (!filled.length) return;
            const g = Math.round(clamp(paths[0].gray,0,100)*255/100); vectorContext.fillStyle = `rgb(${g},${g},${g})`;
            vectorContext.fill(new Path2D(filled.map(api.pathData).join(' ')), 'evenodd');
          });
          if(layer.protectTransparency){
            const coverage=document.createElement('canvas');coverage.width=c.width;coverage.height=c.height;
            const cc=coverage.getContext('2d');cc.fillStyle='#fff';api.paintGroups(layer.protectionPaths||[]).forEach(paths=>cc.fill(new Path2D(paths.map(api.pathData).join(' ')),'evenodd'));
            vectorContext.globalCompositeOperation='destination-in';vectorContext.drawImage(coverage,0,0);
          }
          ctx.drawImage(surface,0,0);
        } ctx.restore();
      });
      const data = ctx.getImageData(0,0,c.width,c.height).data, buf = new Uint8ClampedArray(c.width*c.height);
      for (let i=0; i<buf.length; i++) buf[i]=data[i*4]; return buf;
    }
    function ensurePath() {
      if (doc.active?.type !== 'path') add('path');
      if (!writable('path')) { status('Show the path layer to edit it.'); return false; } return true;
    }
    function pointHit(x,y,tool=hooks.currentTool()) {
      const tolerance = (tool==='pen'?14:7) / hooks.zoom();
      if(tool==='pointConvert'){
        const anchors=(doc.active?.paths||[]).flatMap(path=>path.points.map((p,index)=>({path,index,key:'anchor',distance:Math.hypot(p.x-x,p.y-y)}))).sort((a,b)=>a.distance-b.distance);
        if(anchors[0]?.distance<26/hooks.zoom())return anchors[0];
      }
      for (const path of [...(doc.active?.paths || [])].reverse()) {
        if (path === selectedPath) for (let i=0; i<path.points.length; i++) for (const key of ['in','out']) {
          const p=path.points[i]; if (Math.hypot(p[key].x-p.x,p[key].y-p.y)>.01 && Math.hypot(p[key].x-x,p[key].y-y)<tolerance) return {path,index:i,key};
        }
        for(let i=0;i<path.points.length;i++) if(Math.hypot(path.points[i].x-x,path.points[i].y-y)<tolerance) return {path,index:i,key:'anchor'};
      }
      return null;
    }
    let paperScope;
    function scope() { if (!paperScope) { paperScope = new window.paper.PaperScope(); paperScope.setup(document.createElement('canvas')); paperScope.view.autoUpdate = false; } return paperScope; }
    function curveHit(x,y,layer=doc.active) {
      const s=scope(), point=new s.Point(x,y); let best=null;
      (layer?.paths || []).forEach(path => {
        const geometry=api.toPaper(s,[path]), loc=geometry.getNearestLocation(point);
        if(loc && loc.distance < 7/hooks.zoom() && (!best || loc.distance<best.distance)) best={path,geometry,loc,distance:loc.distance};
      }); return best;
    }
    function sceneHit(x,y,tool) {
      const s=scope(),point=new s.Point(x,y),tolerance=(tool==='pointConvert'?26:7)/hooks.zoom();
      for(const layer of [...doc.layers].reverse().filter(l=>l.type==='path'&&shown(l)&&!l.locked)) {
        for(const path of [...layer.paths].reverse()) {
          if(tool!=='pathSelect' && tool!=='segmentSelect') {
            const i=path.points.findIndex(p=>Math.hypot(p.x-x,p.y-y)<tolerance || path===selectedPath&&['in','out'].some(k=>Math.hypot(p[k].x-x,p[k].y-y)<tolerance));
            if(i>=0)return {layer,path};
          }
        }
        const curve=curveHit(x,y,layer);if(curve)return {layer,path:curve.path};
        if(tool==='pathSelect')for(const paths of api.paintGroups(layer.paths).reverse()) {
          if(paths.every(p=>p.closed) && api.toPaper(s,paths).contains(point))return {layer,path:paths[0]};
        }
      }
      return null;
    }
    function effectiveTool(event) {
      const base=hooks.currentTool(),ctrl=event.ctrlKey||event.metaKey;
      if(base==='pen'&&ctrl&&event.altKey)return 'segmentSelect';
      if(['pen','pointAdd','pointDelete'].includes(base)&&ctrl)return 'pointSelect';
      if(base==='pen'&&event.altKey)return 'pointConvert';
      return base;
    }
    function penContext(x,y) {
      const radius=14/hooks.zoom(),paths=doc.active?.paths||[];
      const near=p=>Math.hypot(p.x-x,p.y-y)<radius;
      if(building?.points.length>=3&&near(building.points[0]))return {mode:'close',point:building.points[0],path:building,index:0};
      const anchors=paths.flatMap(path=>path.points.map((point,index)=>({path,point,index}))).sort((a,b)=>Math.hypot(a.point.x-x,a.point.y-y)-Math.hypot(b.point.x-x,b.point.y-y));
      const endpoint=anchors.find(a=>!a.path.closed&&(a.index===0||a.index===a.path.points.length-1)&&near(a.point));
      if(endpoint)return {...endpoint,mode:building?(endpoint.path===building?'protected-end':'join'):'resume'};
      const anchor=anchors.find(a=>near(a.point));if(anchor)return {...anchor,mode:'delete'};
      const curve=curveHit(x,y);if(curve)return {mode:'add',point:{x:curve.loc.point.x,y:curve.loc.point.y},path:curve.path};
      return {mode:'pen'};
    }
    const cursorCache=new Map();
    function vectorCursor(mode) {
      if(cursorCache.has(mode))return cursorCache.get(mode);
      const arrow=['direct','segment','path'].includes(mode),badge={add:'+',delete:'−',close:'○',resume:'↝',join:'⋈',convert:'◇',segment:'━'}[mode]||'';
      // The tip of the slit nib is the hotspot in every Pen mode.
      const nib='<g stroke="#07111f" stroke-width="1.45" stroke-linejoin="round" fill="white"><path d="M2 2 16 6Q16 10 20 12L12 20Q10 16 6 16Z"/><path d="m2 2 8 8"/><circle cx="10" cy="10" r="1.45" fill="#07111f"/><path d="m11 21 10-10 3 3-10 10Z" fill="#67e8f9"/></g>';
      const main=arrow?`<path d="M4 3v18l4.5-4.8 3.2 7.3 3.4-1.5-3.1-7.1h6z" fill="${mode==='direct'?'#fff':'#22d3ee'}" stroke="#07111f" stroke-width="1.2"/>`
        :mode==='convert'?'<path d="M5 20 12 4l7 16-7-4zM12 4v12" fill="#fff" stroke="#07111f" stroke-width="1.3"/>':nib;
      const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">${main}${badge?`<circle cx="25" cy="25" r="6" fill="#07111f" stroke="#22d3ee"/><text x="25" y="28" text-anchor="middle" font-family="Arial" font-size="10" font-weight="700" fill="#67e8f9">${badge}</text>`:''}</svg>`;
      const cursor=`url("data:image/svg+xml,${encodeURIComponent(svg)}") ${arrow?'4 3':mode==='convert'?'5 20':'2 2'}, crosshair`;
      cursorCache.set(mode,cursor);return cursor;
    }
    function updateHover(e,x,y) {
      const tool=effectiveTool(e),base=hooks.currentTool();
      if(!['pen','pathSelect','pointSelect','segmentSelect','pointConvert','pointAdd','pointDelete'].includes(base))return false;
      let mode={pathSelect:'path',pointSelect:'direct',segmentSelect:'segment',pointConvert:'convert',pointAdd:'add',pointDelete:'delete'}[tool]||'pen';
      penHover=null;
      if(tool==='pen'){penHover=penContext(x,y);mode=penHover.mode==='protected-end'?'pen':penHover.mode;}
      if(tool==='pathSelect'){
        const handle=frameHit(x,y);if(handle){$('overlay').style.cursor=handle.mode==='rotate'?'alias':handle.corner%2?'nesw-resize':'nwse-resize';hooks.refresh();return true;}
      }
      $('overlay').style.cursor=gesture?'grabbing':vectorCursor(mode);
      const label={pen:'Plume',add:'Plume +',delete:'Plume −',close:'Fermer',resume:'Reprendre',join:'Joindre',direct:'Direct',convert:'Convertir',segment:'Segment',path:'Path'}[mode];
      $('pathActiveTool').textContent=t(label||'Plume')+(tool!==base?' · '+t('temporary'):'');
      document.querySelectorAll('[data-path-mode]').forEach(n=>{const on=n.dataset.pathMode===tool;n.classList.toggle('on',on);n.setAttribute('aria-pressed',String(on));});
      hooks.refresh();return true;
    }
    function logicalItem(layer,path) {
      return {layer,paths:layer.paths.filter(p=>p===path || path.compoundId && p.compoundId===path.compoundId)};
    }
    function selectionItems() {
      pathSelection=pathSelection.filter(item=>doc.layers.includes(item.layer)&&shown(item.layer)&&!item.layer.locked&&item.paths.every(p=>item.layer.paths.includes(p)));
      return pathSelection;
    }
    function selectionFrame() {
      const bounds=selectionItems().flatMap(item=>item.paths.filter(p=>p.points.length).map(p=>api.toPaper(scope(),[p]).bounds));
      if(!bounds.length)return null;
      const x=Math.min(...bounds.map(b=>b.left)),y=Math.min(...bounds.map(b=>b.top));
      const right=Math.max(...bounds.map(b=>b.right)),bottom=Math.max(...bounds.map(b=>b.bottom));
      const center={x:(x+right)/2,y:(y+bottom)/2};
      return {x,y,right,bottom,center,corners:[{x,y},{x:right,y},{x:right,y:bottom},{x,y:bottom}],rotate:{x:center.x,y:y-28/hooks.zoom()}};
    }
    function frameHit(x,y) {
      const frame=selectionFrame();if(!frame)return null;
      const near=p=>Math.hypot(p.x-x,p.y-y)<8/hooks.zoom();
      if(near(frame.rotate))return {mode:'rotate',frame};
      const corner=frame.corners.findIndex(near);
      return corner<0?null:{mode:'scale',corner,frame};
    }
    function drawSelectionFrame() {
      const frame=selectionFrame(),z=hooks.zoom(),r=3.5/z;
      if(frame){
        const outline=guidePath(`M${frame.x},${frame.y}H${frame.right}V${frame.bottom}H${frame.x}Z`,'#22d3ee');outline.setAttribute('stroke-dasharray',`${5/z} ${3/z}`);guides.appendChild(outline);
        guides.appendChild(guidePath(`M${frame.center.x},${frame.y}L${frame.rotate.x},${frame.rotate.y}`,'#22d3ee'));
        frame.corners.forEach((p,i)=>guides.appendChild(el('rect',{x:p.x-r,y:p.y-r,width:r*2,height:r*2,fill:'#fff',stroke:'#22d3ee','stroke-width':1/z,'data-transform':`scale-${i}`})));
        guides.appendChild(el('circle',{cx:frame.rotate.x,cy:frame.rotate.y,r:r*1.15,fill:'#fff',stroke:'#22d3ee','stroke-width':1/z,'data-transform':'rotate'}));
      }
      if(gesture?.key==='global'&&gesture.mode==='marquee'){
        const {start,current}=gesture;
        const box=el('rect',{x:Math.min(start.x,current.x),y:Math.min(start.y,current.y),width:Math.abs(start.x-current.x),height:Math.abs(start.y-current.y),fill:'#22d3ee15',stroke:'#22d3ee','stroke-width':1/z,'stroke-dasharray':`${4/z} ${3/z}`,'data-marquee':'true'});guides.appendChild(box);
      }
    }
    function captureSelection() {
      return selectionItems().flatMap(item=>item.paths.map(path=>({path,points:JSON.parse(JSON.stringify(path.points))})));
    }
    function beginPathSelection(e,x,y) {
      if(e.button!==0)return true;
      building=null;selectedPath=null;selectedPoint=-1;selectedSegment=-1;penHover=null;
      const handle=frameHit(x,y),target=handle?null:sceneHit(x,y,'pathSelect');
      if(handle){gesture={key:'global',...handle,start:{x,y},captured:captureSelection(),history:false};}
      else if(target){
        const item=logicalItem(target.layer,target.path),index=pathSelection.findIndex(s=>s.layer===item.layer&&s.paths.includes(target.path));
        if(e.shiftKey){if(index>=0)pathSelection.splice(index,1);else pathSelection.push(item);}
        else if(index<0)pathSelection=[item];
        if(pathSelection.some(s=>s.paths.includes(target.path))){
          doc.activeId=target.layer.id;bindActive();
          gesture={key:'global',mode:'move',start:{x,y},frame:selectionFrame(),captured:captureSelection(),history:false};
        }
      }else{
        if(!e.shiftKey)pathSelection=[];
        gesture={key:'global',mode:'marquee',start:{x,y},current:{x,y},additive:e.shiftKey};
      }
      status('Selected paths · {0}',pathSelection.length);
      renderList();hooks.refresh();return true;
    }
    function updatePathSelection(e,x,y) {
      const g=gesture;g.current={x,y};
      if(g.mode==='marquee'){hooks.refresh();return true;}
      let transform;
      if(g.mode==='move'){
        let dx=x-g.start.x,dy=y-g.start.y;
        if(e.shiftKey){if(Math.abs(dx)>=Math.abs(dy))dy=0;else dx=0;}
        if(Math.hypot(dx,dy)<.001&&!g.history)return true;
        transform=p=>({x:p.x+dx,y:p.y+dy});
      }else if(g.mode==='rotate'){
        const c=g.frame.center;let angle=Math.atan2(y-c.y,x-c.x)-Math.atan2(g.start.y-c.y,g.start.x-c.x);
        if(e.shiftKey)angle=Math.round(angle/(Math.PI/12))*Math.PI/12;
        if(Math.abs(angle)<.0001&&!g.history)return true;
        transform=p=>({x:c.x+(p.x-c.x)*Math.cos(angle)-(p.y-c.y)*Math.sin(angle),y:c.y+(p.x-c.x)*Math.sin(angle)+(p.y-c.y)*Math.cos(angle)});
      }else{
        const pivot=g.frame.corners[(g.corner+2)%4],start=g.frame.corners[g.corner];
        const nonzero=v=>Math.abs(v)<.001?Math.sign(v||1)*.001:v;
        let sx=(x-pivot.x)/nonzero(start.x-pivot.x),sy=(y-pivot.y)/nonzero(start.y-pivot.y);
        // A horizontal/vertical path has only one meaningful scale dimension.
        if(Math.abs(start.x-pivot.x)<.001)sx=1;if(Math.abs(start.y-pivot.y)<.001)sy=1;
        if(e.shiftKey)sx=sy=Math.abs(sx)>=Math.abs(sy)?sx:sy;
        sx=Math.abs(sx)<.01?Math.sign(sx||1)*.01:sx;sy=Math.abs(sy)<.01?Math.sign(sy||1)*.01:sy;
        if(Math.abs(sx-1)+Math.abs(sy-1)<.0001&&!g.history)return true;
        transform=p=>({x:pivot.x+(p.x-pivot.x)*sx,y:pivot.y+(p.y-pivot.y)*sy});
      }
      if(!g.history){hooks.history();g.history=true;}
      g.captured.forEach(({path,points})=>{path.points=points.map(p=>({...p,...transform(p),in:transform(p.in),out:transform(p.out)}));});
      hooks.refresh();return true;
    }
    function finishMarquee(g) {
      if(Math.hypot(g.current.x-g.start.x,g.current.y-g.start.y)*hooks.zoom()<3)return;
      const s=scope(),rectangle=new s.Rectangle(Math.min(g.start.x,g.current.x),Math.min(g.start.y,g.current.y),Math.abs(g.current.x-g.start.x),Math.abs(g.current.y-g.start.y));
      const border=new s.Path.Rectangle({rectangle,insert:false});
      doc.layers.filter(l=>l.type==='path'&&shown(l)&&!l.locked).forEach(layer=>api.paintGroups(layer.paths).forEach(paths=>{
        const geometry=api.toPaper(s,paths);
        if(!geometry.bounds.intersects(rectangle))return;
        if(rectangle.contains(geometry.bounds)||geometry.intersects(border)||paths.some(p=>p.points.some(a=>rectangle.contains(new s.Point(a.x,a.y))))){
          if(!pathSelection.some(item=>item.layer===layer&&item.paths.includes(paths[0])))pathSelection.push(logicalItem(layer,paths[0]));
        }
      }));
      border.remove();status('Selected paths · {0}',pathSelection.length);
    }
    $('removeLegacyFill').onclick = () => {
      if (!writable('path') || hooks.busy() || gesture) return;
      hooks.history();
      doc.active.paths.forEach(p => { p.fill = false; });
      changed();
    };
    function finish(close=false) {
      if(building && close && building.points.length>=3) {hooks.history(); building.closed=true;}
      building=null;gesture=null;changed();
    }
    $('pathFinish').onclick=()=>finish(); $('pathClose').onclick=()=>finish(true);
    $('pathNew').onclick=()=>{if(hooks.busy()||gesture)return;if(doc.active?.type!=='path'||doc.active.locked)add('path');else finish();selectedPath=null;selectedPoint=-1;hooks.tool('pen');};
    $('pathRemove').onclick=()=>{
      if(!writable('path') || !selectedPath) return;
      hooks.history(); const group=selectedPath.compoundId;
      doc.active.paths=doc.active.paths.filter(p=>p!==selectedPath && !(group && p.compoundId===group));reset();changed();
    };
    function startVector(e,x,y) {
      const tool=effectiveTool(e);
      lastPointer={x,y};
      if(tool==='transform'){transform.start(e,x,y);return true;}
      if(tool==='pathSelect')return beginPathSelection(e,x,y);
      if(tool==='builder') { if(e.button===0) { prepareBuilder(); builderDrag=true; lastRegion=-1; pickRegion(e,x,y); } return true; }
      if(!['pen','pathSelect','pointSelect','segmentSelect','pointConvert','pointAdd','pointDelete'].includes(tool)) return false;
      if(e.button===2) {finish();return true;}
      if(e.button!==0)return true;
      if(tool!=='pen'){
        const target=sceneHit(x,y,tool);
        if(!target){selectedPath=null;selectedPoint=-1;selectedSegment=-1;hooks.refresh();return true;}
        if(target.layer!==doc.active){building=null;selectedPath=null;doc.activeId=target.layer.id;bindActive();renderList();}
        if(!writable('path'))return true;
      }else if(!ensurePath())return true;
      if(tool==='pen'){
        const context=penContext(x,y);if(context.point&&context.mode!=='add'){x=context.point.x;y=context.point.y;}
      }
      const hit=pointHit(x,y,tool);
      if(tool==='segmentSelect'){
        const curve=curveHit(x,y);if(!curve)return true;
        selectedPath=curve.path;selectedPoint=-1;selectedSegment=curve.loc.index;building=null;hooks.history();
        const indices=[selectedSegment,(selectedSegment+1)%selectedPath.points.length];
        gesture={key:'segment',path:selectedPath,indices,start:{x,y},original:indices.map(i=>JSON.parse(JSON.stringify(selectedPath.points[i])))};hooks.refresh();return true;
      }
      selectedSegment=-1;
      if(tool==='pen' && building && hit?.path===building && hit.index===0 && hit.key==='anchor' && building.points.length>=3) {finish(true);return true;}
      if(tool==='pen'&&building&&hit?.key==='anchor'&&hit.path!==building&&!hit.path.closed&&(hit.index===0||hit.index===hit.path.points.length-1)){
        hooks.history();const other=hit.path;
        if(hit.index===other.points.length-1){other.points.reverse();other.points.forEach(p=>{[p.in,p.out]=[p.out,p.in];});}
        const end=building.points.at(-1),first=other.points[0];
        if(Math.hypot(end.x-first.x,end.y-first.y)<.001){end.out={...first.out};building.points.push(...other.points.slice(1));}
        else building.points.push(...other.points);
        doc.active.paths.splice(doc.active.paths.indexOf(other),1);
        selectedPath=building;selectedPoint=building.points.length-1;changed();return true;
      }
      if(tool==='pen'&&building&&hit?.path===building&&hit.key==='anchor'&&hit.index===building.points.length-1){
        const p=building.points[hit.index];if(Math.hypot(p.out.x-p.x,p.out.y-p.y)>.01){hooks.history();p.out={x:p.x,y:p.y};changed();}return true;
      }
      const endpoint=hit && !hit.path.closed && (hit.index===0 || hit.index===hit.path.points.length-1);
      if(tool==='pointDelete' || tool==='pen' && hit?.key==='anchor' && !endpoint && !e.ctrlKey && !e.metaKey && !e.altKey) {
        hooks.history(); hit && hit.path.points.splice(hit.index,1); selectedPath=hit?.path||selectedPath; building=null; selectedPoint=-1; changed(); return true;
      }
      if(tool==='pointAdd' || tool==='pen' && !hit && curveHit(x,y)) {
        const curve=curveHit(x,y);
        if(curve) { hooks.history(); curve.geometry.divideAt(curve.loc); const replacement=api.fromPaper(curve.geometry,curve.path.gray,curve.path.compoundId)[0]; replacement.fill=curve.path.fill; Object.assign(curve.path,replacement); selectedPath=curve.path; changed(); } return true;
      }
      if(hit && tool!=='pathSelect') {
        selectedPath=hit.path;selectedPoint=hit.index;hooks.history();
        const p=hit.path.points[hit.index];
        if(tool==='pointConvert' && hit.key==='anchor') { gesture={path:hit.path,index:hit.index,key:'convert',start:{x,y},dragged:false}; }
        else gesture={...hit,start:{x,y},original:JSON.parse(JSON.stringify(p))};
        if(tool==='pen' && !hit.path.closed && (hit.index===0 || hit.index===hit.path.points.length-1)) {
          if(hit.index===0) {hit.path.points.reverse();hit.path.points.forEach(a=>{[a.in,a.out]=[a.out,a.in];}); selectedPoint=hit.path.points.length-1;gesture.index=selectedPoint;}
          building=hit.path;
        } hooks.refresh(); return true;
      }
      if(tool!=='pen') {selectedPath=null;hooks.refresh();return true;}
      hooks.history();
      if(!building) {building={points:[],closed:false,fill:false,gray:100};doc.active.paths.push(building);}
      const p={x,y,in:{x,y},out:{x,y}};building.points.push(p);selectedPath=building;selectedPoint=building.points.length-1;
      gesture={path:building,index:selectedPoint,key:'new',start:{x,y}};changed();return true;
    }
    function moveVector(e,x,y) {
      lastPointer={x,y};
      if(hooks.currentTool()==='transform'){transform.move(e,x,y);return true;}
      if(gesture?.key==='global')return updatePathSelection(e,x,y);
      if(hooks.currentTool()==='builder') {
        prepareBuilder(); const pt=new (scope().Point)(x,y); hover=builder?.regions.findIndex(r=>r.geometry.bounds.contains(pt) && r.geometry.contains(pt)) ?? -1;
        if(builderDrag) pickRegion(e,x,y); hooks.refresh(); return true;
      }
      if(!gesture) return updateHover(e,x,y);
      const dx=x-gesture.start.x,dy=y-gesture.start.y;
      if(gesture.key==='segment'){
        gesture.indices.forEach((index,i)=>{const o=gesture.original[i];gesture.path.points[index]={...o,x:o.x+dx,y:o.y+dy,in:{x:o.in.x+dx,y:o.in.y+dy},out:{x:o.out.x+dx,y:o.out.y+dy}};});
      } else {
        const p=gesture.path.points[gesture.index];
        if(gesture.key==='anchor') {
          const o=gesture.original;Object.assign(p,{x:o.x+dx,y:o.y+dy,in:{x:o.in.x+dx,y:o.in.y+dy},out:{x:o.out.x+dx,y:o.out.y+dy}});
        } else {
          if(gesture.key==='convert'&&Math.hypot(dx,dy)<.75&&!gesture.dragged)return true;
          if(gesture.key==='convert')gesture.dragged=true;
          let hx=x,hy=y;if(e.shiftKey){const angle=Math.round(Math.atan2(y-p.y,x-p.x)/(Math.PI/4))*Math.PI/4,length=Math.hypot(x-p.x,y-p.y);hx=p.x+Math.cos(angle)*length;hy=p.y+Math.sin(angle)*length;}
          const fresh=['new','convert'].includes(gesture.key),key=fresh?'out':gesture.key;p[key]={x:hx,y:hy};
          if(gesture.key==='convert'||!e.altKey){
            const opposite=key==='in'?'out':'in';
            const length=fresh?Math.hypot(hx-p.x,hy-p.y):Math.hypot(gesture.original[opposite].x-p.x,gesture.original[opposite].y-p.y),d=Math.max(.001,Math.hypot(hx-p.x,hy-p.y));
            p[opposite]={x:p.x+(p.x-hx)/d*length,y:p.y+(p.y-hy)/d*length};
          }
        }
      } hooks.refresh(); return true;
    }
    function togglePoint(path,index) {
      const p=path.points[index];
      if(Math.hypot(p.in.x-p.x,p.in.y-p.y)>.001||Math.hypot(p.out.x-p.x,p.out.y-p.y)>.001){p.in={x:p.x,y:p.y};p.out={x:p.x,y:p.y};return;}
      const prev=index>0?path.points[index-1]:path.closed?path.points.at(-1):null,next=index<path.points.length-1?path.points[index+1]:path.closed?path.points[0]:null;
      const a=prev||p,b=next||p;let dx=b.x-a.x,dy=b.y-a.y;if(!prev&&!next){dx=1;dy=0;}
      const length=prev&&next?Math.max(1,Math.min(Math.hypot(p.x-prev.x,p.y-prev.y),Math.hypot(p.x-next.x,p.y-next.y))/3):prev||next?Math.max(1,Math.hypot(dx,dy)/3):24,d=Math.max(.001,Math.hypot(dx,dy));
      p.in={x:p.x-dx/d*length,y:p.y-dy/d*length};p.out={x:p.x+dx/d*length,y:p.y+dy/d*length};
    }
    function endVector() {
      if(transform.end())return true;
      const handled=!!gesture || builderDrag,wasVector=!!gesture;
      if(gesture?.key==='global'&&gesture.mode==='marquee')finishMarquee(gesture);
      if(gesture?.key==='convert'&&!gesture.dragged)togglePoint(gesture.path,gesture.index);
      gesture=null;builderDrag=false;lastRegion=-1;
      if(wasVector)changed();else if(handled)hooks.refresh();return handled;
    }
    const builderSources = () => doc.layers.filter(l => l.type === 'path' && shown(l) && l.opacity > 0);
    function prepareBuilder() {
      const mode=$('builderSource').value;
      const sources=builderSources();
      const signature=JSON.stringify([mode,sources]);if(signature===builderSignature) return;
      builderSignature=signature;builder={regions:[],selected:new Set()};hover=-1;
      try {
        const s=scope(), operands=[],paths=[];s.project.clear();
        sources.forEach(l=>api.paintGroups(l.paths).forEach(group=>{
          group.filter(p=>p.points.length>=2).forEach(p=>paths.push(api.toPaper(s,[p])));
          if(group.length && group.every(p=>p.closed && p.points.length>=3)) operands.push(api.toPaper(s,group));
        }));
        const regions=mode==='enclosed'?window.OrionShapeRegions.enclosed(s,paths):api.decompose(s,operands);
        builder.regions=regions.map((geometry,i)=>({geometry,pathData:api.fromPaper(geometry,100,`region-${i}`).map(api.pathData).join(' ')}));
        message($('builderStatus'),regions.length
          ? 'Regions · {0} · Click or drag to add, Alt to remove, Enter to create the mask.'
          : 'No regions found. Close a path or choose Enclosed regions.',regions.length);
      } catch(error) { $('builderStatus').textContent=t('Shape Builder')+' · '+error.message; }
    }
    function pickRegion(e,x,y) {
      if(!builder) return; const pt=new (scope().Point)(x,y);
      const index=builder.regions.findIndex(r=>r.geometry.bounds.contains(pt) && r.geometry.contains(pt));
      if(index<0 || index===lastRegion) return;lastRegion=index;
      const subtract=e.altKey || $('builderMode').value==='subtract';
      if(subtract) builder.selected.delete(index);else builder.selected.add(index);hooks.refresh();
    }
    $('builderSource').onchange=()=>{builderSignature='';prepareBuilder();hooks.refresh();};
    $('builderClear').onclick=()=>{builder?.selected.clear();hooks.refresh();};
    $('builderGray').oninput=()=>$('builderGrayValue').textContent=`${$('builderGray').value}%`;
    $('builderValidate').onclick=()=>{
      if(!builder?.selected.size || hooks.busy()) return;
      try {
        const selected=[...builder.selected].map(i=>builder.regions[i].geometry);let result=selected[0].clone({insert:false});
        selected.slice(1).forEach(r=>result=result.unite(r,{insert:false}));
        // Rasterize the union once at image resolution, preserving holes and antialiased edges.
        const canvas=document.createElement('canvas');
        canvas.width=doc.width; canvas.height=doc.height;
        const ctx=canvas.getContext('2d');
        ctx.fill(new Path2D(result.pathData), 'evenodd');
        const rgba=ctx.getImageData(0,0,doc.width,doc.height).data;
        const gray=Number($('builderGray').value)/100;
        hooks.history(); endSolo(); reset();
        const layer=doc.add('pixel');
        for(let i=0;i<layer.pixels.length;i++) layer.pixels[i]=Math.round(rgba[4*i+3]*gray);
        layer.name='Shape Builder';
        bindActive(); changed(); status('Masque pixels créé. Les tracés restent éditables.');
      } catch(error) {status(t('Shape Builder')+' · '+error.message);}
    };
    function key(e) {
      if(e.ctrlKey || e.metaKey) return false;
      if(transform.busy()){
        if(e.key==='Escape') transform.end(true);
        return true;
      }
      if(e.key==='Enter' && hooks.currentTool()==='builder') {$('builderValidate').click();return true;}
      if(['Enter','Escape'].includes(e.key) && building) {finish();return true;}
      if(e.key==='Escape' && hooks.currentTool()==='builder') {$('builderClear').click();return true;}
      if(e.key==='Escape'&&hooks.currentTool()==='pathSelect'){pathSelection=[];hooks.refresh();return true;}
      if(['Delete','Backspace'].includes(e.key)&&!hooks.busy()&&!gesture){
        if(hooks.currentTool()==='pathSelect'&&selectionItems().length){
          hooks.history();pathSelection.forEach(item=>item.layer.paths=item.layer.paths.filter(p=>!item.paths.includes(p)));reset();changed();return true;
        }
      }
      if(['Delete','Backspace'].includes(e.key) && !hooks.busy()&&!gesture&&writable('path') && selectedPath && ['pen','pointAdd','pointDelete','pointConvert','pointSelect','segmentSelect'].includes(hooks.currentTool())) {
        if(selectedSegment>=0){
          hooks.history();const p=selectedPath,i=selectedSegment;
          if(p.closed){p.points=[...p.points.slice(i+1),...p.points.slice(0,i+1)];p.closed=false;}
          else{const right={...p,points:p.points.slice(i+1)};p.points=p.points.slice(0,i+1);doc.active.paths.push(right);}
          selectedSegment=-1;changed();
        }else if(selectedPoint>=0) {hooks.history(); selectedPath.points.splice(selectedPoint,1); selectedPoint=-1; changed();}
        else $('pathRemove').click();return true;
      }
      if(e.key==='Delete' && !e.target.matches('input')){if(!hooks.busy()&&!gesture)$('layerDelete').click();return true;}
      const shortcut={p:'pen',v:'pathSelect',d:'pointSelect',f:'builder',r:'transform'}[e.key.toLowerCase()];
      if(shortcut) {hooks.tool(shortcut);return true;} return false;
    }
    function toolChanged(name) { transform.reset(); if(name!=='pen') building=null; gesture=null;builderDrag=false;penHover=null; if(name==='builder') prepareBuilder();if(name!=='pathSelect')pathSelection=[]; }
    function deselect(){
      pathSelection=[]; selectedPath=null; selectedPoint=selectedSegment=-1;
      builder?.selected.clear();
      renderList();hooks.refresh();
    }
    function restore(state) {reset();doc.restore(state);cache.clear();bindActive();renderList();hooks.refresh();}
    function load(state) {reset();doc.load(state);cache.clear();bindActive();renderList();hooks.refresh();}
    window.addEventListener('maskpro:language',()=>{renderList();hooks.refresh();});
    bindActive();renderList();
    return {doc,render,composite,prepareMask,startVector,moveVector,endVector,key,toolChanged,restore,load,modifiers:e=>{if(lastPointer)updateHover(e,lastPointer.x,lastPointer.y);},
      snapshot:()=>doc.snapshot(),serialize:()=>doc.serialize(),
      pixelEditable:()=>{if(writable('pixel'))return true;status('Sélectionnez un calque pixels visible pour cet outil.');return false;},
      invalidatePixels:()=>{if(doc.active?.type==='pixel')cache.delete(doc.active.id);transform.reset();view.invalidate();},
      syncView:view.sync,vectorCursor,deselect,cancelTransform:()=>transform.end(true),transforming:transform.busy,
      busy:()=>!!gesture || builderDrag || transform.busy(),reset,changed};
  };
})();
