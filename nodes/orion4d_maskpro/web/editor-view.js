// Screen-only overlays and reduced previews. None of these are part of the mask.
(() => {
  const $ = id => document.getElementById(id);
  const clamp = (n,min,max) => Math.min(max,Math.max(min,n));

  window.createMaskProView = ({doc, surface, refresh}) => {
    const {width:w, height:h} = doc;
    const center=$('center'), stage=$('stage'), map=$('navMap'), image=$('navImage');
    const view=$('navView'), color=$('maskColor'), opacity=$('maskOpacity'), grid=$('pixelGrid');
    const gridOverlay=document.createElement('div');
    gridOverlay.id='pixelGridOverlay';
    gridOverlay.hidden=true;
    $('canvasWorkspace').insertBefore(gridOverlay,$('selectionOutline'));
    const ratio=Math.min(460/w,280/h);
    image.width=Math.max(1,Math.round(w*ratio));
    image.height=Math.max(1,Math.round(h*ratio));
    map.style.width=image.width/2+'px';
    const matte=document.createElement('canvas');
    matte.width=image.width;matte.height=image.height;
    const key='maskpro.view.v1';
    try {
      const prefs=JSON.parse(localStorage.getItem(key));
      if(prefs){
        color.value=prefs.color;opacity.value=prefs.opacity;grid.checked=prefs.grid;
      }
    } catch { /* Defaults also work when storage is disabled. */ }
    const rgb=()=>color.value.slice(1).match(/../g).map(v=>parseInt(v,16));
    function matrix(){
      const [r,g,b]=rgb().map(c=>c/255);
      return `0 0 0 0 ${r}  0 0 0 0 ${g}  0 0 0 0 ${b}  ${opacity.value/100} 0 0 0 0`;
    }
    function sync(){
      const rect=stage.getBoundingClientRect(), viewport=center.getBoundingClientRect();
      const z=rect.width/w;
      if(!z) return;
      const x=rect.left-viewport.left, y=rect.top-viewport.top;
      const vw=center.clientWidth,vh=center.clientHeight;
      const left=Math.max(0,-x),top=Math.max(0,-y);
      const width=Math.max(0,Math.min(w*z,vw-x)-left);
      const height=Math.max(0,Math.min(h*z,vh-y)-top);
      const nw=map.clientWidth, nh=map.clientHeight;
      const bw=Math.min(nw,Math.max(4,nw*width/(w*z)));
      const bh=Math.min(nh,Math.max(4,nh*height/(h*z)));
      const bx=clamp(nw*(left+width/2)/(w*z)-bw/2,0,nw-bw);
      const by=clamp(nh*(top+height/2)/(h*z)-bh/2,0,nh-bh);
      Object.assign(view.style,{left:bx+'px',top:by+'px',width:bw+'px',height:bh+'px'});
      $('navZoom').textContent=Math.round(z*100)+' %';
      gridOverlay.hidden=!grid.checked || z<8;
      if(!gridOverlay.hidden) Object.assign(gridOverlay.style,{
        left:Math.max(0,x)+'px',top:Math.max(0,y)+'px',width:width+'px',height:height+'px',
        backgroundSize:z+'px '+z+'px',backgroundPosition:-left+'px '+(-top)+'px'
      });
    }
    let drag=null;
    function navigate(event){
      if(!drag) return;
      const box=map.getBoundingClientRect(), rect=stage.getBoundingClientRect();
      center.scrollLeft=(event.clientX-box.left-drag.x)*rect.width/box.width-center.clientWidth/2;
      center.scrollTop=(event.clientY-box.top-drag.y)*rect.height/box.height-center.clientHeight/2;
      sync();
    }
    map.onpointerdown=e=>{
      if(e.button!==0) return;
      e.preventDefault();map.setPointerCapture(e.pointerId);
      const b=view.getBoundingClientRect(), inside=e.target===view;
      drag=inside ? {x:e.clientX-b.left-b.width/2,y:e.clientY-b.top-b.height/2} : {x:0,y:0};
      if(!inside) navigate(e);
    };
    map.onpointermove=navigate;
    map.onlostpointercapture=()=>{drag=null;};
    center.addEventListener('scroll',sync,{passive:true});
    new ResizeObserver(sync).observe(map);

    function paintPaths(ctx,layer,scale,lines){
      ctx.save();ctx.scale(scale,scale);
      for(const paths of window.MaskProLayers.paintGroups(layer.paths)){
        const draw=lines ? paths : paths.filter(p=>p.fill && p.closed);
        if(!draw.length) continue;
        const path=new Path2D(draw.map(window.MaskProLayers.pathData).join(' '));
        if(lines){
          ctx.strokeStyle='#5de9ff';ctx.lineWidth=2/scale;ctx.stroke(path);
        } else {
          const g=Math.round(255*paths[0].gray/100);
          ctx.fillStyle=`rgb(${g},${g},${g})`;ctx.fill(path,'evenodd');
        }
      }
      ctx.restore();
    }
    function thumbnail(layer,canvas){
      const ctx=canvas.getContext('2d'), s=Math.min(canvas.width/w,canvas.height/h);
      ctx.clearRect(0,0,canvas.width,canvas.height);
      ctx.save();ctx.translate((canvas.width-w*s)/2,(canvas.height-h*s)/2);
      if(layer.type==='path') paintPaths(ctx,layer,s,true);
      else ctx.drawImage(layer.type==='image'?$('img'):surface(layer),0,0,w*s,h*s);
      ctx.restore();
    }
    function drawMiniatures(){
      const ctx=image.getContext('2d'), mask=matte.getContext('2d',{willReadFrequently:true});
      const {width,height}=image, only=$('maskOnly').checked;
      ctx.fillStyle='#121722';ctx.fillRect(0,0,width,height);
      mask.fillStyle='#000';mask.fillRect(0,0,width,height);
      if(doc.layers[0].visible && !only) ctx.drawImage($('img'),0,0,width,height);
      for(const layer of doc.layers){
        const thumb=$('layerList').querySelector(`[data-layer-id="${CSS.escape(layer.id)}"] canvas`);
        if(thumb) thumbnail(layer,thumb);
        if(!layer.visible || layer.type==='image') continue;
        mask.save();mask.globalAlpha=layer.opacity/100;
        if(layer.type==='pixel'){
          mask.globalCompositeOperation='lighten';
          mask.drawImage(surface(layer),0,0,width,height);
        }else paintPaths(mask,layer,ratio,false);
        mask.restore();
      }
      if(!only){
        const pixels=mask.getImageData(0,0,width,height), d=pixels.data,[r,g,b]=rgb();
        for(let i=0;i<d.length;i+=4){
          d[i+3]=d[i]*opacity.value/100;d[i]=r;d[i+1]=g;d[i+2]=b;
        }
        mask.putImageData(pixels,0,0);
      }
      ctx.drawImage(matte,0,0);
      if(!only) for(const layer of doc.layers){
        if(layer.visible && layer.type==='path') paintPaths(ctx,layer,ratio,true);
      }
      sync();
    }
    let scheduled=false;
    function invalidate(){
      if(scheduled) return;
      scheduled=true;
      requestAnimationFrame(()=>{ scheduled=false;drawMiniatures(); });
    }
    function updatePrefs(){
      $('maskPercent').textContent=opacity.value+' %';
      try { localStorage.setItem(key,JSON.stringify({color:color.value,opacity:opacity.value,grid:grid.checked})); } catch {}
      sync();refresh();invalidate();
    }
    for(const input of [color,opacity,grid]) input.addEventListener('input',updatePrefs);
    $('maskPercent').textContent=opacity.value+' %';
    return {matrix,sync,invalidate};
  };
})();
