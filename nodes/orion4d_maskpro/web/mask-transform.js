// Pixel transforms stay in document coordinates. Reuse the initial bitmap across
// successive gestures so a rotate/scale sequence only resamples the original.
(() => {
  const targets=[[-1,-1],[1,-1],[1,1],[-1,1]];
  function rotate(x,y,angle){
    const c=Math.cos(angle),s=Math.sin(angle);
    return {x:x*c-y*s,y:x*s+y*c};
  }
  function world(frame,x,y){
    const v=rotate(x,y,frame.angle);
    return {x:v.x+frame.x,y:v.y+frame.y};
  }
  function bounds(layer,width,height){
    let left=width,top=height,right=0,bottom=0;
    for(let i=0;i<layer.pixels.length;i++){
      if(!layer.pixels[i]) continue;
      const x=i%width,y=Math.floor(i/width);
      left=Math.min(x,left);right=Math.max(x+1,right);
      top=Math.min(y,top);bottom=Math.max(y+1,bottom);
    }
    return right>left ? {x:(left+right)/2,y:(top+bottom)/2,w:right-left,h:bottom-top,angle:0} : null;
  }

  window.createMaskTransform=({doc,zoom,history,refresh,source,commit,el,guides,status})=>{
    let layer=null,original=null,frame=null,bitmap=null,drag=null;
    const overlay=document.getElementById('overlay');
    function reset(){
      layer=original=frame=bitmap=drag=null;
    }
    function matrix(){
      return new DOMMatrix().translate(frame.x,frame.y).rotate(frame.angle*180/Math.PI)
        .scale(frame.w/original.w,frame.h/original.h).translate(-original.x,-original.y);
    }
    function handles(){
      const corners=targets.map(([sx,sy])=>world(frame,sx*frame.w/2,sy*frame.h/2));
      const top=world(frame,0,-frame.h/2);
      let knob=world(frame,0,-frame.h/2-26/zoom());
      // A mask touching the top edge still needs a reachable rotation handle.
      if(knob.y*zoom()<6) knob=world(frame,0,-frame.h/2+26/zoom());
      return {corners,top,knob};
    }
    function render(){
      if(doc.active!==layer){
        reset(); layer=doc.active;
        if(!layer || layer.type!=='pixel' || layer.locked || !layer.visible){
          status('Sélectionnez un calque pixels visible à transformer.');
          return;
        }
        original=frame=bounds(layer,doc.width,doc.height);
        if(!frame){status('Le masque sélectionné est vide.');return;}
      }
      if(!frame) return;
      const angle=Math.round(frame.angle*180/Math.PI*10)/10;
      status(`${window.MaskProI18n.t('Mask')} · ${Math.round(frame.w)} × ${Math.round(frame.h)} px · ${angle}°`);
      const z=zoom(),r=4/z,{corners,top,knob}=handles();
      const group=el('g',{id:'maskFrame',stroke:'#22d3ee','stroke-width':1.4/z,fill:'#fff'});
      const points=corners.map(p=>p.x+','+p.y).join(' ');
      group.append(el('polygon',{points,fill:'none',stroke:'#041827','stroke-width':2.6/z}),
        el('polygon',{points,fill:'none'}),el('line',{x1:top.x,y1:top.y,x2:knob.x,y2:knob.y}));
      corners.forEach((p,i)=>group.appendChild(el('rect',{
        x:p.x-r,y:p.y-r,width:2*r,height:2*r,'data-mask-handle':'scale-'+i
      })));
      group.appendChild(el('circle',{cx:knob.x,cy:knob.y,r:5/z,'data-mask-handle':'rotate'}));
      guides.appendChild(group);
    }
    function hit(x,y){
      if(!frame) return null;
      const {corners,knob}=handles(),distance=p=>Math.hypot(p.x-x,p.y-y)*zoom();
      if(distance(knob)<9) return {mode:'rotate',cursor:'alias'};
      const pos=rotate(x-frame.x,y-frame.y,-frame.angle);
      const inside=Math.abs(pos.x)<=frame.w/2 && Math.abs(pos.y)<=frame.h/2;
      const index=corners.findIndex(p=>distance(p)<8);
      // Leave the middle of even a tiny mask available for moving.
      if(index>=0 && !(inside && Math.abs(pos.x)<frame.w/4 && Math.abs(pos.y)<frame.h/4))
        return {mode:'scale',index,cursor:index%2?'nesw-resize':'nwse-resize'};
      return inside ? {mode:'move',cursor:'move'} : null;
    }
    function start(event,x,y){
      const target=hit(x,y);
      if(!target || event.button!==0) return;
      if(!bitmap) bitmap=source(layer);
      drag={...target,x,y,base:frame};
    }
    function move(event,x,y){
      if(!drag){overlay.style.cursor=hit(x,y)?.cursor || 'default';return;}
      const {mode,base,index}=drag;
      let dx=x-drag.x,dy=y-drag.y;
      if(mode==='move'){
        if(event.shiftKey){if(Math.abs(dx)>Math.abs(dy))dy=0;else dx=0;}
        frame={...base,x:base.x+Math.round(dx),y:base.y+Math.round(dy)};
      }else if(mode==='rotate'){
        let a=base.angle+Math.atan2(y-base.y,x-base.x)-Math.atan2(drag.y-base.y,drag.x-base.x);
        if(event.shiftKey) a=Math.round(a*12/Math.PI)*Math.PI/12;
        frame={...base,angle:a};
      }else{
        const [sx,sy]=targets[index],d=rotate(dx,dy,-base.angle);
        let w=Math.max(1,base.w+sx*d.x),h=Math.max(1,base.h+sy*d.y);
        if(event.shiftKey){
          const k=Math.max(1/base.w,1/base.h,(w*base.w+h*base.h)/(base.w**2+base.h**2));
          w=base.w*k;h=base.h*k;
        }
        const center=world(base,sx*(w-base.w)/2,sy*(h-base.h)/2);
        frame={...center,w,h,angle:base.angle};
      }
      overlay.style.cursor=drag.cursor;
      refresh();
    }
    function end(cancel=false){
      if(!drag) return false;
      const {base}=drag;
      drag=null;
      if(cancel || Object.keys(base).every(k=>Math.abs(base[k]-frame[k])<1e-7)){
        frame=base;refresh();return true;
      }
      const c=document.createElement('canvas');
      c.width=doc.width;c.height=doc.height;
      const ctx=c.getContext('2d');
      ctx.setTransform(matrix());
      ctx.drawImage(bitmap,0,0);
      const rgba=ctx.getImageData(0,0,c.width,c.height).data;
      history();
      for(let i=0;i<layer.pixels.length;i++) layer.pixels[i]=Math.round(rgba[4*i]*rgba[4*i+3]/255);
      commit(layer);
      if(layer.protectTransparency) reset();
      refresh();
      return true;
    }
    return {render,start,move,end,reset,busy:()=>!!drag,preview:()=>drag && {bitmap,matrix:matrix()}};
  };
})();
