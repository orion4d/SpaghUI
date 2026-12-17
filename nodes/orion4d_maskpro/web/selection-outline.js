// Adapted from Generative Paint Studio's selection-outline.js for MaskPro's
// single-channel mask. Only this viewport-sized canvas animates.
(() => {

  function boundary(mask, width, height, { x, y, zoom, w, h, dpr }) {
    const path = new Path2D();
    const half = Math.round(dpr) % 2 ? .5 : 0;
    const snap = (n, limit) => Math.min(limit - .5, Math.max(.5, (Math.round(n*dpr) + half)/dpr));
    const X = col => snap(x + col*zoom, w);
    const Y = row => snap(y + row*zoom, h);
    const inside = (col, row) => col >= 0 && col < width && row >= 0 && row < height && mask[row*width + col] >= 128;
    // Read neighbours outside the viewport too, so panning never outlines the viewport itself.
    const left = Math.max(0, Math.ceil(-x/zoom)), right = Math.min(width, Math.floor((w-x)/zoom));
    const top = Math.max(0, Math.ceil(-y/zoom)), bottom = Math.min(height, Math.floor((h-y)/zoom));
    for (let row = top; row <= bottom; row++) {
      let start = -1;
      for (let col = Math.max(0,left-1); col <= right+1; col++) {
        const edge = col <= right && inside(col,row) !== inside(col,row-1);
        if (edge && start < 0) start = col;
        if (!edge && start >= 0) {
          path.moveTo(X(start),Y(row)); path.lineTo(X(col),Y(row)); start = -1;
        }
      }
    }
    for (let col = left; col <= right; col++) {
      let start = -1;
      for (let row = Math.max(0,top-1); row <= bottom+1; row++) {
        const edge = row <= bottom && inside(col,row) !== inside(col-1,row);
        if (edge && start < 0) start = row;
        if (!edge && start >= 0) {
          path.moveTo(X(col),Y(start)); path.lineTo(X(col),Y(row)); start = -1;
        }
      }
    }
    return path;
  }

  window.createMaskProOutline = (viewport, image) => {
    const canvas = document.createElement('canvas');
    canvas.id = 'selectionOutline';
    canvas.hidden = true;
    canvas.setAttribute('aria-hidden', 'true');
    viewport.parentElement.appendChild(canvas);
    const ctx = canvas.getContext('2d');
    // Phase all the short boundary runs together, including single-pixel steps.
    const tile = document.createElement('canvas');
    tile.width = tile.height = 8;
    const ink = tile.getContext('2d');
    for (let i=0; i<8; i++) for (let j=0; j<8; j++) {
      ink.fillStyle = (i+j)%8 < 4 ? '#000' : '#fff';
      ink.fillRect(i,j,1,1);
    }
    const pattern = ctx.createPattern(tile,'repeat');
    let mask = null, cacheKey = '', outline = null, phase = 0, timer = null;
    function setMask(next) {
      mask = next;
      outline = null;
      if (mask && !timer) timer = setInterval(() => {
        phase = (phase+1)%8;
        paint();
      },120);
      if (!mask && timer) { clearInterval(timer); timer = null; }
    }
    let preview = null, start = null, cursor = null;
    function paint() {
      if (!mask && !preview) { canvas.hidden = true; return; }
      const rect = image.getBoundingClientRect(), view = viewport.getBoundingClientRect();
      const w = viewport.clientWidth, h = viewport.clientHeight, dpr = devicePixelRatio || 1;
      const x = rect.left-view.left, y = rect.top-view.top, zoom = rect.width/image.width;
      if (!w || !h || !zoom) return;
      if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
        canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
      }
      canvas.style.width = w+'px'; canvas.style.height = h+'px'; canvas.hidden = false;
      ctx.setTransform(dpr,0,0,dpr,0,0);
      ctx.clearRect(0,0,w,h);
      ctx.lineWidth = 1;
      ctx.imageSmoothingEnabled = false;
      if (mask) {
        const key = [x,y,zoom,w,h,dpr].join(',');
        if (!outline || key !== cacheKey) {
          outline = boundary(mask,image.width,image.height,{x,y,zoom,w,h,dpr});
          cacheKey = key;
        }
        pattern.setTransform(new DOMMatrix().translate(-phase,0));
        ctx.lineCap = 'square'; ctx.strokeStyle = pattern; ctx.stroke(outline);
      }
      if (preview) {
        const screen = new Path2D();
        const half = Math.round(dpr) % 2 ? .5 : 0;
        const align = n => (Math.round(n*dpr)+half)/dpr;
        screen.addPath(preview,new DOMMatrix([zoom,0,0,zoom,align(x),align(y)]));
        ctx.save();
        ctx.lineCap = 'butt'; ctx.lineJoin = 'round';
        ctx.strokeStyle = '#fff'; ctx.stroke(screen);
        ctx.strokeStyle = '#000'; ctx.setLineDash([4,4]); ctx.lineDashOffset = -phase; ctx.stroke(screen);
        if(start){
          const sx=align(x+start.x*zoom), sy=align(y+start.y*zoom);
          ctx.setLineDash([]); ctx.fillStyle='#fff';
          ctx.fillRect(sx-2,sy-2,4,4);ctx.strokeRect(sx-2,sy-2,4,4);
          if(cursor){
            const px=x+cursor.x*zoom, py=y+cursor.y*zoom;
            ctx.beginPath();ctx.arc(px+(px>w-18?-12:12),py+(py<18?12:-12),3.5,0,Math.PI*2);
            ctx.strokeStyle='#fff';ctx.lineWidth=3;ctx.stroke();
            ctx.strokeStyle='#000';ctx.lineWidth=1;ctx.stroke();
          }
        }
        ctx.restore();
      }
    }
    viewport.addEventListener('scroll',paint,{passive:true});
    return {setMask,draw(path,first,pointer){
      preview=path;start=first;cursor=pointer;paint();
    }};
  };
})();
