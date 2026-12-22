// SAM guides live in the scaled image stage, separate from the editable mask.
export function createSamSelection(canvas, activate, report, changed) {
  const $ = id => document.getElementById(id);
  const buttons = [...document.querySelectorAll("[data-sam-mode]")];
  const guides = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  guides.id = "samGuides";
  guides.setAttribute("aria-hidden", "true");
  canvas.parentNode.append(guides);
  let mode = "include", active = false, drag = null;
  const marks = [], history = [];
  const rounded = n => Math.round(n * 1e6) / 1e6;
  const unit = n => rounded(Math.max(0, Math.min(1, n)));
  const same = (a,b) => a.every((value,i) => value === b[i]);

  function remember(action, index, previous = null) {
    history.push({action,index,previous});
    if (history.length > 512) history.shift();
  }

  function coords(event) {
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width, y = (event.clientY - rect.top) / rect.height;
    // During an edit clamp the mark after applying the grab offset, not the pointer.
    return drag?.hit ? [rounded(x),rounded(y)] : [unit(x),unit(y)];
  }

  // Distances in screen pixels keep the targets usable at any zoom.
  const handles = [
    ["nw",0,0], ["ne",1,0], ["se",1,1], ["sw",0,1],
    ["n",.5,0], ["e",1,.5], ["s",.5,1], ["w",0,.5]
  ];
  function boxHandles([x,y,u,v], width, height) {
    return handles.filter(([,a,b]) => (a !== .5 || (u-x)*width >= 24) &&
      (b !== .5 || (v-y)*height >= 24))
      .map(([side,a,b]) => ({side, x:x+a*(u-x), y:y+b*(v-y)}));
  }

  function hitTest(event, [x,y]) {
    if (event.shiftKey) return null;
    const {width,height} = canvas.getBoundingClientRect();
    let best = null, distance = event.pointerType === "touch" ? 16 : 10;
    function test(index, side, cx, cy) {
      const d = Math.hypot((cx-x)*width, (cy-y)*height);
      if (d <= distance) {
        best = {index, side, cursor:side ? side+"-resize" : "grab"};
        distance = d;
      }
    }
    // Points are drawn above rectangles. Keep the box interior free for new clicks.
    marks.forEach((m,i) => { if (m.length === 3) test(i, "", m[0], m[1]); });
    if (best) return best;
    marks.forEach((m,i) => {
      if (m.length === 4) for (const handle of boxHandles(m,width,height)) {
        test(i,handle.side,handle.x,handle.y);
      }
    });
    if (best) return best;

    // Prefer a nearby outline over a filled area, then the topmost box.
    const margin = event.pointerType === "touch" ? 9 : 5;
    let interior = null;
    distance = margin;
    marks.forEach((m,index) => {
      if (m.length !== 4) return;
      const [l,t,r,b] = m;
      const dx = Math.min(x-l,r-x)*width, dy = Math.min(y-t,b-y)*height;
      const edge = Math.min(dx,dy);
      if (Math.abs(edge) <= distance) {
        best = {index, cursor:"move"};
        distance = Math.abs(edge);
      } else if (edge > 0) {
        interior = {index, inside:true, cursor:mode === "box" ? "move" : "crosshair"};
      }
    });
    return best || interior;
  }

  function draw() {
    guides.replaceChildren();
    guides.style.display = active ? "block" : "none";
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(active && mode === button.dataset.samMode));
    }
    $("samUndo").disabled = !history.length;
    $("samClear").disabled = !marks.length;
    if (!active || !canvas.width) return;
    const w = canvas.width, h = canvas.height;
    const scale = canvas.getBoundingClientRect().width / w;
    if (!scale) return;
    guides.setAttribute("width", w);
    guides.setAttribute("height", h);
    function add(tag, attrs, parent = guides) {
      const element = document.createElementNS(guides.namespaceURI, tag);
      for (const [k,v] of Object.entries(attrs)) element.setAttribute(k, v);
      parent.append(element);
      return element;
    }
    function box([x,y,u,v], editable = true) {
      const rect = {x: x*w, y: y*h, width: (u-x)*w, height: (v-y)*h};
      add("rect", {...rect, fill: "#44ddff12", stroke: "#061627", "stroke-width": 4/scale});
      add("rect", {...rect, fill: "none", stroke: "#60e8ff", "stroke-width": 2/scale});
      if (!editable) return;
      const size = 8/scale;
      for (const handle of boxHandles([x,y,u,v],w*scale,h*scale)) {
        add("rect", {"data-handle":handle.side, x:handle.x*w-size/2, y:handle.y*h-size/2,
          width:size, height:size, rx:1.5/scale, fill:"#c5f6ff", stroke:"#073445", "stroke-width":1.5/scale});
      }
    }
    for (const mark of marks) if (mark.length === 4) box(mark);
    if (drag && !drag.hit) box(bounds(drag.from, drag.to),false);
    for (const mark of marks) {
      if (mark.length !== 3) continue;
      const [x,y,include] = mark;
      const g = add("g", {transform: `translate(${x*w} ${y*h}) scale(${1/scale})`});
      add("circle", {r: 9, fill: include ? "#16ad75" : "#df4055", stroke: "#fff", "stroke-width": 1.5}, g);
      add("path", {d: include ? "M-4 0H4M0 -4V4" : "M-4 0H4", stroke: "#fff", "stroke-width": 2}, g);
    }
  }

  function bounds([x,y],[u,v]) {
    return [Math.min(x,u), Math.min(y,v), Math.max(x,u), Math.max(y,v)];
  }

  function append(mark) {
    if (marks.filter(m => m.length === mark.length).length >= 128) {
      draw();
      report("Up to 128 points and 128 rectangles.");
      return;
    }
    remember("add",marks.length);
    marks.push(mark);
    draw();
    changed();
  }

  function start(event) {
    event.preventDefault();
    if (drag || ![0,2].includes(event.button)) return;
    const from = coords(event);
    const hit = hitTest(event,from);
    if (event.button === 2) {
      // Inside a box, point tools still need right-click for a negative prompt.
      if (hit && (!hit.inside || mode === "box")) {
        remember("remove",hit.index,marks[hit.index]);
        marks.splice(hit.index,1);
        canvas.style.cursor = "crosshair";
        draw();
        changed();
      } else append([...from,0]);
      return;
    }
    if (!hit && mode !== "box" && !event.shiftKey) {
      append([...from, mode === "exclude" ? 0 : 1]);
      return;
    }
    canvas.setPointerCapture(event.pointerId);
    drag = {id:event.pointerId, from, to:from, hit, original:hit && marks[hit.index]};
    if (hit?.inside) drag.press = [event.clientX,event.clientY];
    canvas.style.cursor = hit?.cursor === "grab" ? "grabbing" : hit?.cursor || "crosshair";
  }

  function updateDrag(event) {
    // A click adds a point inside the box. Only a deliberate drag moves it.
    if (drag.press) {
      if (Math.hypot(event.clientX-drag.press[0], event.clientY-drag.press[1]) < 4) return;
      drag.press = null;
      canvas.style.cursor = "move";
    }
    const to = coords(event);
    if (same(to,drag.to)) return;
    drag.to = to;
    if (!drag.hit) { draw(); return; }

    const {index,side} = drag.hit, original = drag.original;
    const dx = to[0]-drag.from[0], dy = to[1]-drag.from[1];
    const next = original.slice();
    if (!side && original.length === 4) {
      // Clamp one translation for both corners to preserve the box dimensions.
      const tx = Math.max(-original[0], Math.min(1-original[2],dx));
      const ty = Math.max(-original[1], Math.min(1-original[3],dy));
      for (const i of [0,2]) {
        next[i] = rounded(original[i]+tx);
        next[i+1] = rounded(original[i+1]+ty);
      }
    } else if (!side) {
      next[0] = unit(original[0]+dx);
      next[1] = unit(original[1]+dy);
    } else {
      // Fix the opposite edge. Keep at least one source pixel even at the boundary.
      const minW = Math.ceil(1e6/canvas.width)/1e6, minH = Math.ceil(1e6/canvas.height)/1e6;
      if (side.includes("w")) next[0] = unit(Math.min(original[0]+dx, original[2]-minW));
      if (side.includes("e")) next[2] = unit(Math.max(original[2]+dx, original[0]+minW));
      if (side.includes("n")) next[1] = unit(Math.min(original[1]+dy, original[3]-minH));
      if (side.includes("s")) next[3] = unit(Math.max(original[3]+dy, original[1]+minH));
    }
    if (same(marks[index],next)) return;
    marks[index] = next;
    draw();
    changed();
  }

  canvas.addEventListener("pointermove", e => {
    if (!active) return;
    if (!drag) canvas.style.cursor = hitTest(e,coords(e))?.cursor || "crosshair";
    else if (drag.id === e.pointerId) updateDrag(e);
  });
  canvas.addEventListener("pointerup", e => {
    if (drag?.id !== e.pointerId) return;
    updateDrag(e);
    const {hit,original,from,to,press} = drag;
    drag = null;
    canvas.style.cursor = hit?.cursor || "crosshair";
    if (hit) {
      if (press && mode !== "box") append([...from, mode === "exclude" ? 0 : 1]);
      else if (!same(original,marks[hit.index])) remember("edit",hit.index,original);
      return;
    }
    const rect = bounds(from,to);
    if ((rect[2]-rect[0])*canvas.width >= 1 && (rect[3]-rect[1])*canvas.height >= 1) append(rect);
    else draw();
  });

  function cancel(event) {
    if (!drag || (event?.pointerId != null && drag.id !== event.pointerId)) return false;
    const {id,hit,original} = drag;
    drag = null;
    if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
    canvas.style.cursor = "crosshair";
    if (hit) marks[hit.index] = original;
    draw();
    if (hit && active) changed();
    return true;
  }
  canvas.addEventListener("lostpointercapture", cancel);
  canvas.addEventListener("pointercancel", cancel);
  window.addEventListener("blur", cancel);

  for (const button of buttons) button.onclick = () => {
    mode = button.dataset.samMode;
    activate();
    button.blur();
    draw();
  };
  function undo() {
    if (cancel() || !history.length) return;
    const {action,index,previous} = history.pop();
    if (action === "remove") marks.splice(index,0,previous);
    else if (action === "edit") marks[index] = previous;
    else marks.splice(index,1);
    draw();
    changed();
  }
  $("samUndo").onclick = undo;
  $("samClear").onclick = () => {
    cancel();
    history.length = marks.length = 0;
    draw();
    changed();
  };

  function value(silent = false) {
    const points = marks.filter(m => m.length === 3);
    const boxes = marks.filter(m => m.length === 4);
    if (drag && (!silent || !drag.hit)) return null;
    if (!boxes.length && !points.some(p => p[2])) {
      if (!silent) report("Add a positive point or a rectangle.");
      return null;
    }
    return JSON.stringify({points, boxes});
  }

  return {start, undo, cancel, value, draw, setActive(on) {
    active = on;
    if (!on && cancel()) return;
    draw();
  }};
}
