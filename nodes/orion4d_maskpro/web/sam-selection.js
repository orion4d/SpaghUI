// SAM guides live in the scaled image stage, separate from the editable mask.
export function createSamSelection(canvas, activate, report, changed) {
  const $ = id => document.getElementById(id);
  const buttons = [...document.querySelectorAll("[data-sam-mode]")];
  const guides = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  guides.id = "samGuides";
  guides.setAttribute("aria-hidden", "true");
  canvas.parentNode.append(guides);
  let mode = "include", active = false, drag = null;
  const marks = [];

  function coords(event) {
    const rect = canvas.getBoundingClientRect();
    const unit = n => Math.round(Math.max(0, Math.min(1, n)) * 1e6) / 1e6;
    return [unit((event.clientX - rect.left) / rect.width), unit((event.clientY - rect.top) / rect.height)];
  }

  function draw() {
    guides.replaceChildren();
    guides.style.display = active ? "block" : "none";
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(active && mode === button.dataset.samMode));
    }
    $("samUndo").disabled = $("samClear").disabled = !marks.length;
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
    function box([x,y,u,v]) {
      const rect = {x: x*w, y: y*h, width: (u-x)*w, height: (v-y)*h};
      add("rect", {...rect, fill: "#44ddff12", stroke: "#061627", "stroke-width": 4/scale});
      add("rect", {...rect, fill: "none", stroke: "#60e8ff", "stroke-width": 2/scale});
    }
    for (const mark of marks) if (mark.length === 4) box(mark);
    if (drag) box(bounds(drag.from, drag.to));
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
    marks.push(mark);
    draw();
    changed();
  }

  function start(event) {
    event.preventDefault();
    if (drag || ![0,2].includes(event.button)) return;
    const xy = coords(event);
    if (event.button === 0 && (mode === "box" || event.shiftKey)) {
      canvas.setPointerCapture(event.pointerId);
      drag = {id:event.pointerId, from:xy, to:xy};
    } else {
      append([...xy, event.button === 2 || mode === "exclude" ? 0 : 1]);
    }
  }
  canvas.addEventListener("pointermove", e => {
    if (drag?.id !== e.pointerId) return;
    drag.to = coords(e);
    draw();
  });
  canvas.addEventListener("pointerup", e => {
    if (drag?.id !== e.pointerId) return;
    const rect = bounds(drag.from, coords(e));
    drag = null;
    if ((rect[2]-rect[0])*canvas.width >= 1 && (rect[3]-rect[1])*canvas.height >= 1) append(rect);
    else draw();
  });
  function cancel() {
    if (!drag) return;
    drag = null;
    draw();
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
    if (drag) cancel();
    else if (marks.length) { marks.pop(); draw(); changed(); }
  }
  $("samUndo").onclick = undo;
  $("samClear").onclick = () => { marks.length = 0; drag = null; draw(); changed(); };

  function value(silent = false) {
    const points = marks.filter(m => m.length === 3);
    const boxes = marks.filter(m => m.length === 4);
    if (drag || (!boxes.length && !points.some(p => p[2]))) {
      if (!silent) report("Add a positive point or a rectangle.");
      return null;
    }
    return JSON.stringify({points, boxes});
  }

  return {start, undo, value, draw, setActive(on) {
    active = on;
    if (!on) drag = null;
    draw();
  }};
}
