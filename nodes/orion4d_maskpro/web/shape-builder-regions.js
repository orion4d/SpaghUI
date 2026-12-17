/* Shape Builder topology helpers. Paper.js owns curve intersections and booleans.
 * This module only indexes bounds and walks the faces of its split Bézier graph.
 * No polygon approximation, no source mutations, no object-count limits. */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.OrionShapeRegions = api;
})(typeof window !== 'undefined' ? window : globalThis, function () {
  'use strict';
  const overlaps = (a, b) => a.left <= b.right && a.right >= b.left && a.top <= b.bottom && a.bottom >= b.top;
  function index(items) {
    if (!items.length) return null;
    const bounds = items.reduce((a, item) => ({ left: Math.min(a.left, item.bounds.left), top: Math.min(a.top, item.bounds.top), right: Math.max(a.right, item.bounds.right), bottom: Math.max(a.bottom, item.bounds.bottom) }), { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity });
    if (items.length <= 8) return { bounds, items };
    const axis = bounds.right - bounds.left >= bounds.bottom - bounds.top ? 'left' : 'top';
    const sorted = items.slice().sort((a, b) => a.bounds[axis] - b.bounds[axis]);
    const middle = sorted.length >> 1;
    return { bounds, a: index(sorted.slice(0, middle)), b: index(sorted.slice(middle)) };
  }
  function query(tree, bounds, out = []) {
    if (!tree || !overlaps(tree.bounds, bounds)) return out;
    if (tree.items) tree.items.forEach(item => { if (overlaps(item.bounds, bounds)) out.push(item); });
    else { query(tree.a, bounds, out); query(tree.b, bounds, out); }
    return out;
  }
  function enclosed(scope, paths, intersections = new Map()) {
    // Work with detached copies supplied by the host. All split parameters are
    // taken from Paper's own CurveLocation values, including overlap endpoints.
    const cuts = new Map();
    paths.forEach(path => path.curves.forEach(curve => cuts.set(curve, [0, 1])));
    const add = location => {
      if (!location) return;
      const list = cuts.get(location.curve);
      if (list && Number.isFinite(location.time)) list.push(location.time);
    };
    const sorted = paths.map((path, i) => ({ path, i, bounds: path.bounds })).sort((a,b) => a.bounds.left - b.bounds.left);
    for (let i = 0; i < sorted.length; i++) {
      const a = sorted[i];
      for (let j = i; j < sorted.length; j++) {
        const b = sorted[j];
        if (b.bounds.left > a.bounds.right + 1e-8) break;
        if (!overlaps(a.bounds, b.bounds)) continue;
        const key = `${Math.min(a.i,b.i)}:${Math.max(a.i,b.i)}`;
        let hits = intersections.get(key);
        if (!hits) {
          hits = a.path.getIntersections(b.path).map(h => [h.curve.index, h.time, h.intersection.curve.index, h.intersection.time]);
          intersections.set(key, hits);
        }
        hits.forEach(([ai, at, bi, bt]) => { add({curve:a.path.curves[ai],time:at}); add({curve:b.path.curves[bi],time:bt}); });
      }
    }
    const nodes = [], buckets = new Map(), edges = [], seen = new Set();
    const epsilon = 1e-7;
    const vertex = point => {
      const x = Math.round(point.x / epsilon), y = Math.round(point.y / epsilon);
      for (let dx=-1; dx<=1; dx++) for (let dy=-1; dy<=1; dy++) {
        const found = (buckets.get(`${x+dx},${y+dy}`) || []).find(n => n.point.getDistance(point) <= epsilon);
        if (found) return found;
      }
      const n = { id:nodes.length, point:point.clone(), edges:[] }; nodes.push(n);
      const key = `${x},${y}`; if (!buckets.has(key)) buckets.set(key, []); buckets.get(key).push(n); return n;
    };
    cuts.forEach((times, curve) => {
      times.sort((a,b) => a-b);
      times = times.filter((t,i) => !i || t-times[i-1] > 1e-9);
      for (let i=1; i<times.length; i++) {
        const part = curve.getPart(times[i-1],times[i]);
        if (part.length < epsilon) continue;
        const from = vertex(part.point1), to = vertex(part.point2);
        const samples = [0,.25,.5,.75,1].map(t => {const p=part.getPointAtTime(t); return `${Math.round(p.x/epsilon)},${Math.round(p.y/epsilon)}`;});
        const forward = samples.join(';'), reverse = samples.slice().reverse().join(';');
        // Coincident straight segments can have different cubic parameterizations
        // after subdivision. Their endpoints identify the same geometric edge.
        const key = part.isStraight() ? `line:${Math.min(from.id,to.id)}:${Math.max(from.id,to.id)}` : forward < reverse ? forward : reverse;
        if (seen.has(key)) continue; seen.add(key);
        const edge = { id:edges.length, from, to, part }; edges.push(edge);
        from.edges.push(edge); to.edges.push(edge);
      }
    });
    // Remove graph bridges: dangling strokes and links between two closed
    // islands are boundaries of no face. Iterative Tarjan avoids recursion limits.
    let clock = 0;
    for (const start of nodes) {
      if (start.order) continue;
      start.order = start.low = ++clock;
      const stack = [{ node:start, parent:null, edge:null, next:0 }];
      while (stack.length) {
        const frame = stack[stack.length-1], node = frame.node;
        if (frame.next < node.edges.length) {
          const edge = node.edges[frame.next++]; if (edge === frame.edge) continue;
          const other = edge.from === node ? edge.to : edge.from;
          if (!other.order) { other.order=other.low=++clock; stack.push({node:other,parent:node,edge,next:0}); }
          else node.low = Math.min(node.low,other.order);
        } else {
          stack.pop();
          if (frame.parent) { if (node.low > frame.parent.order) frame.edge.bridge=true; frame.parent.low=Math.min(frame.parent.low,node.low); }
        }
      }
    }
    nodes.forEach(node => { node.out=[]; });
    const halves = [];
    edges.filter(edge => !edge.bridge).forEach(edge => {
      const make = (from,to,part) => {
        let tangent = part.getTangentAtTime(0);
        if (!tangent || tangent.length < 1e-10) tangent = part.getPointAtTime(.001).subtract(part.point1);
        const chord=part.getPointAtTime(.0001).subtract(part.point1);
        const angle=(Math.atan2(tangent.y,tangent.x)+Math.PI*2)%(Math.PI*2);
        // At a tangency two edges have the same tangent but lie on opposite
        // sides. Their near-endpoint bending orders the half-edges correctly.
        const bend=Math.atan2(tangent.cross(chord),tangent.dot(chord));
        const half = {from,to,part,angle,bend};
        from.out.push(half); halves.push(half); return half;
      };
      const a=make(edge.from,edge.to,edge.part), b=make(edge.to,edge.from,edge.part.reversed()); a.twin=b;b.twin=a;
    });
    nodes.forEach(node => node.out.sort((a,b) => Math.abs(a.angle-b.angle)>1e-9?a.angle-b.angle:a.bend-b.bend));
    halves.forEach(half => { const list=half.to.out; half.next=list[(list.indexOf(half.twin)+list.length-1)%list.length]; });
    const rings = [];
    for (const start of halves) {
      if (start.used) continue;
      const loop = []; let edge=start;
      do { if (!edge || edge.used) break; edge.used=true;loop.push(edge);edge=edge.next; } while(edge!==start);
      if (edge!==start || !loop.length) continue;
      const segments=loop.map((half,i) => new scope.Segment(half.from.point,
        loop[(i+loop.length-1)%loop.length].part.segment2.handleIn, half.part.segment1.handleOut));
      const ring=new scope.Path({insert:false,closed:true,segments});
      if (Math.abs(ring.area)>1e-6) rings.push(ring);
    }
    const faces=rings.filter(ring=>ring.area>0).map(ring=>({ring,holes:[]}));
    rings.filter(ring=>ring.area<0).forEach(hole=>{
      const p=hole.getInteriorPoint();
      const parent=faces.filter(face=>face.ring.area>Math.abs(hole.area)+1e-6 && face.ring.contains(p)).sort((a,b)=>a.ring.area-b.ring.area)[0];
      if(parent) parent.holes.push(hole);
    });
    return faces.map(({ring,holes})=>holes.length ? new scope.CompoundPath({insert:false,children:[ring,...holes]}) : ring);
  }
  return { index, query, overlaps, enclosed };
});
