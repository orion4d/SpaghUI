/* MaskPro mask document. Paths stay in image coordinates until export. */
(function(root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.MaskProLayers = api;
})(typeof window === 'undefined' ? globalThis : window, function() {
  'use strict';
  const clone = value => JSON.parse(JSON.stringify(value));
  function pathData(path) {
    const p = path.points;
    if (!p.length) return '';
    let d = `M${p[0].x},${p[0].y}`;
    for (let i = 1; i < p.length + (path.closed ? 1 : 0); i++) {
      const a = p[(i - 1) % p.length], b = p[i % p.length];
      d += ` C${a.out.x},${a.out.y} ${b.in.x},${b.in.y} ${b.x},${b.y}`;
    }
    return d + (path.closed ? ' Z' : '');
  }
  function paintGroups(paths) {
    const groups = new Map();
    paths.forEach((path, i) => {
      const key = path.compoundId || `single-${i}`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(path);
    });
    return [...groups.values()];
  }
  function toPaper(scope, paths) {
    const children = paths.map(path => new scope.Path({ insert: false, closed: path.closed,
      segments: path.points.map(p => new scope.Segment([p.x, p.y], [p.in.x - p.x, p.in.y - p.y], [p.out.x - p.x, p.out.y - p.y])) }));
    return children.length === 1 ? children[0] : new scope.CompoundPath({ insert: false, children });
  }
  function fromPaper(item, gray = 100, compoundId = null) {
    const leaves = item.children ? item.children.flatMap(child => fromPaper(child, gray, compoundId)) : [{
      closed: item.closed, fill: true, gray, compoundId,
      points: item.segments.map(s => ({ x: s.point.x, y: s.point.y,
        in: { x: s.point.x + s.handleIn.x, y: s.point.y + s.handleIn.y },
        out: { x: s.point.x + s.handleOut.x, y: s.point.y + s.handleOut.y } }))
    }];
    return leaves;
  }
  // Same decomposition as Generative Paint: real cubic booleans, including holes.
  function components(scope, geometry) {
    geometry.reorient(false, true);
    const leaves = geometry.children ? geometry.children : [geometry];
    const outers = leaves.filter(p => Math.abs(p.area) > 1e-6 && p.clockwise).map(path => ({ path, holes: [] }));
    leaves.filter(p => Math.abs(p.area) > 1e-6 && !p.clockwise).forEach(hole => {
      const parent = outers.filter(o => Math.abs(o.path.area) > Math.abs(hole.area) && o.path.contains(hole.getInteriorPoint()))
        .sort((a, b) => Math.abs(a.path.area) - Math.abs(b.path.area))[0];
      if (parent) parent.holes.push(hole);
    });
    return outers.map(o => o.holes.length ? new scope.CompoundPath({ insert: false,
      children: [o.path, ...o.holes].map(p => p.clone({ insert: false })) }) : o.path.clone({ insert: false }));
  }
  function decompose(scope, operands) {
    let regions = [];
    operands.forEach(source => {
      const shape = source.resolveCrossings();
      let remainder = shape.clone({ insert: false }), next = [];
      regions.forEach(region => {
        if (!region.bounds.intersects(shape.bounds)) { next.push(region); return; }
        next.push(...components(scope, region.subtract(shape, { insert: false })),
          ...components(scope, region.intersect(shape, { insert: false })));
        remainder = remainder.subtract(region, { insert: false });
      });
      next.push(...components(scope, remainder)); regions = next;
    });
    return regions;
  }
  class Document {
    constructor(width, height, initial) {
      this.width = width; this.height = height; this.serial = 0;
      this.layers = [
        { id: 'background', type: 'image', name: 'Background', locked: true, visible: true, protectTransparency: true }
      ];
      this.add('pixel', initial);
    }
    get active() { return this.layers.find(l => l.id === this.activeId); }
    add(type, initial) {
      const layer = { id: `layer-${++this.serial}`, name: `${type === 'pixel' ? 'Masque pixels' : 'Path'} ${this.serial}`,
        type, visible: true, locked: false, opacity: 100, protectTransparency: false };
      if (type === 'pixel') layer.pixels = new Uint8ClampedArray(initial || this.width * this.height);
      else layer.paths = [];
      this.layers.push(layer); this.activeId = layer.id; return layer;
    }
    snapshot() {
      return { width: this.width, height: this.height, serial: this.serial, activeId: this.activeId, soloId: this.soloId || null, soloVisibility: this.soloVisibility ? {...this.soloVisibility} : null,
        layers: this.layers.map(l => l.type === 'pixel' ? { ...l, pixels: new Uint8ClampedArray(l.pixels) } : clone(l)) };
    }
    restore(state) {
      if (state.width !== this.width || state.height !== this.height) throw new Error('Dimensions de projet incompatibles.');
      this.layers = state.layers.map(l => l.type === 'pixel' ? { ...l, pixels: new Uint8ClampedArray(l.pixels) } : clone(l));
      this.serial = state.serial; this.activeId = state.activeId;
      this.soloId = this.layers.some(l => l.id === state.soloId) ? state.soloId : null;
      this.soloVisibility = this.soloId && state.soloVisibility ? {...state.soloVisibility} : null;
    }
    serialize() {
      const state = this.snapshot(); state.version = 2;
      state.layers.forEach(l => {
        if (l.type !== 'pixel') return;
        let binary = '';
        for (let i = 0; i < l.pixels.length; i += 8192) binary += String.fromCharCode(...l.pixels.subarray(i, i + 8192));
        l.pixels = btoa(binary);
      });
      return state;
    }
    load(state) {
      if (![1,2].includes(state.version) || !Array.isArray(state.layers)) throw new Error('Projet MaskPro invalide.');
      const decoded = clone(state);
      if (decoded.layers.length < 1 || decoded.layers[0].id !== 'background') throw new Error('Background manquant.');
      if (decoded.version===1) {
        if(decoded.layers[1]?.id!=='main')throw new Error('Calque de base manquant.');
        decoded.layers[0].visible=decoded.layers[1].visible;
        decoded.layers.splice(1,1);
        if(decoded.activeId==='main')decoded.activeId='background';
      }
      decoded.layers.forEach((l, i) => {
        if (i === 0) { l.locked = true; l.type = 'image'; l.name='Background'; l.protectTransparency=true; return; }
        if (!['pixel', 'path'].includes(l.type)) throw new Error('Type de calque invalide.');
        if (l.type === 'pixel') {
          const bytes = atob(l.pixels);
          if (bytes.length !== this.width * this.height) throw new Error('Taille de masque invalide.');
          l.pixels = Uint8ClampedArray.from(bytes, c => c.charCodeAt(0));
        } else {
          if (!Array.isArray(l.paths)) throw new Error('Paths invalides.');
          l.paths.forEach(p => {
            if (!Array.isArray(p.points) || p.points.some(a => ![a.x,a.y,a.in?.x,a.in?.y,a.out?.x,a.out?.y].every(Number.isFinite))) throw new Error('Coordonnées de path invalides.');
          });
        }
        l.opacity = Math.max(0, Math.min(100, Number(l.opacity) || 0));
        l.protectTransparency = Boolean(l.protectTransparency);
        if (l.protectionPixels != null && (typeof l.protectionPixels !== 'string' || atob(l.protectionPixels).length !== this.width*this.height)) throw new Error('Protection de transparence invalide.');
        if (l.protectionPaths != null && (!Array.isArray(l.protectionPaths) || l.protectionPaths.some(p => !Array.isArray(p.points) || p.points.some(a => ![a.x,a.y,a.in?.x,a.in?.y,a.out?.x,a.out?.y].every(Number.isFinite))))) throw new Error('Protection vectorielle invalide.');
      });
      if (new Set(decoded.layers.map(l => l.id)).size !== decoded.layers.length) throw new Error('Identifiants de calques invalides.');
      this.restore(decoded);
      if (!this.active) this.activeId = this.layers.at(-1).id;
    }
  }
  return { Document, pathData, paintGroups, toPaper, fromPaper, components, decompose };
});
