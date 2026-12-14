// Use the existing SpaghUI node extension API, without global editor changes.
const options = [
  ['fused', 'Fused projections', 'Fuse compatible Q/K/V and Gate/Up weights.'],
  ['fused_swiglu', 'Fused SwiGLU', 'Use the compatible Kitchen INT8 activation path.'],
  ['cuda_graph', 'CUDA Graphs', 'Verified CUDA replay with automatic fallback. Flash Decode is selected when supported.'],
];
export const hiddenFields = options.map(([key]) => key);
// Keep disclosure state across native redraws, without adding workflow fields.
const expanded = new Map();
export function render(panel, api) {
  const key = JSON.stringify([api.cacheId, api.nodeId]);
  const details = document.createElement('details');
  details.open = expanded.get(key) === true;
  const summary = document.createElement('summary');
  summary.textContent = 'Advanced Performance';
  summary.style.cursor = 'pointer';
  details.append(summary);
  const fields = document.createElement('div');
  fields.className = 'node-fields';
  const params = api.getParams();
  for (const [name, caption, hint] of options) {
    const row = document.createElement('div');
    row.className = 'node-field';
    const label = document.createElement('label');
    label.className = 'field-control';
    label.title = hint;
    const title = document.createElement('span');
    title.textContent = caption;
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = params[name] !== false;
    checkbox.disabled = api.isConnected(name);
    checkbox.addEventListener('change', () => {
      expanded.set(key, details.open);
      if (!api.setParam(name, checkbox.checked)) checkbox.checked = api.getParams()[name] !== false;
    });
    label.append(title, checkbox);
    row.append(label);
    fields.append(row);
  }
  details.append(fields);
  details.addEventListener('toggle', () => {
    expanded.delete(key);
    expanded.set(key, details.open);
    while (expanded.size > 256) expanded.delete(expanded.keys().next().value);
  });
  panel.append(details);
}
