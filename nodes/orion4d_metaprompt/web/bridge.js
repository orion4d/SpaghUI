// Small persistence adapter for the original standalone MetaPrompt modal UIs.
export const api = { fetchApi: (path, options) => fetch(path, options) };
export const app = { canvas: { setDirty() {} } };
export const replaceFields = true;
export function makeProxy(panel, context) {
  let ready = false, scheduled = false;
  const node = { type: context.type, id: context.nodeId, properties: {},
    widgets: [], widgets_values: [], size: [360, 170],
    inputs: [{ name: "image_1", link: context.isConnected("image_1") ? 1 : null }],
    setDirtyCanvas() {
      if (!ready || scheduled) return;
      scheduled = true;
      queueMicrotask(() => {
        scheduled = false;
        const values = Object.fromEntries(node.widgets.filter(w => w.name in context.params).map(w => [w.name, w.value]));
        context.setParams(values);
      });
    },
    addDOMWidget(name, type, dom) { panel.append(dom); return { name, element: dom }; },
    addWidget(type, name, value, callback, options = {}) {
      const widget = { type, name, value, callback, options };
      node.widgets.push(widget); return widget;
    },
  };
  for (const [name, value] of Object.entries(context.params)) {
    node.addWidget("text", name, value, () => {});
    node.widgets_values.push(value);
    if (name.endsWith("_json")) {
      try { node.properties[name.slice(0, -5)] = JSON.parse(value); } catch {}
      node.properties[name] = value;
    }
  }
  node.graph = { setDirtyCanvas() {} };
  node.activate = () => { ready = true; };
  context.getEditorState().then(state => {
    const preview = panel.querySelector(".lsm-node-preview, .itp-node-preview");
    const current = state.params && Object.entries(context.params).every(([key, value]) => JSON.stringify(state.params[key]) === JSON.stringify(value));
    if (preview && current && state.ui?.result_text?.[0]) preview.textContent = state.ui.result_text[0];
  }).catch(() => {});
  return node;
}
