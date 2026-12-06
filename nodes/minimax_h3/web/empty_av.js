// Use native fields and the node extension API; no changes to the global editor.
const MULTIPLES = [32, 64, 128, 256];

export function alignDimension(value, multiple) {
  return Math.max(multiple, Math.min(2048, Math.floor((value + multiple / 2) / multiple) * multiple));
}

export function render(panel, api) {
  panel.style.display = 'none';
  let disposed = false;
  const listeners = [];
  const listen = (element, type, callback) => {
    element.addEventListener(type, callback, true);
    listeners.push(() => element.removeEventListener(type, callback, true));
  };
  api.onDispose(() => {
    disposed = true;
    for (const remove of listeners) remove();
  });
  // SpaghUI attaches the panel after calling render(); its native fields are
  // available after that synchronous render finishes.
  queueMicrotask(() => {
    if (disposed || !panel.isConnected) return;
    const body = panel.parentElement;
    const select = body.querySelector('select[data-param="multiple"]');
    const dimensions = ['width', 'height'].map(key => [key, body.querySelector(`input[data-param="${key}"]`)]);
    if (!select || dimensions.some(([, input]) => !input)) return;
    const multiple = () => MULTIPLES.includes(api.getParams().multiple) ? api.getParams().multiple : 32;
    for (const [key, input] of dimensions) {
      input.step = String(multiple());
      input.min = String(multiple());
      // Snap before the standard field handler checks HTML input validity.
      listen(input, 'change', () => {
        if (!api.isConnected(key) && Number.isFinite(input.valueAsNumber)) {
          input.value = String(alignDimension(input.valueAsNumber, multiple()));
        }
      });
    }
    listen(select, 'change', event => {
      const chosen = MULTIPLES[select.selectedIndex];
      if (!chosen) return;
      // Commit the dropdown and both dimensions in one native undo action.
      // Connected values are never overwritten; the Python node aligns them.
      const changes = { multiple: chosen };
      const params = api.getParams();
      for (const [key, input] of dimensions) {
        if (!api.isConnected(key)) {
          const value = Number.isFinite(input.valueAsNumber) ? input.valueAsNumber : params[key];
          changes[key] = alignDimension(value, chosen);
        }
      }
      event.stopImmediatePropagation();
      api.setParams(changes);
    });
  });
}
