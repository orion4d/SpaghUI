// SpaghUI serves this editor at two URLs. Import the shared view once per page.
import {referenceState} from "/nodes/fibo2_dev/web/choices.js";

export function render(panel, api) {
  panel.hidden = true;
  let disposed = false;
  const controller = new AbortController();
  api.onDispose(() => { disposed = true; controller.abort(); });
  // Standard controls and sockets are mounted after render() returns.
  queueMicrotask(() => {
    if (disposed || !panel.isConnected) return;
    const field = key => panel.parentElement.querySelector('[data-param="' + key + '"]');
    const mode = field("size_mode");
    if (!mode) return;
    function refresh() {
      const state = referenceState(api);
      const needsImage = api.isConnected("mask") || /"edit_instruction"\s*:/.test(api.getParams().prompt);
      const missing = state === "inactive" || (state === "none" && needsImage);
      panel.hidden = !missing && state !== "conditional";
      panel.textContent = missing
        ? "No active reference. Masks and edit instructions require an image."
        : state === "conditional" ? "Reference depends on a switch. Without an image, manual dimensions apply." : "";
      const auto = state === "active" && api.getParams().size_mode === "reference";
      for (const key of ["width", "height"]) {
        const input = field(key);
        if (!input || api.isConnected(key)) continue;
        input.disabled = auto;
        input.title = auto ? "Size follows the first reference. Select Manual to set dimensions." : "";
      }
    }
    refresh();
    // A switch changes its stored value without redrawing the graph. Include
    // exposed cluster controls and stop listening when the panel is disposed.
    document.addEventListener("change", event => {
      if (event.target === mode || event.target === field("prompt") ||
          event.target.matches?.(".node input[type=checkbox], .node select[data-param]")) refresh();
    }, {signal: controller.signal});
  });
}
