# TextMakerPro user FX modules

Place user FX modules in this folder:

```text
TextMakerPro/web/fx/
```

Then open TextMakerPro, click **FX**, click **Refresh FX folder**, and choose the effect in the dropdown.

A module must export:

```js
export const info = {
  id: "my_fx_id",
  name: "My FX",
  description: "Short description shown in the FX panel",
};

export const configSchema = [
  { name: "amount", label: "Amount", type: "number", default: 10, min: 0, max: 100, step: 1 },
  { name: "enabled", label: "Enabled", type: "checkbox", default: true },
  { name: "mode", label: "Mode", type: "select", default: "a", options: [
    { value: "a", label: "Mode A" },
    { value: "b", label: "Mode B" },
  ] },
];

export function apply(context, layer, settings, api) {
  // Draw custom text here.
}

export function measure(layer, baseMetrics, api) {
  // Optional. Return a larger bounding box if the effect extends outside the normal text box.
  return baseMetrics;
}
```

Bundled effect:

- `fx-circle-text.js`: circular text with normal outside rendering, inside/upright rendering, bottom-readable preset, and reverse character order.
