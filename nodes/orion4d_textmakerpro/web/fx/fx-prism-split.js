// TextMakerPro FX module — drop this file into TextMakerPro/web/fx/
export const info = {
    id: "prism_split",
    name: "Prisme / Chromatic split",
    description: "Multiplie le texte en couches colorées décalées façon diffraction optique.",
};

export const configSchema = [
    { name: "spread", label: "Écartement", type: "number", default: 9, min: 0, max: 80, step: 1 },
    { name: "angle", label: "Angle", type: "number", default: 0, min: 0, max: 360, step: 5 },
    { name: "alpha", label: "Alpha couleurs", type: "number", default: 0.75, min: 0, max: 1, step: 0.05 },
    { name: "centerWhite", label: "Centre blanc", type: "checkbox", default: true },
];

function getFont(layer) { return `${layer.fontStyle || "normal"} ${layer.fontWeight || "800"} ${Number(layer.fontSize || 96)}px "${layer.fontFamily || "Arial"}"`; }
function lines(layer) { return String(layer.text || "").split(/\r?\n/); }
function lineHeight(layer) { return Number(layer.fontSize || 96) * Number(layer.lineHeight || 1.15); }
function draw(ctx, layer, mode = "fill", dx = 0, dy = 0) {
    const arr = lines(layer), lh = lineHeight(layer);
    for (let i = 0; i < arr.length; i++) {
        if (mode === "stroke") ctx.strokeText(arr[i], dx, i * lh + dy);
        else ctx.fillText(arr[i], dx, i * lh + dy);
    }
}

export function apply(context, layer, fxSettings = {}) {
    const spread = Number(fxSettings.spread ?? 9);
    const angle = Number(fxSettings.angle ?? 0) * Math.PI / 180;
    const alpha = Number(fxSettings.alpha ?? 0.75);
    const dx = Math.cos(angle) * spread;
    const dy = Math.sin(angle) * spread;
    const colors = ["#ff004c", "#ffcc00", "#00e676", "#00b0ff", "#7c4dff"];
    const offsets = [-2, -1, 0, 1, 2];

    context.save();
    context.font = getFont(layer);
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";

    context.globalCompositeOperation = "lighter";
    context.globalAlpha = alpha;
    for (let i = 0; i < colors.length; i++) {
        context.fillStyle = colors[i];
        draw(context, layer, "fill", dx * offsets[i], dy * offsets[i]);
    }
    context.globalCompositeOperation = "source-over";
    context.globalAlpha = 1;

    if (Boolean(fxSettings.centerWhite ?? true)) {
        if (Number(layer.strokeWidth || 0) > 0) {
            context.strokeStyle = layer.strokeColor || "#000000";
            context.lineWidth = Number(layer.strokeWidth || 0);
            draw(context, layer, "stroke");
        }
        if (!layer.fillTransparent) {
            context.fillStyle = layer.color || "#ffffff";
            draw(context, layer, "fill");
        }
    }
    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const pad = Number(fxSettings.spread ?? 9) * 3 + 8;
    return { ...baseMetrics, width: baseMetrics.width + pad * 2, height: baseMetrics.height + pad * 2 };
}
