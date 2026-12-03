// TextMakerPro FX module — drop this file into TextMakerPro/web/fx/
export const info = {
    id: "long_shadow",
    name: "Long Shadow",
    description: "Ombre longue plate, parfaite pour logos et affiches rétro.",
};

export const configSchema = [
    { name: "length", label: "Longueur", type: "number", default: 70, min: 0, max: 500, step: 1 },
    { name: "angle", label: "Angle (°)", type: "number", default: 45, min: 0, max: 360, step: 5 },
    { name: "shadowColor", label: "Couleur ombre", type: "color", default: "#111827" },
    { name: "fade", label: "Dégradé alpha", type: "checkbox", default: true },
    { name: "frontStroke", label: "Contour face", type: "number", default: 0, min: 0, max: 50, step: 1 },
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
    const length = Number(fxSettings.length ?? 70);
    const angle = Number(fxSettings.angle ?? 45) * Math.PI / 180;
    const steps = Math.max(1, Math.min(260, Math.round(length)));
    const dx = Math.cos(angle);
    const dy = Math.sin(angle);
    const fade = Boolean(fxSettings.fade ?? true);

    context.save();
    context.font = getFont(layer);
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";

    context.fillStyle = fxSettings.shadowColor || "#111827";
    for (let i = steps; i >= 1; i--) {
        context.globalAlpha = fade ? Math.max(0.03, i / steps * 0.8) : 0.85;
        draw(context, layer, "fill", dx * i, dy * i);
    }
    context.globalAlpha = 1;

    const frontStroke = Number(fxSettings.frontStroke ?? 0);
    if (frontStroke > 0) {
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = frontStroke;
        draw(context, layer, "stroke");
    } else if (Number(layer.strokeWidth || 0) > 0) {
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = Number(layer.strokeWidth || 0);
        draw(context, layer, "stroke");
    }
    if (!layer.fillTransparent) {
        context.fillStyle = layer.color || "#ffffff";
        draw(context, layer, "fill");
    }
    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const len = Number(fxSettings.length ?? 70);
    return { ...baseMetrics, width: baseMetrics.width + len * 2, height: baseMetrics.height + len * 2 };
}
