// TextMakerPro FX module — drop this file into TextMakerPro/web/fx/
export const info = {
    id: "engraved_cut",
    name: "Gravure / Emboss",
    description: "Simule un texte gravé ou embossé avec deux lumières opposées.",
};

export const configSchema = [
    { name: "mode", label: "Emboss inversé", type: "checkbox", default: false },
    { name: "depth", label: "Profondeur", type: "number", default: 4, min: 0, max: 40, step: 1 },
    { name: "highlight", label: "Lumière", type: "color", default: "#ffffff" },
    { name: "shadow", label: "Ombre", type: "color", default: "#000000" },
    { name: "faceAlpha", label: "Alpha face", type: "number", default: 0.25, min: 0, max: 1, step: 0.05 },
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
    const depth = Number(fxSettings.depth ?? 4);
    const invert = Boolean(fxSettings.mode ?? false);
    const hi = fxSettings.highlight || "#ffffff";
    const sh = fxSettings.shadow || "#000000";

    context.save();
    context.font = getFont(layer);
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";

    context.save();
    context.globalAlpha = 0.8;
    context.fillStyle = invert ? sh : hi;
    draw(context, layer, "fill", -depth, -depth);
    context.fillStyle = invert ? hi : sh;
    draw(context, layer, "fill", depth, depth);
    context.restore();

    context.save();
    context.globalAlpha = Number(fxSettings.faceAlpha ?? 0.25);
    if (Number(layer.strokeWidth || 0) > 0) {
        context.strokeStyle = layer.strokeColor || sh;
        context.lineWidth = Number(layer.strokeWidth || 0);
        draw(context, layer, "stroke");
    }
    if (!layer.fillTransparent) {
        context.fillStyle = layer.color || "#808080";
        draw(context, layer, "fill");
    }
    context.restore();

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const pad = Number(fxSettings.depth ?? 4) * 2 + 8;
    return { ...baseMetrics, width: baseMetrics.width + pad * 2, height: baseMetrics.height + pad * 2 };
}
