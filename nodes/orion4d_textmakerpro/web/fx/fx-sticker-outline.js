// TextMakerPro FX module — drop this file into TextMakerPro/web/fx/
export const info = {
    id: "sticker_outline",
    name: "Sticker / Contour épais",
    description: "Transforme le texte en sticker avec contour externe, bord coloré et ombre douce.",
};

export const configSchema = [
    { name: "stickerColor", label: "Couleur contour sticker", type: "color", default: "#ffffff" },
    { name: "outerStroke", label: "Contour externe (px)", type: "number", default: 18, min: 0, max: 120, step: 1 },
    { name: "innerStroke", label: "Contour interne (px)", type: "number", default: 4, min: 0, max: 60, step: 1 },
    { name: "innerStrokeColor", label: "Couleur contour interne", type: "color", default: "#000000" },
    { name: "shadowBlur", label: "Ombre blur", type: "number", default: 12, min: 0, max: 100, step: 1 },
    { name: "shadowOffset", label: "Ombre offset", type: "number", default: 8, min: -80, max: 80, step: 1 },
];

function getFont(layer) {
    return `${layer.fontStyle || "normal"} ${layer.fontWeight || "700"} ${Number(layer.fontSize || 96)}px "${layer.fontFamily || "Arial"}"`;
}
function lines(layer) { return String(layer.text || "").split(/\r?\n/); }
function lineHeight(layer) { return Number(layer.fontSize || 96) * Number(layer.lineHeight || 1.15); }
function drawText(ctx, layer, mode = "fill") {
    const arr = lines(layer);
    const lh = lineHeight(layer);
    for (let i = 0; i < arr.length; i++) {
        const y = i * lh;
        if (mode === "stroke") ctx.strokeText(arr[i], 0, y);
        else ctx.fillText(arr[i], 0, y);
    }
}

export function apply(context, layer, fxSettings = {}) {
    const outerStroke = Number(fxSettings.outerStroke ?? 18);
    const innerStroke = Number(fxSettings.innerStroke ?? 4);
    const shadowBlur = Number(fxSettings.shadowBlur ?? 12);
    const shadowOffset = Number(fxSettings.shadowOffset ?? 8);

    context.save();
    context.font = getFont(layer);
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";
    context.miterLimit = 2;

    // Soft sticker shadow behind the whole text silhouette.
    if (shadowBlur || shadowOffset) {
        context.save();
        context.shadowColor = "rgba(0,0,0,0.45)";
        context.shadowBlur = shadowBlur;
        context.shadowOffsetX = shadowOffset;
        context.shadowOffsetY = shadowOffset;
        context.strokeStyle = fxSettings.stickerColor || "#ffffff";
        context.lineWidth = Math.max(1, outerStroke);
        drawText(context, layer, "stroke");
        context.restore();
    }

    // Outer sticker border.
    if (outerStroke > 0) {
        context.save();
        context.strokeStyle = fxSettings.stickerColor || "#ffffff";
        context.lineWidth = outerStroke;
        drawText(context, layer, "stroke");
        context.restore();
    }

    // Optional inner border.
    if (innerStroke > 0) {
        context.save();
        context.strokeStyle = fxSettings.innerStrokeColor || "#000000";
        context.lineWidth = innerStroke;
        drawText(context, layer, "stroke");
        context.restore();
    }

    if (!layer.fillTransparent) {
        context.fillStyle = layer.color || "#ffffff";
        drawText(context, layer, "fill");
    }
    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const pad = Number(fxSettings.outerStroke ?? 18) + Number(fxSettings.shadowBlur ?? 12) + Math.abs(Number(fxSettings.shadowOffset ?? 8));
    return { ...baseMetrics, width: baseMetrics.width + pad * 2, height: baseMetrics.height + pad * 2 };
}
