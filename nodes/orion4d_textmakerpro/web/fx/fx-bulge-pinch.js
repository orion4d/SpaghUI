export const info = {
    id: "bulge_pinch",
    name: "Bulge / Pinch",
    description: "Élargit ou resserre le milieu du mot en jouant sur l'échelle de chaque lettre autour du centre.",
};

export const configSchema = [
    { name: "amount", label: "Intensité", type: "number", default: 0.55, min: -0.9, max: 1.5, step: 0.01 },
    { name: "radius", label: "Rayon d'influence", type: "number", default: 0.7, min: 0.1, max: 2, step: 0.01 },
    { name: "verticalBias", label: "Biais vertical", type: "number", default: 0.25, min: -1, max: 1, step: 0.01 },
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

function drawGlyph(ctx, layer, ch, x, y, sx, sy) {
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(sx, sy);
    if (Number(layer.strokeWidth || 0) > 0) ctx.strokeText(ch, 0, 0);
    if (!layer.fillTransparent) ctx.fillText(ch, 0, 0);
    ctx.restore();
}

export function apply(context, layer, fxSettings = {}) {
    const chars = [...String(layer.text || "")];
    if (!chars.length) return;
    const amount = Number(fxSettings.amount ?? 0.55);
    const radius = Math.max(0.001, Number(fxSettings.radius ?? 0.7));
    const verticalBias = Number(fxSettings.verticalBias ?? 0.25);
    const spacing = Number(layer.letterSpacing || 0);

    context.save();
    context.font = fontOf(layer);
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";
    context.lineCap = "round";
    context.strokeStyle = layer.strokeColor || "#000000";
    context.lineWidth = Number(layer.strokeWidth || 0);
    context.fillStyle = layer.color || "#ffffff";

    const widths = chars.map(ch => context.measureText(ch).width);
    const total = widths.reduce((s, w) => s + w, 0) + Math.max(0, chars.length - 1) * spacing;
    let cursor = -total / 2;

    for (let i = 0; i < chars.length; i++) {
        const w = widths[i];
        const x = cursor + w / 2;
        const nx = (total === 0 ? 0 : x / (total / 2 || 1));
        const d = Math.min(1.5, Math.abs(nx) / radius);
        const falloff = Math.max(0, 1 - d * d);
        const sx = Math.max(0.05, 1 + amount * falloff);
        const sy = Math.max(0.05, 1 - amount * verticalBias * falloff);
        const y = -amount * 20 * falloff;
        drawGlyph(context, layer, chars[i], x, y, sx, sy);
        cursor += w + spacing;
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const amount = Math.abs(Number(fxSettings.amount ?? 0.55));
    return {
        ...baseMetrics,
        width: baseMetrics.width + amount * 120 + 40,
        height: baseMetrics.height + amount * 80 + 40,
    };
}
