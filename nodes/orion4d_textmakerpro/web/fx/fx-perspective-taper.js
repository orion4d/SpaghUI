export const info = {
    id: "perspective_taper",
    name: "Perspective Taper / Fuite",
    description: "Donne une perspective progressive en changeant taille, hauteur et espacement des lettres sur une ligne.",
};

export const configSchema = [
    { name: "side", label: "Côté de fuite", type: "select", default: "right", options: [
        { value: "right", label: "Vers la droite" },
        { value: "left", label: "Vers la gauche" }
    ]},
    { name: "minScale", label: "Échelle minimale", type: "number", default: 0.45, min: 0.1, max: 1, step: 0.01 },
    { name: "rise", label: "Décalage vertical", type: "number", default: 35, min: -200, max: 200, step: 1 },
    { name: "spacingFactor", label: "Compression spacing", type: "number", default: 0.65, min: 0.2, max: 1.5, step: 0.01 },
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

function drawGlyph(ctx, layer, ch, x, y, scale) {
    ctx.save();
    ctx.translate(x, y);
    ctx.scale(scale, scale);
    if (Number(layer.strokeWidth || 0) > 0) ctx.strokeText(ch, 0, 0);
    if (!layer.fillTransparent) ctx.fillText(ch, 0, 0);
    ctx.restore();
}

export function apply(context, layer, fxSettings = {}) {
    let chars = [...String(layer.text || "")];
    if (!chars.length) return;
    const side = fxSettings.side || "right";
    const minScale = Math.max(0.05, Number(fxSettings.minScale ?? 0.45));
    const rise = Number(fxSettings.rise ?? 35);
    const spacingFactor = Math.max(0.05, Number(fxSettings.spacingFactor ?? 0.65));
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

    const n = chars.length;
    const widths = chars.map(ch => context.measureText(ch).width);
    const scales = chars.map((_, i) => {
        const t = n === 1 ? 0 : i / (n - 1);
        return side === "right" ? 1 - (1 - minScale) * t : minScale + (1 - minScale) * t;
    });

    const effectiveWidths = widths.map((w, i) => w * scales[i]);
    const effSpacing = Math.max(0, spacing) * spacingFactor;
    const total = effectiveWidths.reduce((s, w) => s + w, 0) + Math.max(0, n - 1) * effSpacing;
    let cursor = -total / 2;

    for (let i = 0; i < n; i++) {
        const s = scales[i];
        const x = cursor + effectiveWidths[i] / 2;
        const progress = side === "right" ? i / Math.max(1, n - 1) : 1 - i / Math.max(1, n - 1);
        const y = -rise * progress;
        drawGlyph(context, layer, chars[i], x, y, s);
        cursor += effectiveWidths[i] + effSpacing;
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const rise = Math.abs(Number(fxSettings.rise ?? 35));
    return {
        ...baseMetrics,
        width: baseMetrics.width + 60,
        height: baseMetrics.height + rise + 60,
    };
}
