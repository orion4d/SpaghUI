export const info = {
    id: "arch_bend",
    name: "Arch Bend / Arche",
    description: "Courbe le texte en arche souple, vers le haut ou vers le bas, sans suivre un cercle complet.",
};

export const configSchema = [
    { name: "bend", label: "Courbure", type: "number", default: 70, min: -300, max: 300, step: 1 },
    { name: "spread", label: "Étalement", type: "number", default: 1, min: 0.5, max: 2.5, step: 0.05 },
    { name: "rotateChars", label: "Orienter les lettres", type: "checkbox", default: true },
    { name: "keepStroke", label: "Conserver le stroke", type: "checkbox", default: true },
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

function charsOf(layer) { return [...String(layer.text || "")]; }

function totalWidth(ctx, chars, spacing) {
    if (!chars.length) return 0;
    return chars.reduce((sum, ch) => sum + ctx.measureText(ch).width, 0) + Math.max(0, chars.length - 1) * spacing;
}

function drawGlyph(ctx, layer, ch, x, y, rot = 0) {
    ctx.save();
    ctx.translate(x, y);
    if (rot) ctx.rotate(rot);
    if (Number(layer.strokeWidth || 0) > 0) ctx.strokeText(ch, 0, 0);
    if (!layer.fillTransparent) ctx.fillText(ch, 0, 0);
    ctx.restore();
}

export function apply(context, layer, fxSettings = {}) {
    const chars = charsOf(layer);
    const spacing = Number(layer.letterSpacing || 0);
    const bend = Number(fxSettings.bend ?? 70);
    const spread = Math.max(0.1, Number(fxSettings.spread ?? 1));
    const rotateChars = Boolean(fxSettings.rotateChars ?? true);
    if (!chars.length) return;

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
    const fullWidth = totalWidth(context, chars, spacing) * spread;
    const half = fullWidth / 2;
    let cursor = -half;

    for (let i = 0; i < chars.length; i++) {
        const w = widths[i];
        const centerX = cursor + w / 2;
        const t = half === 0 ? 0 : centerX / half;
        const y = -bend * (1 - t * t);
        const slope = (2 * bend * t) / Math.max(1, half);
        const rot = rotateChars ? Math.atan(slope) : 0;
        drawGlyph(context, layer, chars[i], centerX, y, rot);
        cursor += w + spacing;
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const bend = Math.abs(Number(fxSettings.bend ?? 70));
    return {
        ...baseMetrics,
        width: baseMetrics.width + 40,
        height: baseMetrics.height + bend * 2 + 40,
    };
}
