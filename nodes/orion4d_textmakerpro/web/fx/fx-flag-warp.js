export const info = {
    id: "flag_warp",
    name: "Flag Warp / Drapeau",
    description: "Applique un effet de drapeau ondulant avec étirement vertical et horizontaux progressifs.",
};

export const configSchema = [
    { name: "amplitude", label: "Amplitude", type: "number", default: 28, min: 0, max: 200, step: 1 },
    { name: "waves", label: "Nombre d'ondes", type: "number", default: 1.4, min: 0.2, max: 6, step: 0.1 },
    { name: "verticalStretch", label: "Étirement vertical", type: "number", default: 0.22, min: 0, max: 1, step: 0.01 },
    { name: "phase", label: "Phase", type: "number", default: 0, min: -360, max: 360, step: 1 },
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

function drawGlyph(ctx, layer, ch, x, y, scaleY = 1, rot = 0) {
    ctx.save();
    ctx.translate(x, y);
    if (rot) ctx.rotate(rot);
    ctx.scale(1, scaleY);
    if (Number(layer.strokeWidth || 0) > 0) ctx.strokeText(ch, 0, 0);
    if (!layer.fillTransparent) ctx.fillText(ch, 0, 0);
    ctx.restore();
}

export function apply(context, layer, fxSettings = {}) {
    const chars = [...String(layer.text || "")];
    if (!chars.length) return;
    const spacing = Number(layer.letterSpacing || 0);
    const amplitude = Number(fxSettings.amplitude ?? 28);
    const waves = Number(fxSettings.waves ?? 1.4);
    const verticalStretch = Number(fxSettings.verticalStretch ?? 0.22);
    const phase = Number(fxSettings.phase ?? 0) * Math.PI / 180;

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
        const t = total === 0 ? 0 : (x / total);
        const theta = t * Math.PI * 2 * waves + phase;
        const y = Math.sin(theta) * amplitude;
        const scaleY = 1 + Math.cos(theta) * verticalStretch;
        const rot = Math.atan2(Math.cos(theta) * amplitude, 1);
        drawGlyph(context, layer, chars[i], x, y, scaleY, rot * 0.35);
        cursor += w + spacing;
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const amp = Math.abs(Number(fxSettings.amplitude ?? 28));
    return {
        ...baseMetrics,
        width: baseMetrics.width + 50,
        height: baseMetrics.height + amp * 2 + 50,
    };
}
