export const info = {
    id: "wave_deform",
    name: "Wave Deform / Vague",
    description: "Déforme le texte en vague sinusoïdale lettre par lettre.",
};

export const configSchema = [
    { name: "amplitude", label: "Amplitude", type: "number", default: 35, min: 0, max: 300, step: 1 },
    { name: "frequency", label: "Fréquence", type: "number", default: 1.3, min: 0.1, max: 6, step: 0.1 },
    { name: "phase", label: "Phase", type: "number", default: 0, min: -360, max: 360, step: 1 },
    { name: "rotateChars", label: "Orienter les lettres", type: "checkbox", default: true },
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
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
    const chars = [...String(layer.text || "")];
    if (!chars.length) return;
    const spacing = Number(layer.letterSpacing || 0);
    const amplitude = Number(fxSettings.amplitude ?? 35);
    const frequency = Number(fxSettings.frequency ?? 1.3);
    const phase = Number(fxSettings.phase ?? 0) * Math.PI / 180;
    const rotateChars = Boolean(fxSettings.rotateChars ?? true);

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
        const nx = total === 0 ? 0 : (x / total) * Math.PI * 2 * frequency;
        const y = Math.sin(nx + phase) * amplitude;
        const dy = Math.cos(nx + phase) * amplitude;
        const rot = rotateChars ? Math.atan2(dy, 1) : 0;
        drawGlyph(context, layer, chars[i], x, y, rot);
        cursor += w + spacing;
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const amp = Math.abs(Number(fxSettings.amplitude ?? 35));
    return {
        ...baseMetrics,
        width: baseMetrics.width + 40,
        height: baseMetrics.height + amp * 2 + 40,
    };
}
