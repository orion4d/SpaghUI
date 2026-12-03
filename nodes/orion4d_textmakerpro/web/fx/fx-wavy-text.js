// TextMakerPro FX module — drop this file into TextMakerPro/web/fx/
export const info = {
    id: "wavy_text",
    name: "Texte vague / sinus",
    description: "Place chaque lettre sur une vague sinusoïdale, avec rotation optionnelle selon la pente.",
};

export const configSchema = [
    { name: "amplitude", label: "Amplitude", type: "number", default: 35, min: 0, max: 250, step: 1 },
    { name: "frequency", label: "Fréquence", type: "number", default: 1.5, min: 0.1, max: 8, step: 0.1 },
    { name: "phase", label: "Phase (°)", type: "number", default: 0, min: -360, max: 360, step: 5 },
    { name: "followSlope", label: "Rotation selon la vague", type: "checkbox", default: true },
];

function getFont(layer) { return `${layer.fontStyle || "normal"} ${layer.fontWeight || "700"} ${Number(layer.fontSize || 96)}px "${layer.fontFamily || "Arial"}"`; }
function chars(layer) { return [...String(layer.text || "")]; }

export function apply(context, layer, fxSettings = {}, api = {}) {
    const textChars = chars(layer);
    if (!textChars.length) return;
    const amplitude = Number(fxSettings.amplitude ?? 35);
    const frequency = Number(fxSettings.frequency ?? 1.5);
    const phase = Number(fxSettings.phase ?? 0) * Math.PI / 180;
    const followSlope = Boolean(fxSettings.followSlope ?? true);
    const spacing = Number(layer.letterSpacing || 0);

    context.save();
    context.font = getFont(layer);
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";

    const widths = textChars.map((ch) => context.measureText(ch).width + spacing);
    const total = widths.reduce((a, b) => a + b, 0);
    let x = -total / 2;
    const waveW = Math.max(1, total);

    for (let i = 0; i < textChars.length; i++) {
        const ch = textChars[i];
        const cw = widths[i];
        const cx = x + cw / 2;
        const t = ((cx + total / 2) / waveW) * Math.PI * 2 * frequency + phase;
        const y = Math.sin(t) * amplitude;
        const slope = Math.cos(t) * amplitude * (Math.PI * 2 * frequency / waveW);

        context.save();
        context.translate(cx, y);
        if (followSlope) context.rotate(Math.atan(slope));
        if (Number(layer.strokeWidth || 0) > 0) {
            context.strokeStyle = layer.strokeColor || "#000000";
            context.lineWidth = Number(layer.strokeWidth || 0);
            context.strokeText(ch, 0, 0);
        }
        if (!layer.fillTransparent) {
            context.fillStyle = layer.color || "#ffffff";
            context.fillText(ch, 0, 0);
        }
        context.restore();
        x += cw;
    }
    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const amp = Number(fxSettings.amplitude ?? 35);
    return { ...baseMetrics, height: baseMetrics.height + amp * 2 + Number(layer.fontSize || 96) * 0.3 };
}
