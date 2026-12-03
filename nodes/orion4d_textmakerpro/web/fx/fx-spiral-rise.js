export const info = {
    id: "spiral_rise",
    name: "Spiral Rise / Spirale",
    description: "Distribue les lettres en spirale légère ou forte, pratique pour logos et titrages expérimentaux.",
};

export const configSchema = [
    { name: "turns", label: "Tours", type: "number", default: 1.15, min: 0.1, max: 5, step: 0.05 },
    { name: "radius", label: "Rayon", type: "number", default: 110, min: 10, max: 500, step: 1 },
    { name: "centerBias", label: "Concentration centre", type: "number", default: 0.45, min: 0, max: 1, step: 0.01 },
    { name: "rotateChars", label: "Orienter les lettres", type: "checkbox", default: true },
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

export function apply(context, layer, fxSettings = {}) {
    const chars = [...String(layer.text || "")];
    if (!chars.length) return;
    const turns = Number(fxSettings.turns ?? 1.15);
    const radius = Number(fxSettings.radius ?? 110);
    const centerBias = Number(fxSettings.centerBias ?? 0.45);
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

    const n = chars.length;
    for (let i = 0; i < n; i++) {
        const t = n === 1 ? 0 : i / (n - 1);
        const a = t * Math.PI * 2 * turns - Math.PI / 2;
        const r = radius * (centerBias + (1 - centerBias) * t);
        const x = Math.cos(a) * r;
        const y = Math.sin(a) * r;
        context.save();
        context.translate(x, y);
        if (rotateChars) context.rotate(a + Math.PI / 2);
        if (Number(layer.strokeWidth || 0) > 0) context.strokeText(chars[i], 0, 0);
        if (!layer.fillTransparent) context.fillText(chars[i], 0, 0);
        context.restore();
    }
    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const radius = Math.abs(Number(fxSettings.radius ?? 110));
    return {
        ...baseMetrics,
        width: Math.max(baseMetrics.width, radius * 2 + 80),
        height: Math.max(baseMetrics.height, radius * 2 + 80),
    };
}
