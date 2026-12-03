export const info = {
    id: "jitter_scatter",
    name: "Jitter Scatter / Dispersion",
    description: "Décale et tourne légèrement chaque lettre avec un faux hasard déterministe, idéal pour looks punk, découpés ou bruités.",
};

export const configSchema = [
    { name: "offset", label: "Décalage max (px)", type: "number", default: 18, min: 0, max: 150, step: 1 },
    { name: "rotation", label: "Rotation max (°)", type: "number", default: 16, min: 0, max: 180, step: 1 },
    { name: "seed", label: "Seed", type: "number", default: 1, min: 0, max: 9999, step: 1 },
    { name: "staggerY", label: "Escalier vertical", type: "number", default: 0, min: -60, max: 60, step: 1 },
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

function rand(n) {
    const x = Math.sin(n * 12.9898 + 78.233) * 43758.5453123;
    return x - Math.floor(x);
}

export function apply(context, layer, fxSettings = {}) {
    const chars = [...String(layer.text || "")];
    if (!chars.length) return;
    const spacing = Number(layer.letterSpacing || 0);
    const offset = Number(fxSettings.offset ?? 18);
    const rotation = Number(fxSettings.rotation ?? 16);
    const seed = Number(fxSettings.seed ?? 1);
    const staggerY = Number(fxSettings.staggerY ?? 0);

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
        const rx = (rand(seed + i * 3.17) * 2 - 1) * offset;
        const ry = (rand(seed + i * 7.91) * 2 - 1) * offset + i * staggerY;
        const rr = ((rand(seed + i * 11.3) * 2 - 1) * rotation) * Math.PI / 180;
        context.save();
        context.translate(x + rx, ry);
        context.rotate(rr);
        if (Number(layer.strokeWidth || 0) > 0) context.strokeText(chars[i], 0, 0);
        if (!layer.fillTransparent) context.fillText(chars[i], 0, 0);
        context.restore();
        cursor += w + spacing;
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const offset = Math.abs(Number(fxSettings.offset ?? 18));
    const staggerY = Math.abs(Number(fxSettings.staggerY ?? 0));
    return {
        ...baseMetrics,
        width: baseMetrics.width + offset * 2 + 40,
        height: baseMetrics.height + offset * 2 + staggerY + 40,
    };
}
