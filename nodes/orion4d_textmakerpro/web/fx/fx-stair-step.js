export const info = {
    id: "stair_step",
    name: "Stair Step / Escalier",
    description: "Dispose les lettres ou mots en escalier, montant ou descendant, avec rotation optionnelle.",
};

export const configSchema = [
    { name: "stepY", label: "Pas vertical", type: "number", default: 20, min: -120, max: 120, step: 1 },
    { name: "stepX", label: "Pas horizontal suppl.", type: "number", default: 0, min: -80, max: 80, step: 1 },
    { name: "rotateEach", label: "Rotation par pas (°)", type: "number", default: 0, min: -90, max: 90, step: 1 },
    { name: "mode", label: "Mode", type: "select", default: "letters", options: [
        { value: "letters", label: "Par lettres" },
        { value: "words", label: "Par mots" }
    ]},
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

export function apply(context, layer, fxSettings = {}) {
    const mode = fxSettings.mode || "letters";
    const items = mode === "words" ? String(layer.text || "").split(/(\s+)/).filter(Boolean) : [...String(layer.text || "")];
    if (!items.length) return;
    const spacing = Number(layer.letterSpacing || 0);
    const stepY = Number(fxSettings.stepY ?? 20);
    const stepX = Number(fxSettings.stepX ?? 0);
    const rotateEach = Number(fxSettings.rotateEach ?? 0) * Math.PI / 180;

    context.save();
    context.font = fontOf(layer);
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";
    context.lineCap = "round";
    context.strokeStyle = layer.strokeColor || "#000000";
    context.lineWidth = Number(layer.strokeWidth || 0);
    context.fillStyle = layer.color || "#ffffff";

    const widths = items.map(ch => context.measureText(ch).width);
    const total = widths.reduce((s, w) => s + w, 0) + Math.max(0, items.length - 1) * spacing + Math.max(0, items.length - 1) * stepX;
    let cursor = -total / 2;

    for (let i = 0; i < items.length; i++) {
        const x = cursor + widths[i] / 2 + i * stepX;
        const y = i * stepY - ((items.length - 1) * stepY) / 2;
        context.save();
        context.translate(x, y);
        if (rotateEach) context.rotate(i * rotateEach);
        if (Number(layer.strokeWidth || 0) > 0) context.strokeText(items[i], 0, 0);
        if (!layer.fillTransparent) context.fillText(items[i], 0, 0);
        context.restore();
        cursor += widths[i] + spacing;
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const stepY = Math.abs(Number(fxSettings.stepY ?? 20));
    const stepX = Math.abs(Number(fxSettings.stepX ?? 0));
    const count = Math.max(1, String(layer.text || "").length);
    return {
        ...baseMetrics,
        width: baseMetrics.width + stepX * count + 40,
        height: baseMetrics.height + stepY * count + 40,
    };
}
