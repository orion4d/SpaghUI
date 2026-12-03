// TextMakerPro FX module — drop this file into TextMakerPro/web/fx/
export const info = {
    id: "glitch_rgb",
    name: "Glitch RGB",
    description: "Décalages rouge/cyan, lignes cassées et jitter horizontal type VHS numérique.",
};

export const configSchema = [
    { name: "amount", label: "Décalage RGB", type: "number", default: 8, min: 0, max: 80, step: 1 },
    { name: "sliceCount", label: "Bandes glitch", type: "number", default: 8, min: 0, max: 40, step: 1 },
    { name: "sliceShift", label: "Décalage bandes", type: "number", default: 16, min: 0, max: 120, step: 1 },
    { name: "noiseLines", label: "Lignes parasites", type: "number", default: 10, min: 0, max: 80, step: 1 },
];

function getFont(layer) { return `${layer.fontStyle || "normal"} ${layer.fontWeight || "800"} ${Number(layer.fontSize || 96)}px "${layer.fontFamily || "Arial"}"`; }
function lines(layer) { return String(layer.text || "").split(/\r?\n/); }
function lineHeight(layer) { return Number(layer.fontSize || 96) * Number(layer.lineHeight || 1.15); }
function draw(ctx, layer, mode = "fill", dx = 0, dy = 0) {
    const arr = lines(layer), lh = lineHeight(layer);
    for (let i = 0; i < arr.length; i++) {
        if (mode === "stroke") ctx.strokeText(arr[i], dx, i * lh + dy);
        else ctx.fillText(arr[i], dx, i * lh + dy);
    }
}
function rand(seed) { const x = Math.sin(seed * 999.123) * 10000; return x - Math.floor(x); }

export function apply(context, layer, fxSettings = {}, api = {}) {
    const amount = Number(fxSettings.amount ?? 8);
    const sliceCount = Number(fxSettings.sliceCount ?? 8);
    const sliceShift = Number(fxSettings.sliceShift ?? 16);
    const noiseLines = Number(fxSettings.noiseLines ?? 10);
    const metrics = api.metrics || { width: 600, height: Number(layer.fontSize || 96) };
    const w = Math.max(1, metrics.width);
    const h = Math.max(1, metrics.height);

    context.save();
    context.font = getFont(layer);
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";

    context.save();
    context.globalAlpha = 0.82;
    context.fillStyle = "#ff1744";
    draw(context, layer, "fill", -amount, 0);
    context.fillStyle = "#00e5ff";
    draw(context, layer, "fill", amount, 0);
    context.restore();

    context.fillStyle = layer.fillTransparent ? "rgba(255,255,255,0)" : (layer.color || "#ffffff");
    if (Number(layer.strokeWidth || 0) > 0) {
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = Number(layer.strokeWidth || 0);
        draw(context, layer, "stroke");
    }
    if (!layer.fillTransparent) draw(context, layer, "fill");

    // Sliced copies.
    context.save();
    context.beginPath();
    context.rect(-w / 2 - amount * 4, -h / 2, w + amount * 8, h * 1.5);
    context.clip();
    for (let i = 0; i < sliceCount; i++) {
        const y = -h / 2 + rand(i + String(layer.text || "").length) * h;
        const sh = 3 + rand(i + 3) * 12;
        const dx = (rand(i + 9) - 0.5) * sliceShift * 2;
        context.save();
        context.beginPath();
        context.rect(-w / 2 - sliceShift * 2, y, w + sliceShift * 4, sh);
        context.clip();
        context.globalAlpha = 0.75;
        context.fillStyle = i % 2 ? "#ffffff" : "#00e5ff";
        draw(context, layer, "fill", dx, 0);
        context.restore();
    }
    context.restore();

    // Scan noise lines.
    context.save();
    context.globalAlpha = 0.55;
    context.strokeStyle = "rgba(255,255,255,0.75)";
    context.lineWidth = 1;
    for (let i = 0; i < noiseLines; i++) {
        const y = -h / 2 + rand(i + 21) * h * 1.35;
        const x0 = -w / 2 + rand(i + 22) * w * 0.3;
        const x1 = w / 2 - rand(i + 23) * w * 0.25;
        context.beginPath();
        context.moveTo(x0, y);
        context.lineTo(x1, y + (rand(i + 24) - 0.5) * 3);
        context.stroke();
    }
    context.restore();

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const pad = Number(fxSettings.amount ?? 8) + Number(fxSettings.sliceShift ?? 16) + 8;
    return { ...baseMetrics, width: baseMetrics.width + pad * 2, height: baseMetrics.height + pad * 2 };
}
