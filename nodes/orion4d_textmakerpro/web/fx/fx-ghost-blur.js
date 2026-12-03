export const info = {
    id: "ghost_blur",
    name: "Ghost Blur / Aura diffuse",
    description: "Ajoute une aura floue douce autour du calque, avec couleur, expansion et opacité réglables.",
};

export const configSchema = [
    { name: "color", label: "Couleur aura", type: "color", default: "#ffffff" },
    { name: "blur", label: "Flou aura (px)", type: "number", default: 20, min: 0, max: 160, step: 1 },
    { name: "spread", label: "Expansion", type: "number", default: 1.04, min: 0.8, max: 1.8, step: 0.01 },
    { name: "opacity", label: "Opacité aura", type: "number", default: 0.65, min: 0, max: 1, step: 0.05 },
    { name: "behindOnly", label: "Aura derrière uniquement", type: "checkbox", default: true },
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

function drawAlphaText(ctx, layer, metrics, color) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const fontSize = Math.max(1, Number(layer.fontSize || 96));
    const lineHeight = Math.max(0.2, Number(layer.lineHeight || 1.15));
    const x = layer.align === "left" ? -metrics.width / 2 : layer.align === "right" ? metrics.width / 2 : 0;
    const top = -metrics.height / 2;
    ctx.font = fontOf(layer);
    ctx.textAlign = layer.align || "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = color;
    ctx.strokeStyle = color;
    ctx.lineJoin = "round";
    for (let i = 0; i < lines.length; i++) {
        const y = top + i * (fontSize * lineHeight) + fontSize * 0.82;
        if (Number(layer.strokeWidth || 0) > 0) {
            ctx.lineWidth = Number(layer.strokeWidth || 0);
            ctx.strokeText(lines[i], x, y);
        }
        ctx.fillText(lines[i], x, y);
    }
}

export function apply(context, layer, fxSettings = {}, api = {}) {
    const metrics = api.metrics || { width: 500, height: Number(layer.fontSize || 96) };
    const color = fxSettings.color || "#ffffff";
    const blur = Math.max(0, Number(fxSettings.blur ?? 20));
    const spread = Math.max(0.01, Number(fxSettings.spread ?? 1.04));
    const opacity = Math.max(0, Math.min(1, Number(fxSettings.opacity ?? 0.65)));
    const behindOnly = Boolean(fxSettings.behindOnly ?? true);

    context.save();
    context.globalAlpha *= opacity;
    context.scale(spread, spread);
    try { context.filter = `blur(${blur}px)`; } catch {}
    drawAlphaText(context, layer, metrics, color);
    context.restore();

    if (behindOnly) {
        context.save();
        if (typeof api.drawLayerBase === "function") api.drawLayerBase(context, layer);
        else drawAlphaText(context, layer, metrics, layer.color || "#ffffff");
        context.restore();
    }
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const blur = Math.max(0, Number(fxSettings.blur ?? 20));
    const spread = Math.max(0.01, Number(fxSettings.spread ?? 1.04));
    const extraW = baseMetrics.width * Math.max(0, spread - 1) + blur * 3 + 16;
    const extraH = baseMetrics.height * Math.max(0, spread - 1) + blur * 3 + 16;
    return { ...baseMetrics, width: baseMetrics.width + extraW * 2, height: baseMetrics.height + extraH * 2 };
}
