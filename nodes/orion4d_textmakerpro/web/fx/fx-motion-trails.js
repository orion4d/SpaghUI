export const info = {
    id: "motion_trails",
    name: "Motion Trails / Traînées",
    description: "Crée des copies fantômes progressives derrière le texte pour simuler une vitesse ou un flou directionnel stylisé.",
};

export const configSchema = [
    { name: "copies", label: "Nombre de traînées", type: "number", default: 12, min: 1, max: 80, step: 1 },
    { name: "distance", label: "Distance totale (px)", type: "number", default: 60, min: 0, max: 500, step: 1 },
    { name: "angle", label: "Angle (°)", type: "number", default: 0, min: -180, max: 180, step: 1 },
    { name: "fade", label: "Fade", type: "number", default: 0.85, min: 0.1, max: 1, step: 0.05 },
    { name: "trailColor", label: "Couleur traînée", type: "color", default: "#00f3ff" },
    { name: "useLayerColor", label: "Utiliser couleur du calque", type: "checkbox", default: false },
    { name: "keepOriginal", label: "Garder original", type: "checkbox", default: true },
];

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

function drawText(ctx, layer, metrics, color) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const fontSize = Math.max(1, Number(layer.fontSize || 96));
    const lineHeight = Math.max(0.2, Number(layer.lineHeight || 1.15));
    const x = layer.align === "left" ? -metrics.width / 2 : layer.align === "right" ? metrics.width / 2 : 0;
    const top = -metrics.height / 2;
    ctx.font = fontOf(layer);
    ctx.textAlign = layer.align || "center";
    ctx.textBaseline = "alphabetic";
    ctx.lineJoin = "round";
    ctx.fillStyle = color;
    for (let i = 0; i < lines.length; i++) {
        const y = top + i * (fontSize * lineHeight) + fontSize * 0.82;
        ctx.fillText(lines[i], x, y);
    }
}

export function apply(context, layer, fxSettings = {}, api = {}) {
    const metrics = api.metrics || { width: 500, height: Number(layer.fontSize || 96) };
    const copies = Math.max(1, Math.round(Number(fxSettings.copies ?? 12)));
    const distance = Number(fxSettings.distance ?? 60);
    const angle = Number(fxSettings.angle ?? 0) * Math.PI / 180;
    const fade = Math.max(0.1, Math.min(1, Number(fxSettings.fade ?? 0.85)));
    const color = fxSettings.useLayerColor ? (layer.color || "#ffffff") : (fxSettings.trailColor || "#00f3ff");
    const keepOriginal = Boolean(fxSettings.keepOriginal ?? true);
    const dx = Math.cos(angle) * distance;
    const dy = Math.sin(angle) * distance;

    context.save();
    for (let i = copies; i >= 1; i--) {
        const t = i / copies;
        context.save();
        context.translate(-dx * t, -dy * t);
        context.globalAlpha *= Math.pow(1 - t, fade);
        drawText(context, layer, metrics, color);
        context.restore();
    }
    if (keepOriginal) {
        if (typeof api.drawLayerBase === "function") api.drawLayerBase(context, layer);
        else drawText(context, layer, metrics, layer.color || "#ffffff");
    }
    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const distance = Math.abs(Number(fxSettings.distance ?? 60));
    return { ...baseMetrics, width: baseMetrics.width + distance * 2 + 24, height: baseMetrics.height + distance * 2 + 24 };
}
