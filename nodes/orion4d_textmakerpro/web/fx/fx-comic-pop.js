// TextMakerPro FX module — drop this file into TextMakerPro/web/fx/
export const info = {
    id: "comic_pop",
    name: "Comic Pop / Halftone",
    description: "Texte BD avec contours multiples et trame de points en arrière-plan.",
};

export const configSchema = [
    { name: "backColor", label: "Couleur trame", type: "color", default: "#ffcc00" },
    { name: "dotSize", label: "Taille points", type: "number", default: 7, min: 1, max: 40, step: 1 },
    { name: "dotGap", label: "Espacement points", type: "number", default: 18, min: 4, max: 80, step: 1 },
    { name: "outlineA", label: "Contour externe", type: "color", default: "#000000" },
    { name: "outlineB", label: "Contour couleur", type: "color", default: "#ffffff" },
    { name: "outlineWidth", label: "Épaisseur contour", type: "number", default: 12, min: 0, max: 100, step: 1 },
];

function getFont(layer) { return `${layer.fontStyle || "normal"} ${layer.fontWeight || "900"} ${Number(layer.fontSize || 96)}px "${layer.fontFamily || "Arial"}"`; }
function lines(layer) { return String(layer.text || "").split(/\r?\n/); }
function lineHeight(layer) { return Number(layer.fontSize || 96) * Number(layer.lineHeight || 1.15); }
function draw(ctx, layer, mode = "fill", dx = 0, dy = 0) {
    const arr = lines(layer), lh = lineHeight(layer);
    for (let i = 0; i < arr.length; i++) {
        if (mode === "stroke") ctx.strokeText(arr[i], dx, i * lh + dy);
        else ctx.fillText(arr[i], dx, i * lh + dy);
    }
}

export function apply(context, layer, fxSettings = {}, api = {}) {
    const metrics = api.metrics || { width: 600, height: Number(layer.fontSize || 96) };
    const w = Math.max(1, metrics.width);
    const h = Math.max(1, metrics.height);
    const dotSize = Number(fxSettings.dotSize ?? 7);
    const dotGap = Math.max(4, Number(fxSettings.dotGap ?? 18));
    const outlineWidth = Number(fxSettings.outlineWidth ?? 12);

    context.save();
    context.font = getFont(layer);
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";

    // Halftone behind.
    context.save();
    context.globalAlpha = 0.55;
    context.fillStyle = fxSettings.backColor || "#ffcc00";
    for (let y = -h / 2 - 30; y <= h / 2 + 60; y += dotGap) {
        const rowOffset = Math.round((y + h) / dotGap) % 2 ? dotGap / 2 : 0;
        for (let x = -w / 2 - 40 + rowOffset; x <= w / 2 + 40; x += dotGap) {
            context.beginPath();
            context.arc(x + 8, y + 10, dotSize, 0, Math.PI * 2);
            context.fill();
        }
    }
    context.restore();

    if (outlineWidth > 0) {
        context.strokeStyle = fxSettings.outlineA || "#000000";
        context.lineWidth = outlineWidth;
        draw(context, layer, "stroke", 5, 5);
        context.strokeStyle = fxSettings.outlineB || "#ffffff";
        context.lineWidth = Math.max(1, outlineWidth * 0.58);
        draw(context, layer, "stroke");
    }

    if (Number(layer.strokeWidth || 0) > 0) {
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = Number(layer.strokeWidth || 0);
        draw(context, layer, "stroke");
    }
    if (!layer.fillTransparent) {
        context.fillStyle = layer.color || "#ffffff";
        draw(context, layer, "fill");
    }
    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const pad = Number(fxSettings.outlineWidth ?? 12) + 40;
    return { ...baseMetrics, width: baseMetrics.width + pad * 2, height: baseMetrics.height + pad * 2 };
}
