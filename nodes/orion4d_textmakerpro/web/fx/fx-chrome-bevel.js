export const info = {
    id: "chrome_bevel",
    name: "Chrome / Métal biseauté",
    description: "Rendu chrome propre avec dégradé vertical, reflets fins, contour net et ombre douce. Respecte le fill transparent, le stroke et les réglages du calque.",
};

export const configSchema = [
    { name: "topHighlight", label: "Reflet haut", type: "color", default: "#ffffff" },
    { name: "brightBand", label: "Bande claire", type: "color", default: "#dff6ff" },
    { name: "midMetal", label: "Milieu métal", type: "color", default: "#6f8290" },
    { name: "darkGroove", label: "Creux sombre", type: "color", default: "#101820" },
    { name: "bottomHighlight", label: "Reflet bas", type: "color", default: "#f7fbff" },
    { name: "edgeColor", label: "Contour métal", type: "color", default: "#07111a" },
    { name: "edgeWidth", label: "Contour métal (px)", type: "number", default: 4, min: 0, max: 40, step: 1 },
    { name: "innerLine", label: "Ligne reflet interne (px)", type: "number", default: 2, min: 0, max: 20, step: 0.5 },
    { name: "shadowDistance", label: "Ombre distance (px)", type: "number", default: 8, min: 0, max: 80, step: 1 },
    { name: "shadowBlur", label: "Ombre flou (px)", type: "number", default: 8, min: 0, max: 80, step: 1 },
    { name: "preserveLayerStroke", label: "Ajouter le stroke du calque", type: "checkbox", default: true },
];

function linesOf(layer) {
    return String(layer.text || "").split(/\r?\n/);
}

function fontOf(layer) {
    const style = layer.fontStyle || "normal";
    const weight = layer.fontWeight || "700";
    const size = Math.max(1, Number(layer.fontSize || 96));
    const family = String(layer.fontFamily || "Arial").replace(/"/g, "");
    return `${style} ${weight} ${size}px "${family}"`;
}

function textX(layer, metrics) {
    const align = layer.align || "center";
    if (align === "left") return -metrics.width / 2;
    if (align === "right") return metrics.width / 2;
    return 0;
}

function lineY(layer, index, metrics) {
    const fontSize = Math.max(1, Number(layer.fontSize || 96));
    const lineHeight = Math.max(0.2, Number(layer.lineHeight || 1.15));
    const total = metrics?.height || fontSize * lineHeight;
    return -total / 2 + index * (fontSize * lineHeight) + fontSize * 0.82;
}

function drawTextBlock(ctx, layer, metrics, mode = "fill") {
    const lines = linesOf(layer);
    const spacing = Number(layer.letterSpacing || 0);
    const x = textX(layer, metrics);

    for (let i = 0; i < lines.length; i++) {
        const y = lineY(layer, i, metrics);
        if (spacing && lines[i].length > 1) {
            drawWithLetterSpacing(ctx, lines[i], x, y, spacing, mode);
        } else {
            if (mode === "stroke") ctx.strokeText(lines[i], x, y);
            else ctx.fillText(lines[i], x, y);
        }
    }
}

function drawWithLetterSpacing(ctx, text, x, y, spacing, mode) {
    const chars = [...String(text || "")];
    if (!chars.length) return;

    const originalAlign = ctx.textAlign;
    const widths = chars.map((ch) => ctx.measureText(ch).width);
    const total = widths.reduce((a, b) => a + b, 0) + Math.max(0, chars.length - 1) * spacing;

    let cursor = x;
    if (originalAlign === "center") cursor = x - total / 2;
    else if (originalAlign === "right") cursor = x - total;

    ctx.textAlign = "left";
    for (let i = 0; i < chars.length; i++) {
        if (mode === "stroke") ctx.strokeText(chars[i], cursor, y);
        else ctx.fillText(chars[i], cursor, y);
        cursor += widths[i] + spacing;
    }
    ctx.textAlign = originalAlign;
}

function makeChromeGradient(ctx, metrics, settings) {
    const h = Math.max(1, Number(metrics?.height || 120));
    const g = ctx.createLinearGradient(0, -h / 2, 0, h / 2);

    g.addColorStop(0.00, settings.topHighlight || "#ffffff");
    g.addColorStop(0.10, settings.brightBand || "#dff6ff");
    g.addColorStop(0.22, settings.midMetal || "#6f8290");
    g.addColorStop(0.39, settings.darkGroove || "#101820");
    g.addColorStop(0.50, "#f8fcff");
    g.addColorStop(0.58, settings.midMetal || "#6f8290");
    g.addColorStop(0.78, settings.darkGroove || "#101820");
    g.addColorStop(0.90, settings.brightBand || "#dff6ff");
    g.addColorStop(1.00, settings.bottomHighlight || "#f7fbff");
    return g;
}

export function apply(context, layer, fxSettings = {}, api = {}) {
    const metrics = api.metrics || { width: 500, height: Math.max(1, Number(layer.fontSize || 96)) };
    const edgeWidth = Math.max(0, Number(fxSettings.edgeWidth ?? 4));
    const innerLine = Math.max(0, Number(fxSettings.innerLine ?? 2));
    const shadowDistance = Math.max(0, Number(fxSettings.shadowDistance ?? 8));
    const shadowBlur = Math.max(0, Number(fxSettings.shadowBlur ?? 8));
    const preserveLayerStroke = Boolean(fxSettings.preserveLayerStroke ?? true);

    context.save();
    context.font = fontOf(layer);
    context.textAlign = layer.align || "center";
    context.textBaseline = "alphabetic";
    context.lineJoin = "round";
    context.lineCap = "round";
    context.miterLimit = 2;

    // 1. Ombre portée propre, sans grossir la boîte ni salir le métal.
    if (shadowDistance > 0 || shadowBlur > 0) {
        context.save();
        context.fillStyle = "rgba(0,0,0,0.45)";
        context.shadowColor = "rgba(0,0,0,0.65)";
        context.shadowBlur = shadowBlur;
        context.shadowOffsetX = shadowDistance;
        context.shadowOffsetY = shadowDistance;
        drawTextBlock(context, layer, metrics, "fill");
        context.restore();
    }

    // 2. Contour externe métallique net.
    if (edgeWidth > 0) {
        context.save();
        context.strokeStyle = fxSettings.edgeColor || "#07111a";
        context.lineWidth = edgeWidth;
        drawTextBlock(context, layer, metrics, "stroke");
        context.restore();
    }

    // 3. Face chrome. Si fillTransparent est actif, on ne remplit pas la face.
    if (!layer.fillTransparent) {
        context.save();
        context.fillStyle = makeChromeGradient(context, metrics, fxSettings);
        drawTextBlock(context, layer, metrics, "fill");
        context.restore();

        // 4. Reflets fins internes, façon biseau, sans décaler le texte.
        if (innerLine > 0) {
            context.save();
            context.strokeStyle = "rgba(255,255,255,0.72)";
            context.lineWidth = innerLine;
            context.globalCompositeOperation = "source-over";
            drawTextBlock(context, layer, metrics, "stroke");
            context.restore();

            context.save();
            context.strokeStyle = "rgba(0,0,0,0.35)";
            context.lineWidth = Math.max(1, innerLine * 0.75);
            context.translate(0, Math.max(1, innerLine));
            drawTextBlock(context, layer, metrics, "stroke");
            context.restore();
        }
    }

    // 5. Stroke du calque par-dessus si demandé.
    if (preserveLayerStroke && Number(layer.strokeWidth || 0) > 0) {
        context.save();
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = Number(layer.strokeWidth || 0);
        drawTextBlock(context, layer, metrics, "stroke");
        context.restore();
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const edgeWidth = Math.max(0, Number(fxSettings.edgeWidth ?? 4));
    const shadowDistance = Math.max(0, Number(fxSettings.shadowDistance ?? 8));
    const shadowBlur = Math.max(0, Number(fxSettings.shadowBlur ?? 8));
    const pad = edgeWidth + shadowDistance + shadowBlur + 8;

    return {
        ...baseMetrics,
        width: baseMetrics.width + pad * 2,
        height: baseMetrics.height + pad * 2,
    };
}
