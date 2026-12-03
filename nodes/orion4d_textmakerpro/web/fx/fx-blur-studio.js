export const info = {
    id: "blur_studio",
    name: "Blur Studio / Flous",
    description: "Ajoute des flous contrôlables : gaussien, directionnel, zoom/radial et ombre floue.",
};

export const configSchema = [
    {
        name: "mode",
        label: "Mode de flou",
        type: "select",
        default: "gaussian",
        options: [
            { value: "gaussian", label: "Gaussian / standard" },
            { value: "directional", label: "Directional / motion blur" },
            { value: "zoom", label: "Zoom / radial blur" },
            { value: "shadow_only", label: "Shadow blur only" },
        ],
    },
    { name: "amount", label: "Intensité du flou (px)", type: "number", default: 8, min: 0, max: 120, step: 1 },
    { name: "passes", label: "Passes / qualité", type: "number", default: 8, min: 2, max: 48, step: 1 },
    { name: "angle", label: "Angle motion blur (°)", type: "number", default: 0, min: -180, max: 180, step: 1 },
    { name: "zoomStrength", label: "Force zoom radial", type: "number", default: 0.08, min: 0.01, max: 0.35, step: 0.01 },
    { name: "keepOriginal", label: "Garder l'original net", type: "checkbox", default: true },
    { name: "originalOpacity", label: "Opacité original net", type: "number", default: 1, min: 0, max: 1, step: 0.05 },
    { name: "blurOpacity", label: "Opacité du flou", type: "number", default: 1, min: 0, max: 1, step: 0.05 },
    { name: "tintEnabled", label: "Teinter le flou", type: "checkbox", default: false },
    { name: "tintColor", label: "Couleur de teinte", type: "color", default: "#72a7ff" },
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

function drawWithLetterSpacing(ctx, text, x, y, spacing, mode = "fill") {
    const chars = [...String(text || "")];
    if (!chars.length) return;

    if (!spacing) {
        if (mode === "stroke") ctx.strokeText(text, x, y);
        else ctx.fillText(text, x, y);
        return;
    }

    const originalAlign = ctx.textAlign;
    const widths = chars.map((ch) => ctx.measureText(ch).width);
    const total = widths.reduce((sum, w) => sum + w, 0) + Math.max(0, chars.length - 1) * spacing;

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

function drawTextFace(ctx, layer, metrics, options = {}) {
    const lines = linesOf(layer);
    const spacing = Number(layer.letterSpacing || 0);
    const x = textX(layer, metrics);

    ctx.font = fontOf(layer);
    ctx.textAlign = layer.align || "center";
    ctx.textBaseline = "alphabetic";
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.miterLimit = 2;

    if (Number(layer.strokeWidth || 0) > 0) {
        ctx.strokeStyle = options.strokeStyle || layer.strokeColor || "#000000";
        ctx.lineWidth = Number(layer.strokeWidth || 0);
        for (let i = 0; i < lines.length; i++) {
            drawWithLetterSpacing(ctx, lines[i], x, lineY(layer, i, metrics), spacing, "stroke");
        }
    }

    if (!layer.fillTransparent) {
        ctx.fillStyle = options.fillStyle || layer.color || "#ffffff";
        for (let i = 0; i < lines.length; i++) {
            drawWithLetterSpacing(ctx, lines[i], x, lineY(layer, i, metrics), spacing, "fill");
        }
    }
}

function drawFallback(ctx, layer, metrics, settings = {}) {
    drawTextFace(ctx, layer, metrics, settings);
}

function drawOriginal(ctx, layer, metrics, api, opacity = 1) {
    ctx.save();
    ctx.globalAlpha *= opacity;
    if (typeof api.drawLayerBase === "function") api.drawLayerBase(ctx, layer);
    else if (typeof api.drawBaseLayer === "function") api.drawBaseLayer(ctx, layer);
    else drawFallback(ctx, layer, metrics);
    ctx.restore();
}

function drawBlurSource(ctx, layer, metrics, api, settings, opacity = 1) {
    ctx.save();
    ctx.globalAlpha *= opacity;

    if (settings.tintEnabled) {
        if (typeof api.drawLayerAlpha === "function") {
            api.drawLayerAlpha(ctx, layer, settings.tintColor || "#72a7ff");
        } else {
            drawFallback(ctx, layer, metrics, {
                fillStyle: settings.tintColor || "#72a7ff",
                strokeStyle: settings.tintColor || "#72a7ff",
            });
        }
    } else if (typeof api.drawLayerBase === "function") {
        api.drawLayerBase(ctx, layer);
    } else if (typeof api.drawBaseLayer === "function") {
        api.drawBaseLayer(ctx, layer);
    } else {
        drawFallback(ctx, layer, metrics);
    }

    ctx.restore();
}

function applyGaussian(ctx, layer, metrics, api, settings) {
    const amount = Math.max(0, Number(settings.amount ?? 8));
    const opacity = Math.max(0, Math.min(1, Number(settings.blurOpacity ?? 1)));
    ctx.save();
    try { ctx.filter = `blur(${amount}px)`; } catch {}
    drawBlurSource(ctx, layer, metrics, api, settings, opacity);
    ctx.restore();
}

function applyDirectional(ctx, layer, metrics, api, settings) {
    const amount = Math.max(0, Number(settings.amount ?? 8));
    const passes = Math.max(2, Math.round(Number(settings.passes ?? 8)));
    const angle = Number(settings.angle ?? 0) * Math.PI / 180;
    const dx = Math.cos(angle);
    const dy = Math.sin(angle);
    const opacity = Math.max(0, Math.min(1, Number(settings.blurOpacity ?? 1))) / passes;

    ctx.save();
    for (let i = 0; i < passes; i++) {
        const t = passes === 1 ? 0 : (i / (passes - 1) - 0.5);
        ctx.save();
        ctx.translate(dx * amount * t, dy * amount * t);
        drawBlurSource(ctx, layer, metrics, api, settings, opacity);
        ctx.restore();
    }
    ctx.restore();
}

function applyZoom(ctx, layer, metrics, api, settings) {
    const amount = Math.max(0, Number(settings.amount ?? 8));
    const passes = Math.max(2, Math.round(Number(settings.passes ?? 8)));
    const strength = Math.max(0.001, Number(settings.zoomStrength ?? 0.08));
    const opacity = Math.max(0, Math.min(1, Number(settings.blurOpacity ?? 1))) / passes;

    ctx.save();
    for (let i = 0; i < passes; i++) {
        const t = passes === 1 ? 0 : i / (passes - 1);
        const scale = 1 + t * strength * (amount / 10);
        ctx.save();
        ctx.scale(scale, scale);
        drawBlurSource(ctx, layer, metrics, api, settings, opacity);
        ctx.restore();
    }
    ctx.restore();
}

function applyShadowOnly(ctx, layer, metrics, api, settings) {
    const amount = Math.max(0, Number(settings.amount ?? 8));
    const opacity = Math.max(0, Math.min(1, Number(settings.blurOpacity ?? 1)));
    ctx.save();
    ctx.globalAlpha *= opacity;
    ctx.shadowColor = settings.tintEnabled ? (settings.tintColor || "#72a7ff") : (layer.shadowColor || "#000000");
    ctx.shadowBlur = amount;
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = 0;
    ctx.fillStyle = "rgba(0,0,0,0)";
    ctx.strokeStyle = "rgba(0,0,0,0)";
    if (typeof api.drawLayerBase === "function") api.drawLayerBase(ctx, layer);
    else drawFallback(ctx, layer, metrics);
    ctx.restore();
}

export function apply(context, layer, fxSettings = {}, api = {}) {
    const settings = {
        mode: fxSettings.mode || "gaussian",
        amount: Number(fxSettings.amount ?? 8),
        passes: Number(fxSettings.passes ?? 8),
        angle: Number(fxSettings.angle ?? 0),
        zoomStrength: Number(fxSettings.zoomStrength ?? 0.08),
        keepOriginal: Boolean(fxSettings.keepOriginal ?? true),
        originalOpacity: Number(fxSettings.originalOpacity ?? 1),
        blurOpacity: Number(fxSettings.blurOpacity ?? 1),
        tintEnabled: Boolean(fxSettings.tintEnabled ?? false),
        tintColor: fxSettings.tintColor || "#72a7ff",
    };

    const metrics = api.metrics || {
        width: Math.max(1, Number(layer.fontSize || 96) * String(layer.text || "").length * 0.6),
        height: Math.max(1, Number(layer.fontSize || 96) * Number(layer.lineHeight || 1.15)),
    };

    context.save();
    if (settings.mode === "directional") applyDirectional(context, layer, metrics, api, settings);
    else if (settings.mode === "zoom") applyZoom(context, layer, metrics, api, settings);
    else if (settings.mode === "shadow_only") applyShadowOnly(context, layer, metrics, api, settings);
    else applyGaussian(context, layer, metrics, api, settings);

    if (settings.keepOriginal && settings.originalOpacity > 0 && settings.mode !== "shadow_only") {
        drawOriginal(context, layer, metrics, api, settings.originalOpacity);
    }
    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const amount = Math.max(0, Number(fxSettings.amount ?? 8));
    const mode = fxSettings.mode || "gaussian";
    const zoomStrength = Math.max(0.001, Number(fxSettings.zoomStrength ?? 0.08));
    let pad = amount * 2 + 8;
    if (mode === "directional") pad = amount + 12;
    if (mode === "zoom") pad = amount * 2 * zoomStrength + amount + 12;
    if (mode === "shadow_only") pad = amount * 2 + 12;
    return { ...baseMetrics, width: baseMetrics.width + pad * 2, height: baseMetrics.height + pad * 2 };
}
