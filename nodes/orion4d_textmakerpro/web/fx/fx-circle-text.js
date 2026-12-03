export const info = {
    id: "circle_text",
    name: "Circle Text",
    description: "Draws the text around a circular path. Use Inside / flip + Reverse order for readable bottom-arc text.",
};

export const configSchema = [
    { name: "radius", label: "Radius (px)", type: "number", default: 260, min: 8, max: 4096, step: 1 },
    { name: "startAngle", label: "Start angle (degrees)", type: "number", default: -90, min: -360, max: 360, step: 1 },
    { name: "centerOnAngle", label: "Center text on angle", type: "checkbox", default: true },
    { name: "direction", label: "Direction", type: "select", default: "clockwise", options: [
        { value: "clockwise", label: "Clockwise" },
        { value: "counterclockwise", label: "Counter-clockwise" },
    ] },
    { name: "orientation", label: "Orientation", type: "select", default: "outside", options: [
        { value: "outside", label: "Outside / normal" },
        { value: "inside", label: "Inside / flip upright" },
        { value: "bottom_readable", label: "Bottom readable preset" },
    ] },
    { name: "reverseOrder", label: "Reverse character order", type: "checkbox", default: false },
    { name: "extraSpacing", label: "Extra spacing", type: "number", default: 0, min: -200, max: 400, step: 0.5 },
];

function charsFromLayer(layer, reverseOrder = false) {
    const chars = [...String(layer.text || "").replace(/\r?\n/g, " ").trim()];
    return reverseOrder ? chars.reverse() : chars;
}

function charAdvance(context, char, spacing) {
    return Math.max(0, context.measureText(char).width + spacing);
}

function legacyInsideValue(fxSettings) {
    // Compatibility with projects saved before v8, where the setting was named "inside".
    return Boolean(fxSettings.inside);
}

function normalizedOrientation(fxSettings) {
    if (fxSettings.orientation) return String(fxSettings.orientation);
    return legacyInsideValue(fxSettings) ? "inside" : "outside";
}

export function measure(layer, baseMetrics) {
    const settings = layer.fxSettings || {};
    const radius = Math.max(1, Number(settings.radius ?? 260));
    const fontSize = Math.max(1, Number(layer.fontSize || 96));
    const stroke = Math.max(0, Number(layer.strokeWidth || 0));
    const shadowBlur = layer.shadowEnabled ? Math.max(0, Number(layer.shadowBlur || 0)) : 0;
    const shadowX = layer.shadowEnabled ? Math.abs(Number(layer.shadowOffsetX || 0)) : 0;
    const shadowY = layer.shadowEnabled ? Math.abs(Number(layer.shadowOffsetY || 0)) : 0;
    const pad = fontSize + stroke * 2 + shadowBlur * 2 + Math.max(shadowX, shadowY) + 12;
    const diameter = (radius + pad) * 2;
    return {
        width: Math.max(baseMetrics.width, diameter),
        height: Math.max(baseMetrics.height, diameter),
        lineHeightPx: baseMetrics.lineHeightPx,
    };
}

function drawGlyph(context, char, radius, flipOnPath) {
    if (flipOnPath) {
        // Same circular path, but the glyph is rotated 180° around its own center.
        // This is what makes bottom-arc text readable instead of upside-down.
        context.rotate(Math.PI);
        if (Number(context.__tmpStrokeWidth || 0) > 0) context.strokeText(char, 0, radius);
        if (!context.__tmpFillTransparent) context.fillText(char, 0, radius);
        return;
    }

    if (Number(context.__tmpStrokeWidth || 0) > 0) context.strokeText(char, 0, -radius);
    if (!context.__tmpFillTransparent) context.fillText(char, 0, -radius);
}

export function apply(context, layer, fxSettings = {}) {
    const orientation = normalizedOrientation(fxSettings);
    const bottomReadable = orientation === "bottom_readable";
    const reverseOrder = Boolean(fxSettings.reverseOrder);
    const chars = charsFromLayer(layer, reverseOrder);
    if (!chars.length) return;

    const radius = Math.max(1, Number(fxSettings.radius ?? 260));
    const startAngle = Number(fxSettings.startAngle ?? (bottomReadable ? 180 : -90)) * Math.PI / 180;
    const spacing = Number(layer.letterSpacing || 0) + Number(fxSettings.extraSpacing || 0);
    const sign = fxSettings.direction === "counterclockwise" || bottomReadable ? -1 : 1;
    const flipOnPath = orientation === "inside" || bottomReadable;
    const centerOnAngle = Boolean(fxSettings.centerOnAngle ?? true);

    const advances = chars.map((char) => charAdvance(context, char, spacing));
    const totalAngle = advances.reduce((sum, advance) => sum + advance / radius, 0);
    let angle = centerOnAngle ? startAngle - sign * totalAngle / 2 : startAngle;

    context.save();
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.__tmpStrokeWidth = Number(layer.strokeWidth || 0);
    context.__tmpFillTransparent = Boolean(layer.fillTransparent);

    for (let i = 0; i < chars.length; i++) {
        const delta = advances[i] / radius;
        const mid = angle + sign * delta / 2;

        context.save();
        context.rotate(mid);
        drawGlyph(context, chars[i], radius, flipOnPath);
        context.restore();

        angle += sign * delta;
    }

    delete context.__tmpStrokeWidth;
    delete context.__tmpFillTransparent;
    context.restore();
}
