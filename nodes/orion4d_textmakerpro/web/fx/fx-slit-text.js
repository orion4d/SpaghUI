export const info = {
    id: "slit_text",
    name: "Texte Tranché Décalé",
    description: "Coupe le texte en deux portions et décale une des moitiés pour un effet de rupture unique.",
};

export const configSchema = [
    { name: "splitRatio", label: "Position de la coupe (%)", type: "number", default: 50, min: 10, max: 90, step: 1 },
    { name: "shiftX", label: "Décalage X (px)", type: "number", default: 25, min: -200, max: 200, step: 1 },
    { name: "shiftY", label: "Décalage Y (px)", type: "number", default: 0, min: -200, max: 200, step: 1 },
    { name: "drawCutLine", label: "Afficher ligne de coupe", type: "checkbox", default: false },
    { name: "lineColor", label: "Couleur de la ligne", type: "color", default: "#ff7373" },
];

export function apply(context, layer, fxSettings = {}) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const splitRatio = Number(fxSettings.splitRatio ?? 50) / 100;
    const shiftX = Number(fxSettings.shiftX ?? 25);
    const shiftY = Number(fxSettings.shiftY ?? 0);
    const drawCutLine = Boolean(fxSettings.drawCutLine ?? false);

    const fontSize = layer.fontSize || 96;
    const lineHeight = layer.lineHeight || 1.15;

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "450"} ${fontSize}px "${layer.fontFamily || "Arial"}"`;
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";

    const drawText = (ctx) => {
        for (let j = 0; j < lines.length; j++) {
            const y = j * (fontSize * lineHeight);
            if (Number(layer.strokeWidth || 0) > 0) {
                ctx.strokeText(lines[j], 0, y);
            }
            ctx.fillText(lines[j], 0, y);
        }
    };

    // Estimation de la bounding box locale pour la coupe
    const totalHeight = lines.length * fontSize * lineHeight + fontSize;
    const topY = -fontSize;
    const cutY = topY + totalHeight * splitRatio;

    if (Number(layer.strokeWidth || 0) > 0) {
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = layer.strokeWidth;
    }
    context.fillStyle = layer.fillTransparent ? "transparent" : (layer.color || "#ffffff");

    // --- PORTION SUPÉRIEURE ---
    context.save();
    context.beginPath();
    context.rect(-10000, -10000, 20000, 10000 + cutY);
    context.clip();
    drawText(context);
    context.restore();

    // --- PORTION INFÉRIEURE (DÉCALÉE) ---
    context.save();
    context.beginPath();
    context.rect(-10000, cutY, 20000, 20000);
    context.clip();
    context.translate(shiftX, shiftY);
    drawText(context);
    context.restore();

    // --- LIGNE DE COUPE OPTIONNELLE ---
    if (drawCutLine) {
        context.strokeStyle = fxSettings.lineColor || "#ff7373";
        context.lineWidth = 2;
        context.beginPath();
        context.moveTo(-totalHeight * 2, cutY);
        context.lineTo(totalHeight * 2, cutY);
        context.stroke();
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const shiftX = Math.abs(Number(fxSettings.shiftX ?? 25));
    const shiftY = Math.abs(Number(fxSettings.shiftY ?? 0));
    return {
        ...baseMetrics,
        width: baseMetrics.width + shiftX * 2,
        height: baseMetrics.height + shiftY * 2,
    };
}