export const info = {
    id: "neon_glow",
    name: "Enseigne Néon Lumineuse",
    description: "Crée une véritable lueur néon en superposant des passes de flous de tailles différentes.",
};

export const configSchema = [
    { name: "neonColor", label: "Couleur du Néon", type: "color", default: "#00f3ff" },
    { name: "glowRadius", label: "Intensité lueur (px)", type: "number", default: 30, min: 5, max: 150, step: 1 },
    { name: "coreWidth", label: "Épaisseur du tube (px)", type: "number", default: 4, min: 1, max: 20, step: 0.5 },
    { name: "brokenEffect", label: "Effet tube défectueux", type: "checkbox", default: false },
];

export function apply(context, layer, fxSettings = {}) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const neonColor = fxSettings.neonColor || "#00f3ff";
    const glowRadius = Number(fxSettings.glowRadius ?? 30);
    const coreWidth = Number(fxSettings.coreWidth ?? 4);
    const brokenEffect = Boolean(fxSettings.brokenEffect ?? false);

    const fontSize = layer.fontSize || 96;
    const lineHeight = layer.lineHeight || 1.15;

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "700"} ${fontSize}px "${layer.fontFamily || "Arial"}"`;
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";
    context.lineCap = "round";

    const drawTextPath = (ctx) => {
        for (let j = 0; j < lines.length; j++) {
            const y = j * (fontSize * lineHeight);
            ctx.strokeText(lines[j], 0, y);
        }
    };

    // Faux hasard déterministe pour l'effet "néon cassé" sans scintillement constant
    if (brokenEffect) {
        let seed = (layer.x || 1) + layer.text.length;
        let rand = Math.sin(seed) * 10000;
        if ((rand - Math.floor(rand)) > 0.6) {
            context.globalAlpha = 0.15; // Le néon s'éteint presque complètement
        }
    }

    // PASSE 1 : La grande lueur d'ambiance très diffuse arrière
    context.save();
    context.strokeStyle = neonColor;
    context.lineWidth = coreWidth + glowRadius * 0.8;
    try { context.filter = `blur(${glowRadius}px)`; } catch {}
    drawTextPath(context);
    context.restore();

    // PASSE 2 : La lueur moyenne pour la saturation de couleur
    context.save();
    context.strokeStyle = neonColor;
    context.lineWidth = coreWidth + glowRadius * 0.2;
    try { context.filter = `blur(${Math.max(1, glowRadius * 0.25)}px)`; } catch {}
    drawTextPath(context);
    context.restore();

    // PASSE 3 : Le cœur blanc du tube (haute intensité)
    context.save();
    context.strokeStyle = "#ffffff";
    context.lineWidth = coreWidth;
    try { context.filter = `blur(${Math.max(1, coreWidth * 0.2)}px)`; } catch {}
    drawTextPath(context);
    context.restore();

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const glowRadius = Number(fxSettings.glowRadius ?? 30);
    return {
        ...baseMetrics,
        width: baseMetrics.width + glowRadius * 2,
        height: baseMetrics.height + glowRadius * 2,
    };
}