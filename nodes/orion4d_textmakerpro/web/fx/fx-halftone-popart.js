export const info = {
    id: "halftone_popart",
    name: "Trame Demi-teintes Pop-Art",
    description: "Remplit le texte d'un motif de points d'imprimerie style bande dessinée vintage.",
};

export const configSchema = [
    { name: "dotSize", label: "Taille des points", type: "number", default: 4, min: 1, max: 20, step: 0.5 },
    { name: "spacing", label: "Espacement (px)", type: "number", default: 10, min: 3, max: 40, step: 1 },
    { name: "dotColor", label: "Couleur des points", type: "color", default: "#000000" },
    { name: "bgColor", label: "Couleur de Fond", type: "color", default: "#ffcc00" },
    { name: "useBg", label: "Activer couleur fond", type: "checkbox", default: true },
];

export function apply(context, layer, fxSettings = {}) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const dotSize = Number(fxSettings.dotSize ?? 4);
    const spacing = Number(fxSettings.spacing ?? 10);
    const dotColor = fxSettings.dotColor || "#000000";
    const bgColor = fxSettings.bgColor || "#ffcc00";
    const useBg = Boolean(fxSettings.useBg ?? true);

    const fontSize = layer.fontSize || 96;
    const lineHeight = layer.lineHeight || 1.15;

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "450"} ${fontSize}px "${layer.fontFamily || "Arial"}"`;
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";

    // Étape 1 : Rendu de la couleur de fond (si cochée)
    if (useBg) {
        context.fillStyle = bgColor;
        for (let j = 0; j < lines.length; j++) {
            const y = j * (fontSize * lineHeight);
            context.fillText(lines[j], 0, y);
        }
    }

    // Étape 2 : Création dynamique du pattern de demi-teintes
    const patternCanvas = document.createElement("canvas");
    patternCanvas.width = spacing;
    patternCanvas.height = spacing;
    const pCtx = patternCanvas.getContext("2d");

    pCtx.fillStyle = dotColor;
    pCtx.beginPath();
    // Dessine le point centré dans sa cellule
    pCtx.arc(spacing / 2, spacing / 2, dotSize / 2, 0, Math.PI * 2);
    pCtx.fill();

    const pattern = context.createPattern(patternCanvas, "repeat");

    // Étape 3 : Application de la trame de points
    context.fillStyle = pattern;
    for (let j = 0; j < lines.length; j++) {
        const y = j * (fontSize * lineHeight);
        context.fillText(lines[j], 0, y);
    }

    // Étape 4 : Dessin du contour par-dessus (si configuré sur le calque)
    if (Number(layer.strokeWidth || 0) > 0) {
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = layer.strokeWidth;
        for (let j = 0; j < lines.length; j++) {
            const y = j * (fontSize * lineHeight);
            context.strokeText(lines[j], 0, y);
        }
    }

    context.restore();
}