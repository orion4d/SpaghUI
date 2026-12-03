export const info = {
    id: "wave_warp",
    name: "Distorsion en Vague",
    description: "Ondule le texte le long d'une courbe sinusoïdale paramétrable.",
};

export const configSchema = [
    { name: "amplitude", label: "Amplitude (Hauteur)", type: "number", default: 30, min: 0, max: 200, step: 1 },
    { name: "frequency", label: "Fréquence (Longueur)", type: "number", default: 0.02, min: 0.005, max: 0.1, step: 0.005 },
    { name: "phase", label: "Phase (Décalage)", type: "number", default: 0, min: 0, max: 360, step: 5 },
    { name: "rotateLetters", label: "Suivre l'inclinaison", type: "checkbox", default: false },
];

export function apply(context, layer, fxSettings = {}) {
    const text = String(layer.text || "");
    const amplitude = Number(fxSettings.amplitude ?? 30);
    const frequency = Number(fxSettings.frequency ?? 0.02);
    const phaseRad = (Number(fxSettings.phase ?? 0) * Math.PI) / 180;
    const rotateLetters = Boolean(fxSettings.rotateLetters ?? false);

    const fontSize = layer.fontSize || 96;
    const letterSpacing = Number(layer.letterSpacing || 0);

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "450"} ${fontSize}px "${layer.fontFamily || "Arial"}"`;
    context.textBaseline = "middle";

    // Calcul de la largeur totale pour pouvoir centrer le texte manuellement caractère par caractère
    let totalWidth = 0;
    const chars = text.split("");
    const widths = chars.map(c => {
        const w = context.measureText(c).width;
        totalWidth += w + letterSpacing;
        return w;
    });
    if (chars.length > 0) totalWidth -= letterSpacing;

    // Détermination du point de départ X selon l'alignement
    let startX = 0;
    if (layer.align === "center") startX = -totalWidth / 2;
    else if (layer.align === "right") startX = -totalWidth;

    context.fillStyle = layer.fillTransparent ? "transparent" : (layer.color || "#ffffff");
    if (Number(layer.strokeWidth || 0) > 0) {
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = layer.strokeWidth;
    }

    let currentX = startX;

    for (let i = 0; i < chars.length; i++) {
        const char = chars[i];
        const charW = widths[i];
        
        // Position X centrale du caractère pour calculer la vague
        const posX = currentX + charW / 2;
        // Calcul de la hauteur Y via Sinus
        const posY = Math.sin(posX * frequency + phaseRad) * amplitude;

        context.save();
        context.translate(posX, posY);

        if (rotateLetters) {
            // Dérivée de sin(x) = cos(x) pour obtenir l'angle de la pente
            const angle = Math.cos(posX * frequency + phaseRad) * amplitude * frequency;
            context.rotate(angle);
        }

        // On dessine le caractère centré sur son repère local modifié
        context.textAlign = "center";
        if (Number(layer.strokeWidth || 0) > 0) {
            context.strokeText(char, 0, 0);
        }
        context.fillText(char, 0, 0);
        context.restore();

        currentX += charW + letterSpacing;
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const amplitude = Number(fxSettings.amplitude ?? 30);
    // On élargit la zone de rendu verticale pour que les sommets des vagues ne soient pas coupés
    return {
        ...baseMetrics,
        height: baseMetrics.height + amplitude * 2,
    };
}