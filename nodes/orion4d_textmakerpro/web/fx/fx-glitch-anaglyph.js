export const info = {
    id: "glitch_anaglyph",
    name: "Glitch Anaglyphe",
    description: "Sépare les canaux RGB (Rouge/Cyan) avec lignes de balayage et distorsions horizontales.",
};

export const configSchema = [
    { name: "offset", label: "Décalage RGB (px)", type: "number", default: 6, min: 0, max: 50, step: 1 },
    { name: "sliceFrequency", label: "Fréquence Découpures", type: "number", default: 4, min: 0, max: 20, step: 1 },
    { name: "sliceMaxShift", label: "Déplacement Max (px)", type: "number", default: 15, min: 0, max: 100, step: 1 },
    { name: "scanlines", label: "Lignes de balayage", type: "checkbox", default: true },
];

export function apply(context, layer, fxSettings = {}) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const offset = Number(fxSettings.offset ?? 6);
    const sliceFrequency = Number(fxSettings.sliceFrequency ?? 4);
    const sliceMaxShift = Number(fxSettings.sliceMaxShift ?? 15);
    const useScanlines = Boolean(fxSettings.scanlines ?? true);

    const fontSize = layer.fontSize || 96;
    const lineHeight = layer.lineHeight || 1.15;

    // Fonction interne pour dessiner le bloc de texte brut
    const drawRawText = (ctx) => {
        for (let j = 0; j < lines.length; j++) {
            const y = j * (fontSize * lineHeight);
            if (Number(layer.strokeWidth || 0) > 0) {
                ctx.strokeText(lines[j], 0, y);
            }
            ctx.fillText(lines[j], 0, y);
        }
    };

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "450"} ${fontSize}px "${layer.fontFamily || "Arial"}"`;
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";

    if (Number(layer.strokeWidth || 0) > 0) {
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = layer.strokeWidth;
    }

    // --- ÉTAPE 1 : Rendu des Canaux Chromatiques Séparés ---
    context.globalCompositeOperation = "screen";

    // Canal Rouge (Gauche)
    context.save();
    context.fillStyle = "#ff0000";
    context.translate(-offset, 0);
    drawRawText(context);
    context.restore();

    // Canal Cyan (Droite)
    context.save();
    context.fillStyle = "#00ffff";
    context.translate(offset, 0);
    drawRawText(context);
    context.restore();

    // Canal Blanc central optionnel (pour redonner de la consistance au centre)
    context.save();
    context.fillStyle = layer.color || "#ffffff";
    context.globalAlpha = 0.3; 
    drawRawText(context);
    context.restore();

    // --- ÉTAPE 2 : Découpures Horizontales (Slicing) ---
    if (sliceFrequency > 0 && sliceMaxShift > 0) {
        context.globalCompositeOperation = "source-over";
        // On utilise l'ID ou le contenu pour générer un faux hasard déterministe (évite le scintillement)
        let seed = layer.text.length + (layer.x || 0);
        const pseudoRandom = () => {
            let x = Math.sin(seed++) * 10000;
            return x - Math.floor(x);
        };

        const totalHeight = lines.length * fontSize * lineHeight + fontSize;
        const startY = -fontSize;

        for (let i = 0; i < sliceFrequency; i++) {
            if (pseudoRandom() > 0.4) { // 60% de chance d'appliquer la découpure
                const sliceH = pseudoRandom() * (fontSize * 0.5) + 5;
                const sliceY = startY + pseudoRandom() * totalHeight;
                const shiftX = (pseudoRandom() - 0.5) * 2 * sliceMaxShift;

                // Création d'un masque de découpe horizontal
                context.save();
                context.beginPath();
                context.rect(-10000, sliceY, 20000, sliceH);
                context.clip();

                // On redessine le contenu complet décalé uniquement dans la zone clippée
                context.translate(shiftX, 0);
                context.globalAlpha = 0.8;
                drawRawText(context);
                context.restore();
            }
        }
    }

    // --- ÉTAPE 3 : Lignes C.R.T Scanlines ---
    if (useScanlines) {
        context.globalCompositeOperation = "source-atop"; // S'applique uniquement sur les pixels dessinés
        context.fillStyle = "rgba(0, 0, 0, 0.25)";
        const totalHeight = lines.length * fontSize * lineHeight + fontSize * 2;
        for (let y = -fontSize * 2; y < totalHeight; y += 4) {
            context.fillRect(-10000, y, 20000, 2);
        }
    }

    context.restore();
}

export function measure(layer, baseMetrics) {
    // On élargit la boîte englobante pour éviter que les aberrations chromatiques et découpures soient rognées
    return {
        ...baseMetrics,
        width: baseMetrics.width + 100,
        height: baseMetrics.height + 40,
    };
}