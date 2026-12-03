export const info = {
    id: "double_stroke",
    name: "Double Contour",
    description: "Ajoute deux bandes de contour indépendantes autour du texte avec gestion de l'écartement.",
};

export const configSchema = [
    { name: "stroke1Width", label: "Épaisseur Contour 1 (Intérieur)", type: "number", default: 6, min: 0, max: 100, step: 1 },
    { name: "stroke1Color", label: "Couleur Contour 1", type: "color", default: "#ff7373" },
    { name: "gap", label: "Espacement / Vide (px)", type: "number", default: 4, min: 0, max: 50, step: 1 },
    { name: "stroke2Width", label: "Épaisseur Contour 2 (Extérieur)", type: "number", default: 6, min: 0, max: 100, step: 1 },
    { name: "stroke2Color", label: "Couleur Contour 2", type: "color", default: "#191c23" },
    { name: "transparentGap", label: "Rendre l'espace transparent", type: "checkbox", default: true },
    { name: "gapColor", label: "Couleur de l'espace (si opaque)", type: "color", default: "#ffffff" },
];

export function apply(context, layer, fxSettings = {}) {
    const lines = String(layer.text || "").split(/\r?\n/);
    
    // Récupération et conversion des paramètres
    const s1Width = Number(fxSettings.stroke1Width ?? 6);
    const s1Color = fxSettings.stroke1Color || "#ff7373";
    const gap = Number(fxSettings.gap ?? 4);
    const s2Width = Number(fxSettings.stroke2Width ?? 6);
    const s2Color = fxSettings.stroke2Color || "#191c23";
    const transparentGap = Boolean(fxSettings.transparentGap ?? true);
    const gapColor = fxSettings.gapColor || "#ffffff";

    const fontSize = layer.fontSize || 96;
    const lineHeight = layer.lineHeight || 1.15;

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "700"} ${fontSize}px "${layer.fontFamily || "Arial"}"`;
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";
    context.lineJoin = "round";
    context.lineCap = "round";

    // Fonction utilitaire pour dessiner les lignes de texte en mode "Contour" (Stroke)
    const strokeAllLines = (ctx, width, color) => {
        ctx.lineWidth = width;
        ctx.strokeStyle = color;
        for (let j = 0; j < lines.length; j++) {
            const y = j * (fontSize * lineHeight);
            ctx.strokeText(lines[j], 0, y);
        }
    };

    // Fonction utilitaire pour dessiner le texte plein (Fill)
    const fillAllLines = (ctx, color) => {
        ctx.fillStyle = color;
        for (let j = 0; j < lines.length; j++) {
            const y = j * (fontSize * lineHeight);
            ctx.fillText(lines[j], 0, y);
        }
    };

    // --- PASSE 1 : CONTOUR EXTÉRIEUR (Le plus large) ---
    // Sa largeur totale cumulée = (Contour 1) + (Espace) + (Contour 2) multiplié par 2 car le tracé du canvas s'exécute à cheval (centre) sur le vecteur du texte.
    const totalOuterWidth = (s1Width + gap + s2Width) * 2;
    if (s2Width > 0) {
        strokeAllLines(context, totalOuterWidth, s2Color);
    }

    // --- PASSE 2 : L'ESPACE INTERMÉDIAIRE (GAP) ---
    // Si on veut qu'il soit transparent, on utilise la fusion 'destination-out' pour gommer l'excédent du contour 2
    const totalGapWidth = (s1Width + gap) * 2;
    if (gap > 0) {
        if (transparentGap) {
            context.save();
            context.globalCompositeOperation = "destination-out";
            // On applique une couleur opaque quelconque (le noir suffit) juste pour créer le masque de découpe transparent
            strokeAllLines(context, totalGapWidth, "#000000"); 
            context.restore();
        } else {
            strokeAllLines(context, totalGapWidth, gapColor);
        }
    }

    // --- PASSE 3 : CONTOUR INTÉRIEUR ---
    if (s1Width > 0) {
        strokeAllLines(context, s1Width * 2, s1Color);
    }

    // --- PASSE 4 : LE TEXTE DE FACE PRINCIPAL ---
    // On applique la couleur par défaut définie sur le calque original (sauf s'il est coché transparent)
    if (!layer.fillTransparent) {
        fillAllLines(context, layer.color || "#ffffff");
    }

    context.restore();
}

export function measure(layer, baseMetrics, fxSettings = {}) {
    const s1Width = Number(fxSettings.stroke1Width ?? 6);
    const gap = Number(fxSettings.gap ?? 4);
    const s2Width = Number(fxSettings.stroke2Width ?? 6);
    
    // On augmente les marges de sécurité du Canvas pour que le contour le plus externe ne soit pas tronqué aux extrémités.
    const maxBleed = (s1Width + gap + s2Width) * 2;
    
    return {
        ...baseMetrics,
        width: baseMetrics.width + maxBleed,
        height: baseMetrics.height + maxBleed,
    };
}