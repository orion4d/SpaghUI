export const info = {
    id: "gradient_multi",
    name: "Dégradé Linéaire Avancé",
    description: "Applique un dégradé multicolore directionnel ajusté à la taille réelle du texte.",
};

export const configSchema = [
    { name: "angle", label: "Angle du dégradé (°)", type: "number", default: 90, min: 0, max: 360, step: 5 },
    { name: "color1", label: "Couleur Départ (0%)", type: "color", default: "#ff007f" },
    { name: "color2", label: "Couleur Milieu 1 (33%)", type: "color", default: "#72a7ff" },
    { name: "color3", label: "Couleur Milieu 2 (66%)", type: "color", default: "#00f3ff" },
    { name: "color4", label: "Couleur Fin (100%)", type: "color", default: "#66d28f" },
];

export function apply(context, layer, fxSettings = {}, api = {}) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const angleDeg = Number(fxSettings.angle ?? 90);
    
    const fontSize = layer.fontSize || 96;
    const lineHeight = layer.lineHeight || 1.15;
    const metrics = api.metrics; // Utilisation des métriques globales passées par l'éditeur

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "700"} ${fontSize}px "${layer.fontFamily || "Arial"}"`;
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";

    // 1. Définition des dimensions de la boîte de texte
    const w = metrics?.width || 500;
    const h = metrics?.height || fontSize;

    // 2. Calcul des vecteurs de direction selon l'angle (centré sur le bloc de texte)
    const angleRad = (angleDeg * Math.PI) / 180;
    const cx = 0;
    const cy = h / 4; // Ajustement empirique du centre vertical
    
    // Extrémités du dégradé basées sur la bounding box
    const r = Math.sqrt((w * w) + (h * h)) / 2;
    const x0 = cx - Math.cos(angleRad) * (w / 2);
    const y0 = cy - Math.sin(angleRad) * (h / 2);
    const x1 = cx + Math.cos(angleRad) * (w / 2);
    const y1 = cy + Math.sin(angleRad) * (h / 2);

    const gradient = context.createLinearGradient(x0, y0, x1, y1);
    gradient.addColorStop(0, fxSettings.color1 || "#ff007f");
    gradient.addColorStop(0.33, fxSettings.color2 || "#72a7ff");
    gradient.addColorStop(0.66, fxSettings.color3 || "#00f3ff");
    gradient.addColorStop(1, fxSettings.color4 || "#66d28f");

    // 3. Rendu
    context.fillStyle = gradient;
    
    for (let j = 0; j < lines.length; j++) {
        const y = j * (fontSize * lineHeight);
        if (Number(layer.strokeWidth || 0) > 0) {
            context.strokeStyle = layer.strokeColor || "#000000";
            context.lineWidth = layer.strokeWidth;
            context.strokeText(lines[j], 0, y);
        }
        context.fillText(lines[j], 0, y);
    }

    context.restore();
}