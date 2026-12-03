export const info = {
    id: "gradient_metallic",
    name: "Dégradé Chrome Métallique",
    description: "Simule une réflexion métallique de type chrome avec ligne d'horizon sur le texte.",
};

export const configSchema = [
    { name: "horizonPos", label: "Ligne d'horizon (%)", type: "number", default: 52, min: 20, max: 80, step: 1 },
    { name: "skyColorTop", label: "Ciel - Haut", type: "color", default: "#002a7f" },
    { name: "skyColorBot", label: "Ciel - Bas (Horizon)", type: "color", default: "#00f3ff" },
    { name: "groundColorTop", label: "Sol - Horizon", type: "color", default: "#ffffff" },
    { name: "groundColorBot", label: "Sol - Bas", type: "color", default: "#3a1200" },
];

export function apply(context, layer, fxSettings = {}, api = {}) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const horizonPos = Number(fxSettings.horizonPos ?? 52) / 100;

    const fontSize = layer.fontSize || 96;
    const lineHeight = layer.lineHeight || 1.15;
    const metrics = api.metrics;

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "900"} ${fontSize}px "${layer.fontFamily || "Arial"}"`;
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";

    const h = metrics?.height || fontSize;
    const topY = -fontSize / 2;
    const bottomY = h - fontSize / 2;
    
    // Position exacte de l'horizon
    const horizonY = topY + h * horizonPos;

    // On crée un dégradé linéaire vertical très serré au niveau de l'horizon
    const gradient = context.createLinearGradient(0, topY, 0, bottomY);
    gradient.addColorStop(0, fxSettings.skyColorTop || "#002a7f");         // Haut du ciel
    gradient.addColorStop(horizonPos - 0.01, fxSettings.skyColorBot || "#00f3ff"); // Bas du ciel lumineux
    gradient.addColorStop(horizonPos, fxSettings.groundColorTop || "#ffffff");    // Ligne d'horizon du sol (éclat blanc)
    gradient.addColorStop(horizonPos + 0.05, "#a14000");                          // Teinte terre cuite intermédiaire
    gradient.addColorStop(1, fxSettings.groundColorBot || "#3a1200");         // Bas du sol sombre

    context.fillStyle = gradient;

    // Pour le style chrome, un contour épais sombre extérieur renforce énormément l'effet d'acier découpé
    if (Number(layer.strokeWidth || 0) > 0) {
        context.strokeStyle = layer.strokeColor || "#000000";
        context.lineWidth = layer.strokeWidth;
        context.lineJoin = "round";
    }

    for (let j = 0; j < lines.length; j++) {
        const y = j * (fontSize * lineHeight);
        if (Number(layer.strokeWidth || 0) > 0) {
            context.strokeText(lines[j], 0, y);
        }
        context.fillText(lines[j], 0, y);
    }

    context.restore();
}