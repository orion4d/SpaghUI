export const info = {
    id: "gradient_radial",
    name: "Dégradé Radial / Éclairage",
    description: "Crée une diffusion circulaire de couleur depuis le centre du texte.",
};

export const configSchema = [
    { name: "focalX", label: "Centre X (%)", type: "number", default: 50, min: 0, max: 100, step: 1 },
    { name: "focalY", label: "Centre Y (%)", type: "number", default: 50, min: 0, max: 100, step: 1 },
    { name: "radiusScale", label: "Rayon / Diffusion", type: "number", default: 0.8, min: 0.1, max: 3, step: 0.1 },
    { name: "innerColor", label: "Couleur Centre", type: "color", default: "#ffffff" },
    { name: "outerColor", label: "Couleur Externe", type: "color", default: "#9c27b0" },
];

export function apply(context, layer, fxSettings = {}, api = {}) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const focalPctX = Number(fxSettings.focalX ?? 50) / 100;
    const focalPctY = Number(fxSettings.focalY ?? 50) / 100;
    const radiusScale = Number(fxSettings.radiusScale ?? 0.8);

    const fontSize = layer.fontSize || 96;
    const lineHeight = layer.lineHeight || 1.15;
    const metrics = api.metrics;

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "800"} ${fontSize}px "${layer.fontFamily || "Arial"}"`;
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";

    const w = metrics?.width || 500;
    const h = metrics?.height || fontSize;

    // Coordonnées du centre focal mappées sur la bounding box du calque
    const startX = -w / 2 + w * focalPctX;
    const startY = h * focalPctY - (fontSize / 2);
    const maxRadius = Math.max(w, h) * radiusScale;

    // createRadialGradient(x0, y0, r0, x1, y1, r1)
    const gradient = context.createRadialGradient(startX, startY, 0, startX, startY, maxRadius);
    gradient.addColorStop(0, fxSettings.innerColor || "#ffffff");
    gradient.addColorStop(1, fxSettings.outerColor || "#9c27b0");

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