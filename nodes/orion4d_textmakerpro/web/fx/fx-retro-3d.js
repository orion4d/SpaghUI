export const info = {
    id: "retro_3d",
    name: "Extrusion 3D Rétro",
    description: "Ajoute une fausse perspective 3D linéaire derrière le texte.",
};

export const configSchema = [
    { name: "depth", label: "Profondeur (px)", type: "number", default: 15, min: 0, max: 100, step: 1 },
    { name: "angle", label: "Angle de fuite (°)", type: "number", default: 45, min: 0, max: 360, step: 5 },
    { name: "3dColor", label: "Couleur 3D", type: "color", default: "#4a1525" },
];

export function apply(context, layer, fxSettings = {}) {
    const lines = String(layer.text || "").split(/\r?\n/);
    const depth = Number(fxSettings.depth ?? 15);
    const angleRad = (Number(fxSettings.angle ?? 45) * Math.PI) / 180;
    
    const dirX = Math.cos(angleRad);
    const dirY = Math.sin(angleRad);

    context.save();
    context.font = `${layer.fontStyle || "normal"} ${layer.fontWeight || "450"} ${layer.fontSize || 96}px "${layer.fontFamily || "Arial"}"`;
    context.textAlign = layer.align || "center";
    context.textBaseline = "middle";

    // 1. Rendu de l'extrusion (de l'arrière vers l'avant)
    context.fillStyle = fxSettings["3dColor"] || "#4a1525";
    for (let i = depth; i > 0; i--) {
        const offsetX = dirX * i;
        const offsetY = dirY * i;
        
        for (let j = 0; j < lines.length; j++) {
            // Logique de positionnement Y standard de ton app-editor
            const y = j * (layer.fontSize * (layer.lineHeight || 1.15)); 
            context.fillText(lines[j], offsetX, y + offsetY);
        }
    }

    // 2. Rendu du texte de face principal (utilise la couleur du calque)
    context.fillStyle = layer.fillTransparent ? "transparent" : (layer.color || "#ffffff");
    for (let j = 0; j < lines.length; j++) {
        const y = j * (layer.fontSize * (layer.lineHeight || 1.15));
        if (Number(layer.strokeWidth || 0) > 0) {
            context.strokeStyle = layer.strokeColor || "#000000";
            context.lineWidth = layer.strokeWidth;
            context.strokeText(lines[j], 0, y);
        }
        context.fillText(lines[j], 0, y);
    }

    context.restore();
}