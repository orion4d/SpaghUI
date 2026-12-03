export const info = {
  id: "orbit_vector",
  name: "Orbit Vector / Vecteur orbital",
  description: "Distribue les lettres le long d'une orbite techno inclinée, parfaite pour identités spatiales, drones, IA ou labels futuristes.",
};

export const configSchema = [
  { name: "radiusX", label: "Rayon X", type: "number", default: 170, min: 20, max: 600, step: 1 },
  { name: "radiusY", label: "Rayon Y", type: "number", default: 54, min: 10, max: 300, step: 1 },
  { name: "startAngle", label: "Angle départ", type: "number", default: -140, min: -360, max: 360, step: 1 },
  { name: "arcSpan", label: "Arc total", type: "number", default: 220, min: 20, max: 360, step: 1 },
  { name: "tilt", label: "Inclinaison globale (°)", type: "number", default: -18, min: -90, max: 90, step: 1 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const rx=Number(fxSettings.radiusX??170), ry=Number(fxSettings.radiusY??54), start=Number(fxSettings.startAngle??-140)*Math.PI/180, span=Number(fxSettings.arcSpan??220)*Math.PI/180, tilt=Number(fxSettings.tilt??-18)*Math.PI/180;
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  context.rotate(tilt);
  const n=chars.length;
  for(let i=0;i<n;i++){
    const t=n===1?0.5:i/(n-1); const a=start + t*span; const x=Math.cos(a)*rx; const y=Math.sin(a)*ry; const tangent=Math.atan2(Math.cos(a)*ry, -Math.sin(a)*rx);
    context.save(); context.translate(x,y); context.rotate(tangent); if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0); if(!layer.fillTransparent) context.fillText(chars[i],0,0); context.restore();
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){
  const rx=Math.abs(Number(fxSettings.radiusX??170)), ry=Math.abs(Number(fxSettings.radiusY??54));
  return {...baseMetrics, width: Math.max(baseMetrics.width, rx*2+120), height: Math.max(baseMetrics.height, ry*2+120)};
}
