export const info = {
  id: "seal_ring",
  name: "Seal Ring / Sceau",
  description: "Distribue le texte sur presque tout un cercle, idéal pour tampons, sceaux et emblèmes.",
};

export const configSchema = [
  { name: "radius", label: "Rayon", type: "number", default: 160, min: 20, max: 700, step: 1 },
  { name: "arcSpan", label: "Arc total (°)", type: "number", default: 300, min: 60, max: 360, step: 1 },
  { name: "startAngle", label: "Angle centre", type: "number", default: -90, min: -360, max: 360, step: 1 },
  { name: "inside", label: "Orientation interne", type: "checkbox", default: false },
  { name: "reverseOrder", label: "Inverser l'ordre", type: "checkbox", default: false },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}

export function apply(context, layer, fxSettings={}){
  let chars=[...String(layer.text||"")]; if(!chars.length) return; if(Boolean(fxSettings.reverseOrder??false)) chars=[...chars].reverse();
  const radius=Number(fxSettings.radius??160), arcSpan=Number(fxSettings.arcSpan??300)*Math.PI/180, startCenter=Number(fxSettings.startAngle??-90)*Math.PI/180, inside=Boolean(fxSettings.inside??false);
  const start=startCenter-arcSpan/2; const end=startCenter+arcSpan/2;
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round"; context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const n=chars.length;
  for(let i=0;i<n;i++){
    const t=n===1?0.5:i/(n-1); const a=start+(end-start)*t; const x=Math.cos(a)*radius; const y=Math.sin(a)*radius;
    context.save(); context.translate(x,y); context.rotate(inside ? a-Math.PI/2 : a+Math.PI/2); if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0); if(!layer.fillTransparent) context.fillText(chars[i],0,0); context.restore();
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const r=Math.abs(Number(fxSettings.radius??160)); return {...baseMetrics, width: Math.max(baseMetrics.width,r*2+120), height: Math.max(baseMetrics.height,r*2+120)}; }
