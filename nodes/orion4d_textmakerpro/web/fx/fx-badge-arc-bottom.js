export const info = {
  id: "badge_arc_bottom",
  name: "Badge Arc Bottom / Arc bas",
  description: "Texte courbé pour la partie basse d'un badge ou d'un logo rond, lisible dans le bon sens.",
};

export const configSchema = [
  { name: "radius", label: "Rayon", type: "number", default: 180, min: 20, max: 800, step: 1 },
  { name: "startAngle", label: "Angle départ", type: "number", default: 30, min: -360, max: 360, step: 1 },
  { name: "endAngle", label: "Angle fin", type: "number", default: 150, min: -360, max: 360, step: 1 },
  { name: "upright", label: "Texte lisible", type: "checkbox", default: true },
  { name: "reverseOrder", label: "Inverser l'ordre", type: "checkbox", default: true },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}

export function apply(context, layer, fxSettings={}){
  let chars=[...String(layer.text||"")]; if(!chars.length) return;
  if(Boolean(fxSettings.reverseOrder??true)) chars=[...chars].reverse();
  const radius=Number(fxSettings.radius??180), start=Number(fxSettings.startAngle??30)*Math.PI/180, end=Number(fxSettings.endAngle??150)*Math.PI/180, upright=Boolean(fxSettings.upright??true);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round"; context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const n=chars.length;
  for(let i=0;i<n;i++){
    const t=n===1?0.5:i/(n-1); const a=start+(end-start)*t; const x=Math.cos(a)*radius; const y=Math.sin(a)*radius;
    context.save(); context.translate(x,y); context.rotate(upright ? a-Math.PI/2 : a+Math.PI/2); if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0); if(!layer.fillTransparent) context.fillText(chars[i],0,0); context.restore();
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const r=Math.abs(Number(fxSettings.radius??180)); return {...baseMetrics, width: Math.max(baseMetrics.width,r*2+100), height: Math.max(baseMetrics.height,r+120)}; }
