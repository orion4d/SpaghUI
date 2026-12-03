export const info = {
  id: "orbit_oval",
  name: "Orbit Oval / Orbite",
  description: "Distribue les lettres le long d'une orbite ovale, pratique pour labels, logos ou badges atypiques.",
};

export const configSchema = [
  { name: "radiusX", label: "Rayon X", type: "number", default: 180, min: 10, max: 600, step: 1 },
  { name: "radiusY", label: "Rayon Y", type: "number", default: 80, min: 10, max: 400, step: 1 },
  { name: "startAngle", label: "Angle départ", type: "number", default: -90, min: -360, max: 360, step: 1 },
  { name: "arcSpan", label: "Arc total (°)", type: "number", default: 300, min: 30, max: 360, step: 1 },
  { name: "rotateChars", label: "Orienter les lettres", type: "checkbox", default: true },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const rx=Number(fxSettings.radiusX??180), ry=Number(fxSettings.radiusY??80), start=Number(fxSettings.startAngle??-90)*Math.PI/180, span=Number(fxSettings.arcSpan??300)*Math.PI/180, rotateChars=Boolean(fxSettings.rotateChars??true);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const n=chars.length;
  for(let i=0;i<n;i++){
    const t=n===1?0.5:i/(n-1); const a=start + (t-0.5)*span; const x=Math.cos(a)*rx; const y=Math.sin(a)*ry; const tangent=Math.atan2(Math.cos(a)*ry,-Math.sin(a)*rx);
    context.save(); context.translate(x,y); if(rotateChars) context.rotate(tangent); if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0); if(!layer.fillTransparent) context.fillText(chars[i],0,0); context.restore();
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const rx=Math.abs(Number(fxSettings.radiusX??180)), ry=Math.abs(Number(fxSettings.radiusY??80)); return {...baseMetrics, width: Math.max(baseMetrics.width, rx*2+100), height: Math.max(baseMetrics.height, ry*2+100)}; }
