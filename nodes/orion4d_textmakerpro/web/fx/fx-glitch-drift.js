export const info = {
  id: "glitch_drift",
  name: "Glitch Drift / Dérive",
  description: "Décale chaque lettre avec une dérive pseudo-aléatoire contrôlée, pour un rendu cyber instable mais lisible.",
};

export const configSchema = [
  { name: "offset", label: "Décalage max", type: "number", default: 14, min: 0, max: 140, step: 1 },
  { name: "rotation", label: "Rotation max (°)", type: "number", default: 8, min: 0, max: 90, step: 1 },
  { name: "driftX", label: "Dérive X", type: "number", default: 12, min: -120, max: 120, step: 1 },
  { name: "seed", label: "Seed", type: "number", default: 21, min: 0, max: 9999, step: 1 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function rand(n){const x=Math.sin(n*12.9898+78.233)*43758.5453; return x-Math.floor(x);} 

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const offset=Number(fxSettings.offset??14), rotation=Number(fxSettings.rotation??8)*Math.PI/180, driftX=Number(fxSettings.driftX??12), seed=Number(fxSettings.seed??21), spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width), total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const x=cursor+widths[i]/2 + (chars.length===1 ? 0 : (i/(chars.length-1)-0.5)*driftX);
    const rx=(rand(seed+i*2.31)*2-1)*offset;
    const ry=(rand(seed+i*6.17)*2-1)*offset*0.8;
    const rr=(rand(seed+i*9.53)*2-1)*rotation;
    context.save(); context.translate(x+rx, ry); context.rotate(rr);
    if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0);
    if(!layer.fillTransparent) context.fillText(chars[i],0,0);
    context.restore();
    cursor += widths[i] + spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){
  const pad=Math.abs(Number(fxSettings.offset??14))+Math.abs(Number(fxSettings.driftX??12))+24;
  return {...baseMetrics, width: baseMetrics.width + pad*2, height: baseMetrics.height + pad + 30};
}
