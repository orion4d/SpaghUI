export const info = {
  id: "neural_stream",
  name: "Neural Stream / Flux neuronal",
  description: "Fait converger ou diverger le texte comme un flux de données ou un titre de séquence d'interface avancée.",
};

export const configSchema = [
  { name: "mode", label: "Mode", type: "select", default: "converge", options:[{value:"converge",label:"Converger"},{value:"diverge",label:"Diverger"}] },
  { name: "funnel", label: "Compression", type: "number", default: 0.42, min: 0, max: 0.95, step: 0.01 },
  { name: "rise", label: "Canal vertical", type: "number", default: 24, min: -120, max: 120, step: 1 },
  { name: "twist", label: "Twist (°)", type: "number", default: 10, min: -60, max: 60, step: 1 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const mode=fxSettings.mode||"converge"; const funnel=Number(fxSettings.funnel??0.42); const rise=Number(fxSettings.rise??24); const twist=Number(fxSettings.twist??10)*Math.PI/180; const spacing=Number(layer.letterSpacing||0);

  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";

  const widths=chars.map(ch=>context.measureText(ch).width);
  const n=chars.length;
  const scales=chars.map((_,i)=>{const t=n===1?0:i/(n-1); return mode==="converge" ? 1-(1-t)*funnel : 1-t*funnel;});
  const eWidths=widths.map((w,i)=>w*scales[i]);
  const total=eWidths.reduce((s,w)=>s+w,0)+Math.max(0,n-1)*spacing;
  let cursor=-total/2;

  for(let i=0;i<n;i++){
    const x=cursor+eWidths[i]/2;
    const t=n===1?0:i/(n-1);
    const y=(t-0.5)*-rise;
    const rot=(t-0.5)*twist;
    context.save(); context.translate(x,y); context.rotate(rot); context.scale(scales[i], scales[i]);
    if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0);
    if(!layer.fillTransparent) context.fillText(chars[i],0,0);
    context.restore();
    cursor += eWidths[i] + spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){
  const rise=Math.abs(Number(fxSettings.rise??24));
  return {...baseMetrics, width: baseMetrics.width + 80, height: baseMetrics.height + rise + 60};
}
