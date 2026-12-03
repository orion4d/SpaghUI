export const info = {
  id: "noise_tremor",
  name: "Noise Tremor / Tremblement",
  description: "Ajoute un tremblement irrégulier contrôlé, plus organique qu'un simple jitter, pour looks trash, vieux print ou urgence.",
};

export const configSchema = [
  { name: "amount", label: "Amplitude", type: "number", default: 10, min: 0, max: 120, step: 1 },
  { name: "rotation", label: "Rotation max (°)", type: "number", default: 7, min: 0, max: 90, step: 1 },
  { name: "drift", label: "Drift horizontal", type: "number", default: 8, min: -80, max: 80, step: 1 },
  { name: "seed", label: "Seed", type: "number", default: 13, min: 0, max: 9999, step: 1 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function n(v){const x=Math.sin(v*127.1)*43758.5453; return x-Math.floor(x);} 

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return; const amount=Number(fxSettings.amount??10), rotation=Number(fxSettings.rotation??7)*Math.PI/180, drift=Number(fxSettings.drift??8), seed=Number(fxSettings.seed??13), spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round"; context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width), total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const x=cursor+widths[i]/2 + (i/Math.max(1,chars.length-1))*drift; const r1=n(seed+i*1.7), r2=n(seed+i*4.9), r3=n(seed+i*9.3); const ox=(r1*2-1)*amount; const oy=(r2*2-1)*amount*0.8; const rr=(r3*2-1)*rotation;
    context.save(); context.translate(x+ox,oy); context.rotate(rr); if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0); if(!layer.fillTransparent) context.fillText(chars[i],0,0); context.restore(); cursor+=widths[i]+spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const a=Math.abs(Number(fxSettings.amount??10))+Math.abs(Number(fxSettings.drift??8)); return {...baseMetrics, width: baseMetrics.width+a*2+50, height: baseMetrics.height+a*2+50}; }
