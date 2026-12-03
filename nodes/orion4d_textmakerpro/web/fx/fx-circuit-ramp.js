export const info = {
  id: "circuit_ramp",
  name: "Circuit Ramp / Rampe techno",
  description: "Dispose les lettres sur une montée angulaire propre, comme un marquage de circuit, de boîtier ou d'interface futuriste.",
};

export const configSchema = [
  { name: "rise", label: "Montée", type: "number", default: 30, min: -180, max: 180, step: 1 },
  { name: "skew", label: "Skew (°)", type: "number", default: 18, min: -70, max: 70, step: 1 },
  { name: "stepX", label: "Pas horizontal", type: "number", default: 6, min: -80, max: 120, step: 1 },
  { name: "microScale", label: "Variation d'échelle", type: "number", default: 0.12, min: -0.8, max: 0.8, step: 0.01 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const rise=Number(fxSettings.rise??30), skew=Number(fxSettings.skew??18)*Math.PI/180, stepX=Number(fxSettings.stepX??6), microScale=Number(fxSettings.microScale??0.12), spacing=Number(layer.letterSpacing||0);

  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";

  const widths=chars.map(ch=>context.measureText(ch).width);
  const total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*(spacing+stepX);
  let cursor=-total/2;

  for(let i=0;i<chars.length;i++){
    const x=cursor+widths[i]/2+i*stepX;
    const t=chars.length===1?0:i/(chars.length-1);
    const y=(t-0.5)*-rise;
    const scale=1 + (t-0.5)*microScale;
    context.save();
    context.translate(x,y);
    context.scale(scale,scale);
    context.transform(1,0,Math.tan(skew),1,0,0);
    if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0);
    if(!layer.fillTransparent) context.fillText(chars[i],0,0);
    context.restore();
    cursor += widths[i] + spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){
  const rise=Math.abs(Number(fxSettings.rise??30));
  const stepX=Math.abs(Number(fxSettings.stepX??6));
  const count=Math.max(1,String(layer.text||"").length);
  return {...baseMetrics, width: baseMetrics.width + stepX*count + 80, height: baseMetrics.height + rise + 60};
}
