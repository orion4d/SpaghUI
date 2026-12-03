export const info = {
  id: "holo_wave",
  name: "Holo Wave / Onde holographique",
  description: "Déforme le texte comme une onde holographique lisse, avec oscillation verticale et rotation progressive des glyphes.",
};

export const configSchema = [
  { name: "amplitude", label: "Amplitude", type: "number", default: 26, min: 0, max: 240, step: 1 },
  { name: "cycles", label: "Cycles", type: "number", default: 1.8, min: 0.1, max: 8, step: 0.1 },
  { name: "phase", label: "Phase (°)", type: "number", default: 0, min: -360, max: 360, step: 1 },
  { name: "tilt", label: "Tilt des lettres", type: "number", default: 0.5, min: 0, max: 2, step: 0.01 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const amplitude=Number(fxSettings.amplitude??26), cycles=Number(fxSettings.cycles??1.8), phase=Number(fxSettings.phase??0)*Math.PI/180, tilt=Number(fxSettings.tilt??0.5), spacing=Number(layer.letterSpacing||0);

  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";

  const widths=chars.map(ch=>context.measureText(ch).width);
  const total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing;
  let cursor=-total/2;

  for(let i=0;i<chars.length;i++){
    const x=cursor+widths[i]/2;
    const nx=total===0?0:(x/(total/2||1));
    const a=nx*Math.PI*cycles + phase;
    const y=Math.sin(a)*amplitude;
    const rot=Math.atan2(Math.cos(a)*amplitude*tilt, 1);
    context.save(); context.translate(x,y); context.rotate(rot);
    if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0);
    if(!layer.fillTransparent) context.fillText(chars[i],0,0);
    context.restore();
    cursor += widths[i] + spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){
  const amp=Math.abs(Number(fxSettings.amplitude??26));
  return {...baseMetrics, width: baseMetrics.width + 40, height: baseMetrics.height + amp*2 + 40};
}
