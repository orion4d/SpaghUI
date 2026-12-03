export const info = {
  id: "skew_ramp",
  name: "Skew Ramp / Rampe",
  description: "Applique une montée progressive de skew et de hauteur, utile pour looks techno, sport ou italique extrême.",
};

export const configSchema = [
  { name: "skewStart", label: "Skew départ (°)", type: "number", default: 0, min: -70, max: 70, step: 1 },
  { name: "skewEnd", label: "Skew fin (°)", type: "number", default: 28, min: -70, max: 70, step: 1 },
  { name: "rise", label: "Montée", type: "number", default: 26, min: -160, max: 160, step: 1 },
  { name: "scaleDrift", label: "Variation taille", type: "number", default: 0.18, min: -0.8, max: 0.8, step: 0.01 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return; const skewStart=Number(fxSettings.skewStart??0)*Math.PI/180, skewEnd=Number(fxSettings.skewEnd??28)*Math.PI/180, rise=Number(fxSettings.rise??26), scaleDrift=Number(fxSettings.scaleDrift??0.18), spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round"; context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width), total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const t=chars.length===1?0:i/(chars.length-1); const x=cursor+widths[i]/2; const y=(t-0.5)*-rise; const skew=skewStart + (skewEnd-skewStart)*t; const scale=1 + (t-0.5)*scaleDrift;
    context.save(); context.translate(x,y); context.scale(scale,scale); context.transform(1,0,Math.tan(skew),1,0,0); if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0); if(!layer.fillTransparent) context.fillText(chars[i],0,0); context.restore();
    cursor+=widths[i]+spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const rise=Math.abs(Number(fxSettings.rise??26)); return {...baseMetrics, width: baseMetrics.width+90, height: baseMetrics.height+rise+60}; }
