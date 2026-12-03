export const info = {
  id: "plate_engraving",
  name: "Plate Engraving / Plaque",
  description: "Aligne le texte comme sur une plaque gravée ou un cartouche : légère perspective, compression et relevé central.",
};

export const configSchema = [
  { name: "perspective", label: "Perspective", type: "number", default: 0.18, min: 0, max: 0.8, step: 0.01 },
  { name: "arch", label: "Arche", type: "number", default: 10, min: -60, max: 60, step: 1 },
  { name: "tightness", label: "Compression", type: "number", default: 0.9, min: 0.3, max: 1.6, step: 0.01 },
  { name: "tilt", label: "Tilt doux (°)", type: "number", default: 5, min: 0, max: 35, step: 1 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function draw(ctx, layer, ch, x, y, rot, sx){ctx.save();ctx.translate(x,y);if(rot)ctx.rotate(rot);ctx.scale(sx,1);if(Number(layer.strokeWidth||0)>0)ctx.strokeText(ch,0,0);if(!layer.fillTransparent)ctx.fillText(ch,0,0);ctx.restore();}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return; const perspective=Number(fxSettings.perspective??0.18), arch=Number(fxSettings.arch??10), tightness=Number(fxSettings.tightness??0.9), tilt=Number(fxSettings.tilt??5)*Math.PI/180, spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round"; context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width*tightness); const total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing*tightness; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const x=cursor+widths[i]/2; const t=total===0?0:x/(total/2||1); const y=-arch*(1-t*t); const sx=1-Math.abs(t)*perspective; const rot=-t*tilt;
    draw(context,layer,chars[i],x,y,rot,Math.max(0.1,sx)); cursor+=widths[i]+spacing*tightness;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const a=Math.abs(Number(fxSettings.arch??10)); return {...baseMetrics, width: baseMetrics.width+70, height: baseMetrics.height+a*2+50}; }
