export const info = {
  id: "shield_title",
  name: "Shield Title / Écusson",
  description: "Crée un titre d'écusson : large au centre, légèrement relevé et resserré aux extrémités.",
};

export const configSchema = [
  { name: "arch", label: "Arche", type: "number", default: 26, min: -120, max: 120, step: 1 },
  { name: "edgeCompress", label: "Compression bords", type: "number", default: 0.2, min: 0, max: 0.8, step: 0.01 },
  { name: "centerScale", label: "Boost centre", type: "number", default: 0.18, min: 0, max: 0.8, step: 0.01 },
  { name: "tilt", label: "Tilt bords (°)", type: "number", default: 8, min: 0, max: 45, step: 1 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function draw(ctx, layer, ch, x, y, rot, s){ctx.save();ctx.translate(x,y);if(rot)ctx.rotate(rot);ctx.scale(s,s);if(Number(layer.strokeWidth||0)>0)ctx.strokeText(ch,0,0);if(!layer.fillTransparent)ctx.fillText(ch,0,0);ctx.restore();}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return; const arch=Number(fxSettings.arch??26), edgeCompress=Number(fxSettings.edgeCompress??0.2), centerScale=Number(fxSettings.centerScale??0.18), tilt=Number(fxSettings.tilt??8)*Math.PI/180, spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round"; context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width); const total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const x=cursor+widths[i]/2; const t=total===0?0:x/(total/2||1); const y=-arch*(1-t*t); const influence=1-Math.abs(t); const s=1+influence*centerScale-Math.abs(t)*edgeCompress; const rot=-t*tilt;
    draw(context,layer,chars[i],x,y,rot,Math.max(0.1,s)); cursor+=widths[i]+spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const a=Math.abs(Number(fxSettings.arch??26)); return {...baseMetrics, width: baseMetrics.width+60, height: baseMetrics.height+a*2+60}; }
