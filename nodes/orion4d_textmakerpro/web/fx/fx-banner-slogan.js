export const info = {
  id: "banner_slogan",
  name: "Banner Slogan / Bannière",
  description: "Effet de slogan de bannière : texte légèrement ondulé, extrémités inclinées, centre plus stable.",
};

export const configSchema = [
  { name: "wave", label: "Vague", type: "number", default: 12, min: 0, max: 80, step: 1 },
  { name: "edgeTilt", label: "Tilt extrémités (°)", type: "number", default: 14, min: 0, max: 60, step: 1 },
  { name: "spread", label: "Étirement", type: "number", default: 1, min: 0.5, max: 2, step: 0.05 },
  { name: "arch", label: "Arche secondaire", type: "number", default: 8, min: -60, max: 60, step: 1 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function draw(ctx, layer, ch, x, y, rot){ctx.save();ctx.translate(x,y);if(rot)ctx.rotate(rot);if(Number(layer.strokeWidth||0)>0)ctx.strokeText(ch,0,0);if(!layer.fillTransparent)ctx.fillText(ch,0,0);ctx.restore();}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return; const wave=Number(fxSettings.wave??12), edgeTilt=Number(fxSettings.edgeTilt??14)*Math.PI/180, spread=Number(fxSettings.spread??1), arch=Number(fxSettings.arch??8), spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round"; context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width); const total=(widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing)*spread; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const w=widths[i]; const x=cursor+w/2; const t=total===0?0:x/(total/2||1); const y=Math.sin(t*Math.PI)*wave - arch*(1-t*t); const rot=t*edgeTilt;
    draw(context,layer,chars[i],x,y,rot); cursor+=w+spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const a=Math.abs(Number(fxSettings.wave??12))+Math.abs(Number(fxSettings.arch??8)); return {...baseMetrics, width: baseMetrics.width+60, height: baseMetrics.height+a*2+50}; }
