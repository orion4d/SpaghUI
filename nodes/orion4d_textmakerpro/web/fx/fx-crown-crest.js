export const info = {
  id: "crown_crest",
  name: "Crown Crest / Couronne",
  description: "Monte les lettres latérales et accentue le centre pour donner une allure héraldique ou premium.",
};

export const configSchema = [
  { name: "liftEdges", label: "Relever les bords", type: "number", default: 38, min: 0, max: 200, step: 1 },
  { name: "centerDrop", label: "Enfoncer le centre", type: "number", default: 8, min: -120, max: 120, step: 1 },
  { name: "edgeScale", label: "Échelle bords", type: "number", default: 0.88, min: 0.2, max: 1.5, step: 0.01 },
  { name: "centerScale", label: "Échelle centre", type: "number", default: 1.08, min: 0.2, max: 1.8, step: 0.01 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function draw(ctx, layer, ch, x, y, s){ctx.save();ctx.translate(x,y);ctx.scale(s,s);if(Number(layer.strokeWidth||0)>0)ctx.strokeText(ch,0,0);if(!layer.fillTransparent)ctx.fillText(ch,0,0);ctx.restore();}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return; const liftEdges=Number(fxSettings.liftEdges??38), centerDrop=Number(fxSettings.centerDrop??8), edgeScale=Number(fxSettings.edgeScale??0.88), centerScale=Number(fxSettings.centerScale??1.08), spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round"; context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width); const total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const x=cursor+widths[i]/2; const t=Math.abs(total===0?0:x/(total/2||1)); const y=-(1-t)*centerDrop - t*liftEdges; const s=centerScale*(1-t)+edgeScale*t;
    draw(context,layer,chars[i],x,y,Math.max(0.1,s)); cursor+=widths[i]+spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const a=Math.abs(Number(fxSettings.liftEdges??38))+Math.abs(Number(fxSettings.centerDrop??8)); return {...baseMetrics, width: baseMetrics.width+60, height: baseMetrics.height+a+70}; }
