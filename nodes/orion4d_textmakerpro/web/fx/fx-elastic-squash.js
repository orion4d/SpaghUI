export const info = {
  id: "elastic_squash",
  name: "Elastic Squash / Élastique",
  description: "Donne une tension élastique au mot avec lettres écrasées ou étirées selon leur position.",
};

export const configSchema = [
  { name: "stretch", label: "Stretch", type: "number", default: 0.35, min: -0.8, max: 1.5, step: 0.01 },
  { name: "centerLift", label: "Relief centre", type: "number", default: 16, min: -120, max: 120, step: 1 },
  { name: "rotation", label: "Rotation douce (°)", type: "number", default: 8, min: 0, max: 60, step: 1 },
  { name: "bias", label: "Bias", type: "number", default: 0, min: -1, max: 1, step: 0.01 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function draw(ctx, layer, ch, x, y, rot, sx, sy){ctx.save();ctx.translate(x,y);if(rot)ctx.rotate(rot);ctx.scale(sx,sy);if(Number(layer.strokeWidth||0)>0)ctx.strokeText(ch,0,0);if(!layer.fillTransparent)ctx.fillText(ch,0,0);ctx.restore();}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const stretch=Number(fxSettings.stretch??0.35), centerLift=Number(fxSettings.centerLift??16), rotation=Number(fxSettings.rotation??8)*Math.PI/180, bias=Number(fxSettings.bias??0), spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width), total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const x=cursor+widths[i]/2; const t=(total===0?0:x/(total/2||1))+bias; const influence=Math.max(-1,Math.min(1,1-Math.abs(t))); const sx=Math.max(0.08,1+stretch*influence); const sy=Math.max(0.08,1-stretch*influence*0.75); const y=-centerLift*influence; const rot=-t*rotation;
    draw(context,layer,chars[i],x,y,rot,sx,sy); cursor+=widths[i]+spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const s=Math.abs(Number(fxSettings.stretch??0.35))*120 + Math.abs(Number(fxSettings.centerLift??16)); return {...baseMetrics, width: baseMetrics.width+s+50, height: baseMetrics.height+s+50}; }
