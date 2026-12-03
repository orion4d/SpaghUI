export const info = {
  id: "cartoon_bounce",
  name: "Cartoon Bounce / Rebond",
  description: "Fait rebondir les lettres avec une alternance souple, idéale pour des titres cartoon ou fun.",
};

export const configSchema = [
  { name: "amplitude", label: "Amplitude", type: "number", default: 34, min: 0, max: 220, step: 1 },
  { name: "frequency", label: "Fréquence", type: "number", default: 1.1, min: 0.1, max: 6, step: 0.1 },
  { name: "rotation", label: "Rotation max (°)", type: "number", default: 10, min: 0, max: 90, step: 1 },
  { name: "squash", label: "Squash / stretch", type: "number", default: 0.18, min: 0, max: 0.8, step: 0.01 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function draw(ctx, layer, ch, x, y, rot, sx, sy){ctx.save();ctx.translate(x,y);if(rot)ctx.rotate(rot);ctx.scale(sx,sy);if(Number(layer.strokeWidth||0)>0)ctx.strokeText(ch,0,0);if(!layer.fillTransparent)ctx.fillText(ch,0,0);ctx.restore();}

export function apply(context, layer, fxSettings={}) {
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const amplitude=Number(fxSettings.amplitude??34);
  const frequency=Number(fxSettings.frequency??1.1);
  const rotation=Number(fxSettings.rotation??10)*Math.PI/180;
  const squash=Number(fxSettings.squash??0.18);
  const spacing=Number(layer.letterSpacing||0);
  context.save();
  context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#ffffff";
  const widths=chars.map(ch=>context.measureText(ch).width); const total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const w=widths[i]; const x=cursor+w/2; const t=(chars.length===1?0:i/(chars.length-1))*Math.PI*2*frequency; const y=-Math.abs(Math.sin(t))*amplitude;
    const k=Math.abs(Math.sin(t)); const sx=1+squash*k; const sy=1-squash*k*0.8; const rot=(Math.sin(t)*rotation);
    draw(context,layer,chars[i],x,y,rot,sx,sy); cursor+=w+spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){
  const amp=Math.abs(Number(fxSettings.amplitude??34));
  return {...baseMetrics, width: baseMetrics.width+40, height: baseMetrics.height+amp*2+50};
}
