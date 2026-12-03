export const info = {
  id: "ribbon_sweep",
  name: "Ribbon Sweep / Ruban",
  description: "Crée un mouvement de ruban fluide avec courbe, rotation et légère variation d'échelle des lettres.",
};

export const configSchema = [
  { name: "sweep", label: "Balayage", type: "number", default: 42, min: -200, max: 200, step: 1 },
  { name: "twist", label: "Twist", type: "number", default: 22, min: -90, max: 90, step: 1 },
  { name: "taper", label: "Taper", type: "number", default: 0.22, min: 0, max: 0.9, step: 0.01 },
  { name: "arch", label: "Arche secondaire", type: "number", default: 18, min: -120, max: 120, step: 1 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function draw(ctx, layer, ch, x, y, rot, sx, sy){ctx.save();ctx.translate(x,y);if(rot)ctx.rotate(rot);ctx.scale(sx,sy);if(Number(layer.strokeWidth||0)>0)ctx.strokeText(ch,0,0);if(!layer.fillTransparent)ctx.fillText(ch,0,0);ctx.restore();}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const sweep=Number(fxSettings.sweep??42), twist=Number(fxSettings.twist??22)*Math.PI/180, taper=Number(fxSettings.taper??0.22), arch=Number(fxSettings.arch??18), spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width), total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*spacing; let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const w=widths[i], x=cursor+w/2; const t=(total===0?0:x/(total/2||1)); const y=sweep*t + (-arch*(1-t*t)); const rot=t*twist; const sx=1-Math.abs(t)*taper; const sy=1+Math.abs(t)*taper*0.7;
    draw(context,layer,chars[i],x,y,rot,sx,sy); cursor+=w+spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const a=Math.abs(Number(fxSettings.sweep??42))+Math.abs(Number(fxSettings.arch??18)); return {...baseMetrics, width: baseMetrics.width+60, height: baseMetrics.height+a*2+60}; }
