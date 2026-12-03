export const info = {
  id: "zigzag_shear",
  name: "Zigzag Shear / Cassure",
  description: "Place les lettres en zigzag avec une légère inclinaison alternée pour un effet découpé ou punk.",
};

export const configSchema = [
  { name: "stepY", label: "Pas vertical", type: "number", default: 30, min: 0, max: 200, step: 1 },
  { name: "angle", label: "Inclinaison (°)", type: "number", default: 16, min: 0, max: 80, step: 1 },
  { name: "stepX", label: "Décalage horizontal", type: "number", default: 4, min: -40, max: 80, step: 1 },
  { name: "pattern", label: "Motif", type: "select", default: "alternate", options:[{value:"alternate",label:"Alterné"},{value:"double",label:"2 par 2"}] },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function draw(ctx, layer, ch, x, y, rot, skewX){ctx.save();ctx.translate(x,y);if(rot)ctx.rotate(rot);if(skewX)ctx.transform(1,0,Math.tan(skewX),1,0,0);if(Number(layer.strokeWidth||0)>0)ctx.strokeText(ch,0,0);if(!layer.fillTransparent)ctx.fillText(ch,0,0);ctx.restore();}

export function apply(context, layer, fxSettings={}) {
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const stepY=Number(fxSettings.stepY??30), angle=Number(fxSettings.angle??16)*Math.PI/180, stepX=Number(fxSettings.stepX??4), pattern=fxSettings.pattern||"alternate";
  const spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width), total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*(spacing+stepX); let cursor=-total/2;
  for(let i=0;i<chars.length;i++){
    const group = pattern==="double" ? (Math.floor(i/2)%2===0 ? -1:1) : (i%2===0?-1:1);
    const x=cursor+widths[i]/2+i*stepX; const y=group*stepY*0.5; const rot=group*angle; const skew=group*angle*0.4;
    draw(context,layer,chars[i],x,y,rot,skew); cursor+=widths[i]+spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const s=Math.abs(Number(fxSettings.stepY??30)); return {...baseMetrics, width: baseMetrics.width+80, height: baseMetrics.height+s*2+50}; }
