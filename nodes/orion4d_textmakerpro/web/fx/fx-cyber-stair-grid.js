export const info = {
  id: "cyber_stair_grid",
  name: "Cyber Stair Grid / Grille escalier",
  description: "Fait monter les lettres par paliers nets, avec des sauts typés HUD, tactiques ou plan de grille futuriste.",
};

export const configSchema = [
  { name: "stepY", label: "Pas vertical", type: "number", default: 16, min: -80, max: 80, step: 1 },
  { name: "block", label: "Taille des blocs", type: "number", default: 2, min: 1, max: 8, step: 1 },
  { name: "stepX", label: "Pas horizontal", type: "number", default: 10, min: -80, max: 100, step: 1 },
  { name: "tilt", label: "Tilt (°)", type: "number", default: 6, min: -45, max: 45, step: 1 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const stepY=Number(fxSettings.stepY??16), block=Math.max(1,Math.round(Number(fxSettings.block??2))), stepX=Number(fxSettings.stepX??10), tilt=Number(fxSettings.tilt??6)*Math.PI/180, spacing=Number(layer.letterSpacing||0);

  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";

  const widths=chars.map(ch=>context.measureText(ch).width); const total=widths.reduce((s,w)=>s+w,0)+Math.max(0,chars.length-1)*(spacing+stepX); let cursor=-total/2;

  for(let i=0;i<chars.length;i++){
    const band=Math.floor(i/block);
    const x=cursor+widths[i]/2+i*stepX;
    const y=(band - (Math.floor((chars.length-1)/block)/2))*-stepY;
    context.save(); context.translate(x,y); context.rotate(band%2===0 ? tilt : -tilt);
    if(Number(layer.strokeWidth||0)>0) context.strokeText(chars[i],0,0);
    if(!layer.fillTransparent) context.fillText(chars[i],0,0);
    context.restore();
    cursor += widths[i] + spacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){
  const stepY=Math.abs(Number(fxSettings.stepY??16));
  const stepX=Math.abs(Number(fxSettings.stepX??10));
  const count=Math.max(1,String(layer.text||"").length);
  return {...baseMetrics, width: baseMetrics.width + stepX*count + 70, height: baseMetrics.height + stepY*count/2 + 60};
}
