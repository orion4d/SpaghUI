export const info = {
  id: "tunnel_perspective",
  name: "Tunnel Perspective / Tunnel",
  description: "Projette les lettres dans une fuite centrale ou latérale avec réduction progressive de taille.",
};

export const configSchema = [
  { name: "direction", label: "Direction", type: "select", default: "center", options:[{value:"center",label:"Vers le centre"},{value:"left",label:"Vers la gauche"},{value:"right",label:"Vers la droite"}] },
  { name: "minScale", label: "Échelle mini", type: "number", default: 0.3, min: 0.05, max: 1, step: 0.01 },
  { name: "curve", label: "Courbure", type: "number", default: 20, min: -120, max: 120, step: 1 },
  { name: "spacingTight", label: "Compression", type: "number", default: 0.55, min: 0.1, max: 1.5, step: 0.01 },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function draw(ctx, layer, ch, x, y, scale){ctx.save();ctx.translate(x,y);ctx.scale(scale,scale);if(Number(layer.strokeWidth||0)>0)ctx.strokeText(ch,0,0);if(!layer.fillTransparent)ctx.fillText(ch,0,0);ctx.restore();}

export function apply(context, layer, fxSettings={}){
  const chars=[...String(layer.text||"")]; if(!chars.length) return;
  const direction=fxSettings.direction||"center", minScale=Math.max(0.05,Number(fxSettings.minScale??0.3)), curve=Number(fxSettings.curve??20), spacingTight=Number(fxSettings.spacingTight??0.55), spacing=Number(layer.letterSpacing||0);
  context.save(); context.font=fontOf(layer); context.textAlign="center"; context.textBaseline="middle"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";
  const widths=chars.map(ch=>context.measureText(ch).width); const n=chars.length;
  const scales=chars.map((_,i)=>{const t=n===1?0:i/(n-1); if(direction==="center"){const d=Math.abs(t-0.5)*2; return minScale+(1-d)*(1-minScale);} if(direction==="left"){return minScale+t*(1-minScale);} return 1-t*(1-minScale);} );
  const eWidths=widths.map((w,i)=>w*scales[i]); const effSpacing=Math.max(0,spacing)*spacingTight; const total=eWidths.reduce((s,w)=>s+w,0)+Math.max(0,n-1)*effSpacing; let cursor=-total/2;
  for(let i=0;i<n;i++){
    const x=cursor+eWidths[i]/2; const t=n===1?0:i/(n-1); const centered=(t-0.5)*2; const y=-curve*(1-centered*centered);
    draw(context,layer,chars[i],x,y,scales[i]); cursor+=eWidths[i]+effSpacing;
  }
  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){ const curve=Math.abs(Number(fxSettings.curve??20)); return {...baseMetrics, width: baseMetrics.width+100, height: baseMetrics.height+curve*2+50}; }
