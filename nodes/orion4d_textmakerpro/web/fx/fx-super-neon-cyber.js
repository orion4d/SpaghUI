export const info = {
  id: "super_neon_cyber",
  name: "SUPER Neon Cyber",
  description: "Néon + gradient cyber + glow multicouche + léger RGB split + scanlines. Un seul FX autonome, sans pile.",
};

export const configSchema = [
  { name: "neonColor", label: "Couleur néon", type: "color", default: "#00f3ff" },
  { name: "coreColor", label: "Couleur cœur", type: "color", default: "#ffffff" },
  { name: "accentColor", label: "Accent RGB", type: "color", default: "#ff2bd6" },
  { name: "glow", label: "Glow", type: "number", default: 28, min: 0, max: 180, step: 1 },
  { name: "tubeWidth", label: "Tube / stroke", type: "number", default: 3, min: 0, max: 30, step: 0.5 },
  { name: "rgbOffset", label: "RGB offset", type: "number", default: 4, min: 0, max: 40, step: 1 },
  { name: "scanlines", label: "Scanlines", type: "checkbox", default: true },
];

function fontOf(layer){const style=layer.fontStyle||"normal";const weight=layer.fontWeight||"800";const size=Math.max(1,Number(layer.fontSize||96));const family=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${style} ${weight} ${size}px "${family}"`;}
function linesOf(layer){return String(layer.text||"").split(/\r?\n/);}
function drawLS(ctx,text,x,y,spacing,mode="fill"){if(!spacing){mode==="stroke"?ctx.strokeText(text,x,y):ctx.fillText(text,x,y);return;}const chars=[...String(text||"")];const align=ctx.textAlign;const widths=chars.map(ch=>ctx.measureText(ch).width);const total=widths.reduce((a,b)=>a+b,0)+Math.max(0,chars.length-1)*spacing;let cursor=x;if(align==="center")cursor=x-total/2;else if(align==="right")cursor=x-total;ctx.textAlign="left";for(let i=0;i<chars.length;i++){mode==="stroke"?ctx.strokeText(chars[i],cursor,y):ctx.fillText(chars[i],cursor,y);cursor+=widths[i]+spacing;}ctx.textAlign=align;}
function drawBlock(ctx,layer,metrics,mode="fill"){const lines=linesOf(layer);const fs=Number(layer.fontSize||96);const lh=metrics.lineHeightPx||fs*Number(layer.lineHeight||1.15);const top=-metrics.height/2;const x=layer.align==="left"?-metrics.width/2:layer.align==="right"?metrics.width/2:0;for(let i=0;i<lines.length;i++)drawLS(ctx,lines[i],x,top+i*lh+fs,Number(layer.letterSpacing||0),mode);}
function grad(ctx,metrics,a,b,c){const g=ctx.createLinearGradient(0,-metrics.height/2,0,metrics.height/2);g.addColorStop(0,a);g.addColorStop(.5,b);g.addColorStop(1,c);return g;}

export function apply(context, layer, fxSettings={}, api={}){
  const metrics=api.metrics||{width:500,height:Number(layer.fontSize||96),lineHeightPx:Number(layer.fontSize||96)*1.15};
  const glow=Math.max(0,Number(fxSettings.glow??28));
  const tube=Math.max(0,Number(fxSettings.tubeWidth??3));
  const rgb=Math.max(0,Number(fxSettings.rgbOffset??4));
  context.save();
  context.font=fontOf(layer);context.textAlign=layer.align||"center";context.textBaseline="alphabetic";context.lineJoin="round";context.lineCap="round";context.miterLimit=2;

  if(rgb>0){
    context.save(); context.globalAlpha=.55; context.fillStyle=fxSettings.accentColor||"#ff2bd6"; context.translate(-rgb,0); drawBlock(context,layer,metrics,"fill"); context.restore();
    context.save(); context.globalAlpha=.55; context.fillStyle=fxSettings.neonColor||"#00f3ff"; context.translate(rgb,0); drawBlock(context,layer,metrics,"fill"); context.restore();
  }

  for(const pass of [{m:2.2,a:.28},{m:1.1,a:.45},{m:.38,a:.7}]){
    context.save(); context.globalAlpha=pass.a; context.strokeStyle=fxSettings.neonColor||"#00f3ff"; context.lineWidth=tube+glow*pass.m; try{context.filter=`blur(${Math.max(1,glow*pass.m*.45)}px)`;}catch{} drawBlock(context,layer,metrics,"stroke"); context.restore();
  }

  context.save(); context.strokeStyle=fxSettings.neonColor||"#00f3ff"; context.lineWidth=Math.max(1,tube+2); drawBlock(context,layer,metrics,"stroke"); context.restore();
  context.save(); context.fillStyle=grad(context,metrics,fxSettings.coreColor||"#ffffff",fxSettings.neonColor||"#00f3ff",fxSettings.accentColor||"#ff2bd6"); drawBlock(context,layer,metrics,"fill"); context.restore();

  if(Boolean(fxSettings.scanlines??true)){
    context.save(); context.globalAlpha=.18; context.strokeStyle="#ffffff"; context.lineWidth=1; for(let y=-metrics.height/2;y<=metrics.height/2;y+=8){context.beginPath();context.moveTo(-metrics.width/2-20,y);context.lineTo(metrics.width/2+20,y);context.stroke();} context.restore();
  }
  context.restore();
}

export function measure(layer,baseMetrics,fxSettings={}){const g=Math.max(0,Number(fxSettings.glow??28));const r=Math.max(0,Number(fxSettings.rgbOffset??4));const pad=g*4+r+40;return {...baseMetrics,width:baseMetrics.width+pad*2,height:baseMetrics.height+pad*2};}
