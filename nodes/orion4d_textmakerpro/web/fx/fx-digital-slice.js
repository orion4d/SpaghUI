export const info = {
  id: "digital_slice",
  name: "Digital Slice / Tranches",
  description: "Découpe visuellement le mot en bandes décalées, pour un rendu numérique, terminal ou cyber glitch structuré.",
};

export const configSchema = [
  { name: "bands", label: "Nombre de bandes", type: "number", default: 5, min: 2, max: 16, step: 1 },
  { name: "offset", label: "Décalage max (px)", type: "number", default: 18, min: 0, max: 150, step: 1 },
  { name: "stagger", label: "Décalage progressif", type: "number", default: 0.45, min: 0, max: 2, step: 0.01 },
  { name: "alternate", label: "Alterner les sens", type: "checkbox", default: true },
];

function fontOf(layer){const s=layer.fontStyle||"normal";const w=layer.fontWeight||"700";const z=Math.max(1,Number(layer.fontSize||96));const f=String(layer.fontFamily||"Arial").replace(/"/g,"");return `${s} ${w} ${z}px "${f}"`;}
function linesOf(layer){return String(layer.text||"").split(/\r?\n/);}
function metricsOf(layer, api){const fs=Math.max(1,Number(layer.fontSize||96));const lh=Math.max(0.2,Number(layer.lineHeight||1.15));return api.metrics || {width: fs * Math.max(1, String(layer.text||"").length) * 0.6, height: fs*lh*Math.max(1, linesOf(layer).length), lineHeightPx: fs*lh};}
function drawFull(ctx, layer, metrics){const lines=linesOf(layer);const fs=Math.max(1,Number(layer.fontSize||96));const lh=metrics.lineHeightPx || fs*Math.max(0.2,Number(layer.lineHeight||1.15));const top=-metrics.height/2;const x=(layer.align==="left"?-metrics.width/2:layer.align==="right"?metrics.width/2:0);for(let i=0;i<lines.length;i++){const y=top+i*lh+fs*0.82;if(Number(layer.strokeWidth||0)>0) ctx.strokeText(lines[i],x,y);if(!layer.fillTransparent) ctx.fillText(lines[i],x,y);}}

export function apply(context, layer, fxSettings={}, api={}){
  const metrics=metricsOf(layer, api);
  const bands=Math.max(2,Math.round(Number(fxSettings.bands??5)));
  const offset=Number(fxSettings.offset??18);
  const stagger=Number(fxSettings.stagger??0.45);
  const alternate=Boolean(fxSettings.alternate??true);

  context.save();
  context.font=fontOf(layer); context.textAlign=layer.align||"center"; context.textBaseline="alphabetic"; context.lineJoin="round"; context.lineCap="round";
  context.strokeStyle=layer.strokeColor||"#000"; context.lineWidth=Number(layer.strokeWidth||0); context.fillStyle=layer.color||"#fff";

  const bandH = metrics.height / bands;
  for(let i=0;i<bands;i++){
    const dir = alternate ? (i%2===0 ? -1 : 1) : 1;
    const strength = ((i/(bands-1)) - 0.5) * 2;
    const dx = dir * offset * (0.35 + Math.abs(strength) * stagger);
    const y0 = -metrics.height/2 + i*bandH;

    context.save();
    context.beginPath();
    context.rect(-metrics.width - offset*4, y0, metrics.width*2 + offset*8, bandH + 2);
    context.clip();
    context.translate(dx, 0);
    drawFull(context, layer, metrics);
    context.restore();
  }

  context.restore();
}

export function measure(layer, baseMetrics, fxSettings={}){
  const pad = Math.abs(Number(fxSettings.offset??18)) + 24;
  return {...baseMetrics, width: baseMetrics.width + pad*2, height: baseMetrics.height + 20};
}
