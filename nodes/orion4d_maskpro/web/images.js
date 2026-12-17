// Shared by the node thumbnail and the full-resolution editor.
export async function loadImage(url) {
  if (!url) return null;
  const image = new Image();
  image.src = url;
  try { await image.decode(); }
  catch { throw new Error("Cannot load the MaskPro image or mask. Run the node again or restore the project."); }
  return image;
}

export async function loadInputs(session) {
  const [image, mask] = await Promise.all([loadImage(session.image), loadImage(session.mask)]);
  const width = image?.naturalWidth || mask?.naturalWidth || 512;
  const height = image?.naturalHeight || mask?.naturalHeight || 512;
  if (width * height > 40000000) throw new Error("MaskPro supports up to 40 megapixels.");
  return { image, mask, width, height };
}

export function paintBuffer(mask, saved, width, height, scale = 1) {
  const w = Math.max(1, Math.round(width * scale)), h = Math.max(1, Math.round(height * scale));
  const paint = new Uint8ClampedArray(w * h);
  if (!mask) return paint;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = saved ? "black" : "white";
  ctx.fillRect(0, 0, w, h);
  ctx.scale(w / width, h / height);
  ctx.drawImage(mask, Math.trunc((width - mask.width) / 2), Math.trunc((height - mask.height) / 2));
  const pixels = ctx.getImageData(0, 0, w, h).data;
  for (let i = 0; i < paint.length; i++) paint[i] = saved ? pixels[i * 4] : 255 - pixels[i * 4];
  return paint;
}
