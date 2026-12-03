// The same 8-bit RGB/channel LUTs used by metanode_color._curve_to_lut.
const channels = ["rgb", "r", "g", "b"];
export function normalizedCurves(raw) {
  const value = typeof raw === "string" ? JSON.parse(raw) : raw;
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid curve data.");
  return Object.fromEntries(channels.map(channel => {
    const source = value[channel] ?? [[0, 0], [1, 1]];
    if (!Array.isArray(source) || source.length < 2 || source.length > 256) throw new Error("Use 2 to 256 curve points.");
    const points = source.map(point => Array.isArray(point) ? [...point] : [point?.x, point?.y]);
    if (points.some(point => point.length !== 2 || point.some(number =>
      typeof number !== "number" || !Number.isFinite(number) || number < 0 || number > 1))) {
      throw new Error("Curve coordinates must be between 0 and 1.");
    }
    return [channel, points.sort((a, b) => a[0] - b[0] || a[1] - b[1])];
  }));
}
function roundEven(value) {
  const floor = Math.floor(value);
  return value - floor === .5 ? floor + floor % 2 : Math.round(value);
}
export function curveLut(points) {
  const lut = new Uint8Array(256);
  for (let i = 0; i < 256; i++) {
    const v = i / 255;
    let out;
    if (points.length === 2) {
      const [[x0, y0], [x1, y1]] = points;
      out = v < x0 ? y0 : v > x1 ? y1 : y0 + (v - x0) / (x1 - x0 || 1) * (y1 - y0);
    } else {
      for (let j = 0; j < points.length - 1; j++) {
        const p1 = points[j], p2 = points[j + 1];
        if (p1[0] <= v && v <= p2[0]) {
          const p0 = points[Math.max(0, j - 1)], p3 = points[Math.min(points.length - 1, j + 2)];
          const t = p2[0] !== p1[0] ? (v - p1[0]) / (p2[0] - p1[0]) : 0;
          const t2 = t * t, t3 = t * t * t;
          out = .5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
            (2*p0[1] - 5*p1[1] + 4*p2[1] - p3[1]) * t2 +
            (-p0[1] + 3*p1[1] - 3*p2[1] + p3[1]) * t3);
          break;
        }
      }
      if (out === undefined) out = v <= points[0][0] ? points[0][1] : points.at(-1)[1];
    }
    lut[i] = roundEven(Math.max(0, Math.min(255, out * 255)));
  }
  return lut;
}
export function applyCurves(input, raw, output = new Uint8ClampedArray(input.length)) {
  const curves = normalizedCurves(raw);
  const tables = Object.fromEntries(channels.map(key => [key, curveLut(curves[key])]));
  for (let i = 0; i < input.length; i += 4) {
    output[i] = tables.rgb[tables.r[input[i]]];
    output[i+1] = tables.rgb[tables.g[input[i+1]]];
    output[i+2] = tables.rgb[tables.b[input[i+2]]];
    output[i+3] = input[i+3];
  }
  return output;
}
