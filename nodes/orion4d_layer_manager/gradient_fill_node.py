import json
import math
from pathlib import Path

import numpy as np
import torch

try:
    from node_extensions import web
    from .api import ROUTES
except Exception:  # pragma: no cover
    web = None
    PromptServer = None


ROOT_DIR = Path(__file__).resolve().parent
PRESETS_DIR = ROOT_DIR / "presets_gradients"
PRESETS_DIR.mkdir(parents=True, exist_ok=True)

MAX_COLORS = 10
COLOR_COUNTS = tuple(str(count) for count in range(1, MAX_COLORS + 1))
COLOR_DEFAULTS = {f"color_{index}": "#FFFFFF" for index in range(1, MAX_COLORS + 1)}
OPACITY_DEFAULTS = {f"opacity_{index}": 1.0 for index in range(1, MAX_COLORS + 1)}

DEFAULT_SETTINGS = {
    "width": 1024,
    "height": 1024,
    "fill_mode": "solid",
    "color_count": "1",
    **COLOR_DEFAULTS,
    **OPACITY_DEFAULTS,
    "stop_positions_json": "[]",
    "invert": False,
    "angle": 0.0,
    "center_x": 0.5,
    "center_y": 0.5,
    "inner_border_px": 0,
    "border_color": "#FFFFFF",
    "border_opacity": 1.0,
}


def _safe_preset_name(value: str) -> str:
    value = str(value or "").strip()
    if not value:
        return ""
    forbidden = '<>:"/\\|?*'
    for ch in forbidden:
        value = value.replace(ch, "_")
    value = value.replace("..", "_")
    return value[:120].strip()


def _preset_path(name: str) -> Path:
    safe = _safe_preset_name(name)
    if not safe:
        raise ValueError("Preset name is empty")
    return PRESETS_DIR / f"{safe}.json"


def _normalize_hex(value, fallback="#FFFFFF"):
    value = str(value or "").strip()
    if not value.startswith("#"):
        value = "#" + value
    raw = value[1:]
    try:
        if len(raw) == 3:
            raw = "".join(ch * 2 for ch in raw)
        if len(raw) != 6:
            raise ValueError("invalid hex length")
        int(raw, 16)
        return f"#{raw.upper()}"
    except Exception:
        return fallback.upper()


def _hex_to_rgb01(value, fallback="#FFFFFF"):
    value = _normalize_hex(value, fallback)
    raw = value[1:]
    return np.array([
        int(raw[0:2], 16),
        int(raw[2:4], 16),
        int(raw[4:6], 16),
    ], dtype=np.float32) / 255.0


def _gradient_progress(mode, x, y, cx, cy, theta, max_x, max_y):
    vx, vy = math.cos(theta), math.sin(theta)
    dx, dy = x - cx, y - cy
    if mode == "linear":
        end_x, end_y = max_x * vx, max_y * vy
        minimum = min(0, end_x) + min(0, end_y)
        span = abs(end_x) + abs(end_y)
        return (x * vx + y * vy - minimum) / max(span, 1e-6)
    if mode == "reflected":
        extent = max(abs((ex - cx) * vx + (ey - cy) * vy)
                     for ex in (0, max_x) for ey in (0, max_y))
        return np.abs(dx * vx + dy * vy) / max(extent, 1e-6)
    if mode == "angular":
        return np.mod(np.arctan2(dy, dx) - theta, math.tau) / math.tau
    far_x, far_y = max(cx, 1 - cx), max(cy, 1 - cy)
    if mode == "diamond":
        return (np.abs(dx) + np.abs(dy)) / max(far_x + far_y, 1e-6)
    return np.sqrt(dx * dx + dy * dy) / max(math.hypot(far_x, far_y), 1e-6)


def _stop_positions(value, count):
    try:
        positions = json.loads(value)
    except (TypeError, ValueError):
        return []
    if not isinstance(positions, list) or len(positions) != max(2, count):
        return []
    if not all(type(position) in (int, float) and 0 <= position <= 1 for position in positions):
        return []
    return positions


def _interpolate_stops(target, t, rgb, alpha, positions):
    if positions.size:
        # The last stop at a shared position takes over at that coordinate.
        left = np.searchsorted(positions, t, side="right").astype(np.int32) - 1
        np.clip(left, 0, len(rgb) - 2, out=left)
        right = positions[left + 1]
        start = positions[left]
        span = right - start
        fraction = (t >= right).astype(np.float32)
        np.divide(t - start, span, out=fraction, where=span > 0)
        np.clip(fraction, 0, 1, out=fraction)
    else:
        scaled = t * (len(rgb) - 1)
        left = np.minimum(scaled.astype(np.int32), len(rgb) - 2)
        fraction = scaled - left.astype(np.float32)
    if target.shape[-1] == 3:
        for channel in range(3):
            values = rgb[:, channel]
            target[..., channel] = values[left] * (1 - fraction) + values[left + 1] * fraction
        return

    left_weight = alpha[left] * (1 - fraction)
    right_weight = alpha[left + 1] * fraction
    blended_alpha = left_weight + right_weight
    target[..., 3] = blended_alpha
    for channel in range(3):
        values = rgb[:, channel]
        output = target[..., channel]
        # Keep the stop color where alpha is zero and interpolate visible colors
        # in premultiplied alpha to avoid a tint from fully transparent stops.
        output[:] = values[left] * (1 - fraction) + values[left + 1] * fraction
        np.divide(values[left] * left_weight + values[left + 1] * right_weight,
                  blended_alpha, out=output, where=blended_alpha > 0)


def _composite_border(region, color, opacity):
    if region.shape[-1] == 3:
        region[:] = region * (1 - opacity) + color * opacity
        return
    base_alpha = region[..., 3:4] * (1 - opacity)
    result_alpha = base_alpha + opacity
    region[..., :3] = (region[..., :3] * base_alpha + color * opacity) / result_alpha
    region[..., 3:4] = result_alpha


class Orion4D_GradientFillV2:
    MODES = ["solid", "linear", "radial", "angular", "reflected", "diamond"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": DEFAULT_SETTINGS["width"], "min": 1, "max": 8192, "step": 1}),
                "height": ("INT", {"default": DEFAULT_SETTINGS["height"], "min": 1, "max": 8192, "step": 1}),
                "fill_mode": (cls.MODES, {"default": DEFAULT_SETTINGS["fill_mode"]}),
                "color_count": (COLOR_COUNTS, {"default": DEFAULT_SETTINGS["color_count"]}),
                **{key: ("STRING", {"default": value}) for key, value in COLOR_DEFAULTS.items()},
                **{key: ("FLOAT", {"default": value, "min": 0.0, "max": 1.0, "step": 0.01})
                   for key, value in OPACITY_DEFAULTS.items()},
                "stop_positions_json": ("STRING", {"default": DEFAULT_SETTINGS["stop_positions_json"]}),
                "invert": ("BOOLEAN", {"default": DEFAULT_SETTINGS["invert"]}),
                "angle": ("FLOAT", {"default": DEFAULT_SETTINGS["angle"], "min": 0.0, "max": 360.0, "step": 1.0}),
                "center_x": ("FLOAT", {"default": DEFAULT_SETTINGS["center_x"], "min": 0.0, "max": 1.0, "step": 0.01}),
                "center_y": ("FLOAT", {"default": DEFAULT_SETTINGS["center_y"], "min": 0.0, "max": 1.0, "step": 0.01}),
                "inner_border_px": ("INT", {"default": DEFAULT_SETTINGS["inner_border_px"], "min": 0, "max": 200, "step": 1}),
                "border_color": ("STRING", {"default": DEFAULT_SETTINGS["border_color"]}),
                "border_opacity": ("FLOAT", {"default": DEFAULT_SETTINGS["border_opacity"], "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "STRING")
    RETURN_NAMES = ("image", "full_mask", "border_mask", "settings_json")
    FUNCTION = "generate"
    CATEGORY = "Orion4D_Layer"

    def generate(
        self,
        width,
        height,
        fill_mode,
        color_count,
        color_1,
        color_2,
        color_3,
        color_4,
        invert,
        angle,
        center_x,
        center_y,
        inner_border_px,
        border_color,
        border_opacity,
        stop_positions_json=DEFAULT_SETTINGS["stop_positions_json"],
        **palette,
    ):
        w = max(1, int(width))
        h = max(1, int(height))
        mode = fill_mode if fill_mode in self.MODES else "linear"

        palette = {**COLOR_DEFAULTS, **OPACITY_DEFAULTS, **palette,
                   "color_1": color_1, "color_2": color_2, "color_3": color_3, "color_4": color_4}
        colors = {key: _normalize_hex(palette[key], default) for key, default in COLOR_DEFAULTS.items()}
        opacities = {key: float(np.clip(float(palette[key]), 0, 1)) for key in OPACITY_DEFAULTS}
        count = int(color_count) if str(color_count) in COLOR_COUNTS else 1
        positions = _stop_positions(stop_positions_json, count)
        border_color_hex = _normalize_hex(border_color, "#FFFFFF")
        border_rgb = _hex_to_rgb01(border_color_hex)

        cx = float(max(0.0, min(float(center_x), 1.0)))
        cy = float(max(0.0, min(float(center_y), 1.0)))
        theta = math.radians(float(angle) % 360.0)
        border = int(max(0, min(int(inner_border_px), 200)))
        opacity = float(max(0.0, min(float(border_opacity), 1.0)))
        inv = bool(invert)

        if mode == "solid":
            img = np.empty((h, w, 3), dtype=np.float32)
            img[:] = _hex_to_rgb01(colors["color_1"])
        else:
            rgb = np.stack([_hex_to_rgb01(colors[f"color_{index}"]) for index in range(1, count + 1)])
            alpha = np.array([opacities[f"opacity_{index}"] for index in range(1, count + 1)], dtype=np.float32)
            if count == 1:
                rgb = np.repeat(rgb, 2, axis=0)
                alpha = np.append(alpha, np.float32(0))
            offsets = np.asarray(positions, dtype=np.float32)
            if offsets.size:
                order = np.argsort(offsets, kind="stable")
                offsets, rgb, alpha = offsets[order], rgb[order], alpha[order]
            channels = 3 if np.all(alpha == 1) else 4
            img = np.empty((h, w, channels), dtype=np.float32)
            x = np.arange(w, dtype=np.float32)[None, :] / max(1, w - 1)
            y = np.arange(h, dtype=np.float32)[:, None] / max(1, h - 1)
            for top in range(0, h, 128):
                t = _gradient_progress(mode, x, y[top:top + 128], cx, cy, theta, x[0, -1], y[-1, 0])
                np.clip(t, 0, 1, out=t)
                if inv:
                    t = 1 - t
                _interpolate_stops(img[top:top + 128], t, rgb, alpha, offsets)

        border_mask = np.zeros((h, w), dtype=np.float32)
        if border > 0:
            left, right = min(border, w), max(min(border, w), w - border)
            top, bottom = min(border, h), max(min(border, h), h - border)
            strips = (np.s_[:top, :], np.s_[bottom:, :],
                      np.s_[top:bottom, :left], np.s_[top:bottom, right:])
            for strip in strips:
                border_mask[strip] = 1
                if opacity > 0:
                    _composite_border(img[strip], border_rgb, opacity)

        full_mask = img[..., 3].copy() if img.shape[-1] == 4 else np.ones((h, w), dtype=np.float32)
        image_tensor = torch.from_numpy(img).unsqueeze(0)
        full_mask_tensor = torch.from_numpy(full_mask).unsqueeze(0)
        border_mask_tensor = torch.from_numpy(border_mask).unsqueeze(0)

        settings = {
            "width": w,
            "height": h,
            "fill_mode": mode,
            "color_count": str(count),
            **colors,
            **opacities,
            "stop_positions_json": json.dumps(positions, separators=(",", ":")),
            "invert": inv,
            "angle": float(angle),
            "center_x": cx,
            "center_y": cy,
            "inner_border_px": border,
            "border_color": border_color_hex,
            "border_opacity": opacity,
        }

        return (
            image_tensor,
            full_mask_tensor,
            border_mask_tensor,
            json.dumps(settings, ensure_ascii=False),
        )


NODE_CLASS_MAPPINGS = {
    "Orion4D_GradientFillV2": Orion4D_GradientFillV2,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Orion4D_GradientFillV2": "🎨 Fill / Gradient Generator v2",
}


if True:
    @ROUTES.get("/orion4d/gradient_presets")
    async def orion4d_gradient_presets_list(request):
        presets = sorted(p.stem for p in PRESETS_DIR.glob("*.json"))
        return web.json_response({"presets": presets, "directory": str(PRESETS_DIR)})


    @ROUTES.get("/orion4d/gradient_presets/{name}")
    async def orion4d_gradient_presets_get(request):
        name = request.match_info.get("name", "")
        try:
            path = _preset_path(name)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=400)
        if not path.exists():
            return web.json_response({"error": "Preset not found"}, status=404)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            return web.json_response({"error": f"Invalid preset file: {e}"}, status=500)
        return web.json_response({"name": path.stem, "data": data})


    @ROUTES.post("/orion4d/gradient_presets/save")
    async def orion4d_gradient_presets_save(request):
        payload = await request.json()
        name = payload.get("name", "")
        data = payload.get("data", {})
        try:
            path = _preset_path(name)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=400)
        merged = dict(DEFAULT_SETTINGS)
        if isinstance(data, dict):
            merged.update(data)
        path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        return web.json_response({"ok": True, "name": path.stem})


    @ROUTES.post("/orion4d/gradient_presets/delete")
    async def orion4d_gradient_presets_delete(request):
        payload = await request.json()
        name = payload.get("name", "")
        try:
            path = _preset_path(name)
        except Exception as e:
            return web.json_response({"error": str(e)}, status=400)
        if path.exists():
            path.unlink()
        return web.json_response({"ok": True, "name": path.stem})
