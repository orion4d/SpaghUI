"""Native multi-scale intermediate flow inference for Practical-RIFE 4.25 / 4.26.

Model family: https://github.com/hzwer/Practical-RIFE
Tensor layout: https://huggingface.co/Comfy-Org/Frame-Interpolation
The runtime only reads local SafeTensors. No external node or training code is loaded.
"""

import math

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .weights import supported


def _read(path, device, dtype):
    from safetensors import safe_open, SafetensorError

    try:
        with safe_open(str(path), framework="pt", device="cpu") as src:
            if not supported(src):
                raise ValueError
            result = {}
            for k in src.keys():
                x = src.get_tensor(k)
                if not x.is_floating_point():
                    raise ValueError
                result[k] = x.to(device=device, dtype=dtype)
            return result
    except (SafetensorError, KeyError, IndexError, ValueError) as err:
        raise ValueError("Invalid RIFE weights. Select a 4.25 or 4.26 model from Model Manager.") from err


def _resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _act(x):
    return F.leaky_relu(x, negative_slope=0.2, inplace=True)


class Warp:
    """Pixel displacements in FP32, even with half-precision convolutions."""
    def __init__(self, h, w, device):
        ys = torch.linspace(-1, 1, h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1, 1, w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.base = torch.stack((xx, yy), -1)[None]
        self.unit = torch.tensor([2 / (w - 1), 2 / (h - 1)], device=device, dtype=torch.float32)

    def __call__(self, pixels, motion):
        coords = self.base + motion.permute(0, 2, 3, 1).float() * self.unit
        return F.grid_sample(pixels.float(), coords, mode="bilinear",
                             padding_mode="border", align_corners=True).to(pixels.dtype)


def _batch_limit(requested, free, original, canvas, heavy):
    """Conservative workspace allowance. Keep room for the display and cuDNN."""
    limit = 8 if requested == "auto" else int(requested)
    budget = min(free * 3 // 4, free - 1024**3)
    # Float32 output warps, padded flow stages, encoded inputs and temporary tensors.
    per_frame = math.prod(original) * 128 + math.prod(canvas) * (960 if heavy else 640) + 64 * 2**20
    return max(1, min(limit, budget // per_frame))


class _Download:
    """Keep the async copy alive until this batch reaches the front of the output queue."""
    def __init__(self, result):
        good = torch.isfinite(result).all()
        pixels = result.mul_(255).round_().clamp_(0, 255).byte().contiguous()
        self.ready = None
        if pixels.is_cuda:
            self.pixels = torch.empty_like(pixels, device="cpu", pin_memory=True)
            self.good = torch.empty_like(good, device="cpu", pin_memory=True)
            self.pixels.copy_(pixels, non_blocking=True)
            self.good.copy_(good, non_blocking=True)
            self.ready = torch.cuda.Event()
            self.ready.record()
        else:
            self.pixels, self.good = pixels, good

    def wait(self):
        if self.ready is not None:
            self.ready.synchronize()
        if not self.good:
            raise ValueError("Non-finite RIFE output. Try CPU or a lower motion resolution.")
        return self.pixels.numpy()


class Engine:
    """Batch independent predictions and reuse the last pair across batch boundaries."""
    def __init__(self, path, size, device, divisor=1):
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.data = _read(path, device, self.dtype)
        w, h = size
        self.original = h, w
        self.small = tuple(max(2, (n + divisor - 1) // divisor) for n in self.original)
        self.canvas = tuple((n + 63) // 64 * 64 for n in self.small)
        self.warp = Warp(*self.canvas, device)
        self.full_warp = None if self.original == self.small else Warp(h, w, device)
        self.tail = ()

    def batch_limit(self, requested):
        if self.device != "cuda":
            return 1
        free, total = torch.cuda.mem_get_info()
        # A previous run may have left idle blocks in PyTorch's caching allocator.
        reusable = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        free = min(total, free + reusable)
        heavy = self.data["blocks.0.conv0.1.0.bias"].numel() > 192 or self.data["encode.cnn3.bias"].numel() > 4
        return _batch_limit(requested, free, self.original, self.canvas, heavy)

    def _conv(self, name, x, stride=1, up=False):
        op = F.conv_transpose2d if up else F.conv2d
        return op(x, self.data[name + ".weight"], self.data[name + ".bias"],
                  stride=stride, padding=1)

    @torch.inference_mode()
    def prepare(self, image):
        raw = image if isinstance(image, bytes) else image.tobytes()
        source = np.frombuffer(raw, dtype=np.uint8).reshape(*self.original, 3)
        if self.device == "cuda":
            pinned = torch.empty(source.shape, dtype=torch.uint8, pin_memory=True)
            np.copyto(pinned.numpy(), source)
            pixels = pinned.to(self.device, non_blocking=True)
        else:
            pixels = torch.from_numpy(source.copy())
        rgb = pixels.permute(2, 0, 1)[None].float().div_(255)
        small = F.interpolate(rgb, size=self.small, mode="area") if self.full_warp else rgb
        h, w = self.small
        dh, dw = self.canvas[0] - h, self.canvas[1] - w
        border = "reflect" if dh < h and dw < w else "replicate"
        x = F.pad(small, (0, dw, 0, dh), mode=border).to(self.dtype)
        desc = x
        for i in range(3):
            desc = _act(self._conv(f"encode.cnn{i}", desc, 1 if i else 2))
        desc = self._conv("encode.cnn3", desc, 2, up=True)
        return rgb, torch.cat((x, desc), 1)

    def _update(self, stage, vector, displacement):
        factor = 16 >> stage
        conv = self._conv
        base = f"blocks.{stage}."
        size = tuple(n // factor for n in self.canvas)
        x = _resize(vector, size) if factor != 1 else vector
        if displacement is not None:
            field = _resize(displacement, size) / factor if factor != 1 else displacement
            x = torch.cat((x, field), 1)
        for i in range(2):
            x = _act(conv(base + f"conv0.{i}.0", x, 2))
        for i in range(8):
            key = base + f"convblock.{i}."
            x = _act(torch.addcmul(x, conv(key + "conv", x), self.data[key + "beta"]))
        y = F.pixel_shuffle(conv(base + "lastconv.0", x, 2, up=True), 2)
        if factor != 1:
            y = _resize(y, self.canvas)
        shift, mix, detail = y.split((4, 1, 8), 1)
        return shift * factor, mix, detail

    @torch.inference_mode()
    def _predict_batch(self, left, right, times, check):
        # Each batch row has its own source pair and exact target time.
        a, b = left[1], right[1]
        tick = a.new_empty((len(times), 1, *self.canvas))
        for i, t in enumerate(times):
            tick[i].fill_(t)
        flow, carry = None, ()
        for stage in range(5):
            check()
            vector = torch.cat((a[:, :3], b[:, :3], a[:, 3:], b[:, 3:], tick, *carry), 1)
            change, mask, detail = self._update(stage, vector, flow)
            del vector
            flow = change if flow is None else flow + change
            if stage != 4:
                carry = (mask, detail)
                a = self.warp(left[1], flow[:, :2])
                b = self.warp(right[1], flow[:, 2:])
        h, w = self.small
        if self.full_warp:
            # Upscale the motion, never the RGB result. Keep the texture at source resolution.
            flow = _resize(flow[:, :, :h, :w].float(), self.original)
            flow[:, 0::2] *= self.original[1] / w
            flow[:, 1::2] *= self.original[0] / h
            mask = _resize(mask[:, :, :h, :w].float(), self.original)
            warp = self.full_warp
            src0, src1 = left[0], right[0]
        else:
            warp = self.warp
            src0, src1 = left[1][:, :3], right[1][:, :3]
        first = warp(src0, flow[:, :2])
        last = warp(src1, flow[:, 2:])
        result = torch.lerp(last, first, mask.sigmoid())
        return result[:, :, :self.original[0], :self.original[1]].permute(0, 2, 3, 1)

    def predict(self, left, right, t, check):
        return self._predict_batch(left, right, [t], check)[0]

    def render(self, left, right, t, check):
        with torch.inference_mode():
            result = self._predict_batch(left, right, [t], check)
            return Image.fromarray(_Download(result).wait()[0])

    def _inputs(self, jobs, check):
        # Bytes are immutable. Retain the objects while indexing by identity.
        known = {id(raw): encoding for raw, encoding in self.tail}
        for left, right, _ in jobs:
            for frame in (left, right):
                if id(frame) not in known:
                    check()
                    known[id(frame)] = self.prepare(frame)
        self.tail = ((left, known[id(left)]), (right, known[id(right)]))

        def gather(side, field):
            rows = [known[id(pair[side])][field] for pair in jobs]
            if len(rows) == 1:
                return rows[0]
            return torch.cat(rows, 0)

        def inputs(side):
            return (gather(side, 0) if self.full_warp else None, gather(side, 1))

        return inputs(0), inputs(1), [t for _, _, t in jobs]

    @torch.inference_mode()
    def submit(self, jobs, check):
        try:
            return _Download(self._predict_batch(*self._inputs(jobs, check), check))
        except torch.cuda.OutOfMemoryError:
            if self.device != "cuda" or len(jobs) == 1:
                raise
        # Leave the exception handler first to release tensors held by its traceback.
        self.tail = ()
        torch.cuda.empty_cache()
        return None
