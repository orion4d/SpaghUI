"""SDR multi-pass upscaling. Only the current tile's predictions are retained."""
from dataclasses import dataclass
from random import Random


def offsets(passes, seed, amount, flip, interpolation):
    """Use one plan across the image. Keep the unmodified model result as an anchor."""
    rng = Random(seed)
    flips = [(-1,), (-2,), (-2, -1)]
    rng.shuffle(flips)
    orientations = [()] + flips if flip else [()]
    for i in range(passes):
        dx = dy = 0.0
        if i and amount:
            dx, dy = rng.uniform(-amount, amount), rng.uniform(-amount, amount)
            if interpolation == "nearest":
                # Invert the actual whole-pixel translation, not a fractional one.
                dx, dy = round(dx), round(dy)
        yield dx, dy, orientations[i % len(orientations)]


def translate(tensor, dx, dy, mode):
    if not dx and not dy:
        return tensor
    import torch
    from torch.nn import functional as F

    h, w = tensor.shape[-2:]
    # Pixel centers, with reflected borders instead of wraparound or black edges.
    x = (torch.arange(w, device=tensor.device, dtype=torch.float32) + (0.5 - dx)) * (2 / w) - 1
    y = (torch.arange(h, device=tensor.device, dtype=torch.float32) + (0.5 - dy)) * (2 / h) - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)
    return F.grid_sample(tensor, grid, mode=mode, padding_mode="reflection", align_corners=False)


def median_mix(samples, weight, checkpoint):
    """Compute an unbiased even-count median in strips to bound sort scratch space."""
    n, _, _, width = samples.shape
    rows = max(1, 2_000_000 // (n * 3 * width))
    # Reuse the first sample for the output once a strip has been consumed.
    for block in samples.split(rows, dim=2):
        checkpoint()
        ordered = block.sort(dim=0).values
        med = ordered[n // 2]
        if n % 2 == 0:
            med = med.lerp(ordered[n // 2 - 1], 0.5)
        if weight < 1:
            med = block.mean(dim=0).lerp_(med, weight)
        block[0].copy_(med)
        del ordered, med
    return samples[:1]


@dataclass(frozen=True)
class PixelShift:
    plan: tuple
    interpolation: str
    fusion: str
    weight: float
    sharpness: float

    @property
    def passes(self):
        return len(self.plan)

    def apply(self, tensor, model, checkpoint, progress):
        from torch.nn import functional as F

        scale = model.scale
        height, width = tensor.shape[-2:]
        shape = (3, height * scale, width * scale)
        median = self.fusion == "median" or (self.fusion == "mix" and self.weight > 0)
        if median:
            samples = tensor.new_empty((self.passes, *shape))
        else:
            result = tensor.new_zeros((1, *shape))
        for index, (dx, dy, axes) in enumerate(self.plan):
            checkpoint()
            varied = translate(tensor, dx, dy, self.interpolation)
            if axes:
                varied = varied.flip(axes)
            prediction = model(varied.clamp(0, 1).to(model.dtype)).float()
            if tuple(prediction.shape) != (1, *shape):
                raise ValueError("Unexpected Pixel Shift model output dimensions.")
            if axes:
                prediction = prediction.flip(axes)
            aligned = translate(prediction, -dx * scale, -dy * scale, self.interpolation)
            if median:
                samples[index].copy_(aligned[0])
            else:
                result.add_(aligned)
            del aligned, prediction, varied
            progress((index + 1) / self.passes)
        if median:
            result = median_mix(samples, 1.0 if self.fusion == "median" else self.weight, checkpoint)
        else:
            result.div_(self.passes)
        if self.sharpness:
            blur = F.avg_pool2d(F.pad(result, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
            result.add_(result - blur, alpha=self.sharpness)
        return result
