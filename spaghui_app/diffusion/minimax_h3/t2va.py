"""Shared audiovisual sampling and audio alignment helpers."""
import math

import torch


def cfg_predict(positive, negative, cfg):
    if not math.isfinite(cfg) or cfg < 1:
        raise ValueError('MiniMax H3 requires finite CFG >= 1.')
    if cfg == 1:
        return positive
    if negative is None:
        raise ValueError('CFG requires an unconditional prediction.')
    def predict(*args):
        pos = positive(*args)
        neg = negative(*args)
        return tuple(n.float() + cfg*(p.float()-n.float()) for p,n in zip(pos,neg))
    return predict


def audio_for_video(waveform, frames):
    """Trim/pad only the sub-latent-frame rounding difference at 24 fps."""
    if waveform.ndim != 3 or waveform.shape[:2] != (1,2) or not torch.isfinite(waveform).all():
        raise ValueError('Expected finite stereo waveform [1,2,T].')
    samples = round(frames*32000/24)
    delta = samples-waveform.shape[-1]
    if abs(delta) > 400:
        raise ValueError('Audio/video length mismatch exceeds half an audio latent frame.')
    if delta > 0:
        waveform = torch.nn.functional.pad(waveform,(0,delta))
    return waveform[...,:samples].float().cpu()
