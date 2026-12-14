"""Flow-matching AV stepping. Profiles from the supplied recipe, not generic KSampler."""
from dataclasses import dataclass
from math import sqrt,isfinite

FIRST=(1.,.99375,.9875,.98125,.975,.909375,.725,.421875,0.)
SECOND_COMFY=(.85,.7250,.4219,0.)
SECOND_LTX=(.909375,.725,.421875,0.)

@dataclass(frozen=True)
class Pass:
    sigmas: tuple
    eta: float
    s_noise: float=1.

PROFILES={
    'direct':(Pass(FIRST,1.),),
    't2va':(Pass(FIRST,1.),Pass(SECOND_COMFY,1.)),
    'i2va':(Pass(FIRST,1.),Pass(SECOND_COMFY,1.)),
    'fl2va':(Pass(FIRST,0.),),
    'official_distilled':(Pass(FIRST,1.),Pass(SECOND_LTX,1.)),
}


def flow_step(x, velocity, sigma, next_sigma, noise=None, *, eta=1.,s_noise=1.):
    """RF Euler / Euler ancestral, preserving the signal/noise convention.

    The eta=1 branch uses the RF down-sigma and rescaling in SpaghUI's existing
    flow sampler. eta=0 is deterministic Euler. Other eta values are deliberately
    not exposed until compared to the reference.
    """
    if not all(isfinite(v) for v in (sigma,next_sigma,eta,s_noise)) or not 0<=next_sigma<=sigma<=1 or sigma<=0 or eta not in (0,1) or s_noise<0:
        raise ValueError('Invalid LTX Euler ancestral parameters.')
    if x.shape!=velocity.shape:
        raise ValueError('LTX velocity shape mismatch.')
    if not eta or next_sigma==0 or next_sigma==sigma:
        return x + (next_sigma-sigma)*velocity
    if noise is None or noise.shape!=x.shape:
        raise ValueError('LTX ancestral step needs recorded noise with the same shape.')
    down=next_sigma**2/sigma
    balance=(1-next_sigma)/(1-down)
    std=sqrt(max(0.,next_sigma**2-(down*balance)**2))
    return balance*(x+(down-sigma)*velocity)+noise*(std*s_noise)


def sample_pair(video,audio,predict,profile,seed,*,checkpoint=lambda:None,trace=None):
    """One direct pass, with a coupled velocity predictor and independent RNGs.

    Predictor receives both streams and sigma, and must return both velocities.
    No model-specific guidance or two-pass orchestration is implied here.
    """
    import torch
    if video.device!=audio.device or video.dtype!=audio.dtype:
        raise ValueError('LTX streams must share device and dtype.')
    if type(seed) is not int or not 0<=seed<2**64:
        raise ValueError('LTX seed must be an unsigned 64-bit integer.')
    gens=[torch.Generator(device=x.device).manual_seed((seed+offset)%(2**64)) for x,offset in ((video,10000),(audio,20000))]
    for i,(sigma,nxt) in enumerate(zip(profile.sigmas,profile.sigmas[1:])):
        checkpoint()
        vv,av=predict(video,audio,sigma)
        if not torch.isfinite(vv).all() or not torch.isfinite(av).all():
            raise ValueError(f'LTX nonfinite velocity at step {i+1}.')
        noises=[torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=g) if profile.eta and nxt and nxt!=sigma else None for x,g in zip((video,audio),gens)]
        video=flow_step(video,vv,sigma,nxt,noises[0],eta=profile.eta,s_noise=profile.s_noise)
        audio=flow_step(audio,av,sigma,nxt,noises[1],eta=profile.eta,s_noise=profile.s_noise)
        if trace is not None: trace(i,sigma,nxt,noises)
    checkpoint()
    return video,audio
