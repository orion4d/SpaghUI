"""Reference time increases from noise to image. Keep endpoints explicit."""
import math
import torch
from .geometry import Geometry


def times(geometry: Geometry, steps=12, mu=1.25, std=2.25, alpha=.25, *, endpoint='official'):
    if type(steps) is not int or not 1<=steps<=200 or not all(math.isfinite(x) for x in (mu,std,alpha)) or std<=0:
        raise ValueError('Invalid Ideogram schedule.')
    mean=mu+alpha*math.log(geometry.width*geometry.height/512**2)
    u=torch.linspace(0.,1.,steps+1,dtype=torch.float32 if endpoint=='official' else torch.float64).flip(0).double()
    t=torch.sigmoid(-mean-std*torch.special.ndtri(u)).clamp(1/(1+math.exp(9)),1/(1+math.exp(-7.5))).float()
    if endpoint=='comfy': t[-1]=1.
    elif endpoint!='official': raise ValueError('Unknown endpoint convention.')
    return t

@torch.inference_mode()
def euler(predict, noise, schedule, check=lambda:None, progress=lambda i:None):
    if schedule.ndim!=1 or len(schedule)<2 or not torch.isfinite(schedule).all() or not (schedule[1:]>=schedule[:-1]).all() or schedule[0]<0 or schedule[-1]>1:
        raise ValueError('Expected increasing finite flow times in [0,1].')
    z=noise.float()
    for i,(t,s) in enumerate(zip(schedule[:-1].tolist(),schedule[1:].tolist())):
        check();v=predict(z,t)
        if v.shape!=z.shape: raise ValueError('Invalid velocity shape.')
        z=z+v.float()*(s-t);progress(i+1)
    check()
    if not torch.isfinite(z).all(): raise ValueError('Nonfinite output from Ideogram sampler.')
    return z


SAMPLERS = ("euler", "euler_ancestral", "heun")

@torch.inference_mode()
def integrate(predict, noise, schedule, check=lambda:None, progress=lambda i:None, *, sampler="euler", rng=None):
    """Use the native rectified-flow step for alternate solvers.

    Ideogram predicts dx/dt with increasing clean-time t; SpaghUI's
    shared step accepts dx/dsigma, where sigma = 1-t. The Euler default
    retains the original arithmetic, endpoint and noise exactly.
    """
    if sampler == "euler":
        return euler(predict, noise, schedule, check, progress)
    if sampler not in SAMPLERS:
        raise ValueError(f"Unsupported Ideogram sampler: {sampler}")
    if schedule.ndim != 1 or len(schedule) < 2 or not torch.isfinite(schedule).all() or not (schedule[1:] >= schedule[:-1]).all() or schedule[0] < 0 or schedule[-1] > 1:
        raise ValueError("Expected increasing finite flow times in [0,1].")
    if sampler == "euler_ancestral" and rng is None:
        raise ValueError("Euler ancestral requires a seeded CPU generator.")
    from ..sampling import step
    z = noise.float().clone()
    def velocity(x, sigma):
        check()
        v = predict(x, 1.0-sigma)
        if v.shape != x.shape:
            raise ValueError("Invalid velocity shape.")
        return -v.float()
    def fresh_noise():
        return torch.randn(z.shape, generator=rng, device="cpu", dtype=torch.float32).to(z.device)
    for i, (t, following) in enumerate(zip(schedule[:-1].tolist(), schedule[1:].tolist())):
        check()
        sigma, next_sigma = 1.0-t, 1.0-following
        if next_sigma == sigma:
            progress(i+1)
            continue
        # Shared rectified-flow Heun / ancestral update.
        z = step(sampler, z, velocity(z, sigma), sigma, next_sigma, velocity, fresh_noise)
        progress(i+1)
    check()
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite output from Ideogram sampler.")
    return z
