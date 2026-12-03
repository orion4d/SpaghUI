"""Noise schedules and numerical integration for the Qwen rectified-flow model."""

from math import atan, exp, log, sqrt, tan

import numpy as np


TURBO = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0)
SAMPLERS = ("euler", "euler_ancestral", "heun")
SCHEDULERS = ("turbo", "simple", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta", "normal",
              "linear_quadratic", "kl_optimal")


def flow_shift(t, mu=.69):
    shift = exp(mu)
    return shift * t / (1 + (shift - 1) * t)


def schedule(name, steps, denoise, *, mu=.69):
    if denoise <= 0:
        return ()
    total = steps if denoise > .9999 else int(steps / denoise)
    if total > 10_000:
        raise ValueError("Increase Denoise or reduce Steps. The expanded schedule exceeds 10,000 steps.")
    if name == "turbo":
        values = np.interp(np.linspace(0, 8, total, endpoint=False), range(9), TURBO)
    else:
        values = flow_schedule(name, total, mu)
    if denoise <= .9999:
        values = values[-steps:]
    return (*map(float, values), 0.0)


def flow_schedule(name, steps, mu=.69):
    table_size = 10_000
    low, high = flow_shift(1 / table_size, mu), 1.0
    if name == "simple":
        indices = table_size - np.arange(steps) * table_size // steps
        return flow_shift(indices / table_size, mu)
    if name == "ddim_uniform":
        positions = np.arange(2, table_size + 1, table_size // steps)[::-1]
        return flow_shift(positions / table_size, mu)
    if name == "beta":
        from scipy.special import betaincinv

        probabilities = 1 - np.arange(steps) / steps
        indices = np.unique(np.rint(betaincinv(.6, .6, probabilities) * (table_size - 1)))[::-1]
        return flow_shift((indices + 1) / table_size, mu)
    if name == "normal" or name == "sgm_uniform":
        return flow_shift(np.linspace(high, low, steps, endpoint=name == "normal"), mu)
    if name == "karras":
        return np.linspace(high ** (1 / 7), low ** (1 / 7), steps) ** 7
    if name == "exponential":
        return np.exp(np.linspace(log(high), log(low), steps))
    if name == "kl_optimal":
        return np.tan(np.linspace(atan(high), atan(low), steps))
    if name == "linear_quadratic":
        if steps == 1:
            return (1.0,)
        midpoint = steps // 2
        linear_rate = .025 / midpoint
        remaining = steps - midpoint
        curvature = (1 - linear_rate * steps) / remaining ** 2
        positions = np.arange(steps)
        return 1 - linear_rate * positions - curvature * np.maximum(0, positions - midpoint) ** 2
    raise ValueError(f"Unsupported scheduler · {name}")


def step(sampler, samples, velocity, sigma, following, predict, noise):
    delta = following - sigma
    if sampler == "heun" and following:
        estimate = samples.add(velocity, alpha=delta)
        velocity = (velocity + predict(estimate, following)) * .5
    if sampler == "euler_ancestral" and following and following != sigma:
        down = following ** 2 / sigma
        balance = (1 - following) / (1 - down)
        variance = max(0.0, following ** 2 - (down * balance) ** 2)
        samples.add_(velocity, alpha=down - sigma).mul_(balance)
        return samples.add_(noise(), alpha=sqrt(variance))
    return samples.add_(velocity, alpha=delta)
