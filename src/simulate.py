import numpy as np

from config import DEFAULT
from src.noise import gaussian_noise


def transit_mask(t, period, duration, epoch):
    phase = ((np.asarray(t) - epoch + period / 2) % period) - period / 2
    return np.abs(phase) < duration / 2


def ideal_flux(t, params=DEFAULT, planet=True):
    mask = transit_mask(t, params.period, params.duration, params.epoch)
    return params.baseline - params.depth * mask * planet


def simulate(sigma=0.003, seed=42, planet=True, params=DEFAULT):
    values = np.array(list(vars(params).values()))
    if not np.all(np.isfinite(values)):
        raise ValueError("simulation parameters must be finite")
    if (params.observation_days <= 0 or params.cadence_days <= 0
            or not 0 < params.duration < params.period or not 0 <= params.depth < 1):
        raise ValueError("invalid simulation parameters")
    t = np.arange(0, params.observation_days, params.cadence_days)
    flux = ideal_flux(t, params, planet) + gaussian_noise(t.size, sigma, seed)
    return t, flux, np.full(t.size, sigma)
