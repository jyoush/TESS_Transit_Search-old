import numpy as np


def gaussian_noise(size, sigma, seed):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    return np.random.default_rng(seed).normal(0, sigma, size)
