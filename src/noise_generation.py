"""Noise generation: Gaussian and salt-and-pepper noise.

Gaussian noise:        y = x + n,  n ~ N(0, sigma^2)
Salt & pepper noise:   a fraction p of pixels is set to 0 or 255.
"""
import numpy as np


def add_gaussian_noise(image: np.ndarray, sigma: float = 20.0,
                       seed=None) -> np.ndarray:
    """Add zero-mean Gaussian noise; result is clipped to [0, 255] (float)."""
    if sigma < 0:
        raise ValueError("sigma must be >= 0.")
    rng = np.random.default_rng(seed)
    f = image.astype(np.float64)
    return np.clip(f + rng.normal(0.0, sigma, f.shape), 0, 255)


def add_salt_pepper_noise(image: np.ndarray, amount: float = 0.05,
                          seed=None) -> np.ndarray:
    """Set a fraction `amount` of pixels to 0 (pepper) or 255 (salt)."""
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be in [0, 1].")
    rng = np.random.default_rng(seed)
    out = image.astype(np.float64).copy()
    r = rng.random(out.shape)
    out[r < amount / 2] = 0.0                       # pepper
    out[(r >= amount / 2) & (r < amount)] = 255.0   # salt
    return out

