"""MSE, PSNR and image comparison."""
"""Phase 8: full-reference image quality metrics."""
import numpy as np


def mse(reference, test):
    """MSE = (1/MN) * sum (reference - test)^2. Lower is better."""
    a = np.asarray(reference, dtype=np.float64)   # float avoids uint8 wrap-around
    b = np.asarray(test, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Images must be non-empty and have the same shape.")
    return float(np.mean((a - b) ** 2))


def psnr(reference, test, peak=255.0):
    """PSNR = 10*log10(peak^2 / MSE) in dB. Higher is better."""
    if peak <= 0:
        raise ValueError("peak must be positive.")
    error = mse(reference, test)
    if error == 0:
        return float("inf")                       # identical images
    return float(10 * np.log10(peak ** 2 / error))