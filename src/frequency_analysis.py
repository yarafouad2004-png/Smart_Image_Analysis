"""Phase 7: DTFT / 2D DFT frequency-domain analysis of grayscale images.

DTFT : X(w) = sum_n x[n] e^(-jwn)                        (w is continuous)
DFT  : X[k] = X(w) sampled at w = 2*pi*k/N               (N samples)
2D   : F[u,v] = sum_m sum_n f[m,n] e^(-j2pi(um/M + vn/N))
"""
import numpy as np


def _check_image(image):
    """Return the image as float64; reject anything that is not a 2D array."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("Expected a non-empty 2D grayscale image.")
    return image


def dtft_1d(x, w):
    """Evaluate the DTFT of a finite signal x at the frequencies w (rad/sample)."""
    x = np.asarray(x, dtype=np.float64)
    n = np.arange(x.size)                      # sample indices 0..N-1
    return np.exp(-1j * np.outer(w, n)) @ x    # one row of the sum per frequency


def dft2_manual(image):
    """2D DFT from its definition (for small images, to show what FFT computes)."""
    f = _check_image(image)
    M, N = f.shape
    u, v = np.arange(M), np.arange(N)
    W_col = np.exp(-2j * np.pi * np.outer(u, u) / M)   # DFT along columns
    W_row = np.exp(-2j * np.pi * np.outer(v, v) / N)   # DFT along rows
    return W_col @ f @ W_row                           # separability


def spectrum(image):
    """FFT of the image with the DC term moved to the centre."""
    return np.fft.fftshift(np.fft.fft2(_check_image(image)))


def magnitude_spectrum(F):
    """|F[u,v]|: strength of each spatial frequency."""
    return np.abs(F)


def log_magnitude(F):
    """log(1 + |F|): compresses the large range so weak components are visible."""
    return np.log1p(np.abs(F))


def distance_grid(shape):
    """Distance of every shifted bin from DC, in cycles/pixel."""
    rows = np.fft.fftshift(np.fft.fftfreq(shape[0]))
    cols = np.fft.fftshift(np.fft.fftfreq(shape[1]))
    return np.hypot(rows[:, None], cols[None, :])


def lowpass_mask(shape, cutoff, kind="gaussian"):
    """Low-pass mask. cutoff is in cycles/pixel, 0 < cutoff <= 0.5.

    ideal    : 1 inside the circle, 0 outside (causes ringing)
    gaussian : exp(-D^2 / (2*cutoff^2)) (smooth, no ringing)
    """
    if not 0 < cutoff <= 0.5:
        raise ValueError("cutoff must be in (0, 0.5] cycles/pixel.")
    D = distance_grid(shape)
    if kind == "ideal":
        return (D <= cutoff).astype(np.float64)
    if kind == "gaussian":
        return np.exp(-(D ** 2) / (2 * cutoff ** 2))
    raise ValueError("kind must be 'ideal' or 'gaussian'.")


def apply_mask(image, mask):
    """Filter in the frequency domain: g = IFFT(FFT(f) * H)."""
    F = spectrum(image)
    if mask.shape != F.shape:
        raise ValueError("Mask and image must have the same shape.")
    g = np.fft.ifft2(np.fft.ifftshift(F * mask))   # undo shift, then invert
    return g.real                                  # imaginary part is round-off


def split_frequencies(image, cutoff, kind="gaussian"):
    """Return (low, high) parts. High mask = 1 - low mask, so low + high = image."""
    image = _check_image(image)
    H_low = lowpass_mask(image.shape, cutoff, kind)
    return apply_mask(image, H_low), apply_mask(image, 1 - H_low)


def low_frequency_energy_ratio(image, cutoff):
    """Fraction of spectral energy (excluding DC) inside the cutoff radius."""
    image = _check_image(image)
    power = np.abs(spectrum(image - image.mean())) ** 2
    total = power.sum()
    if np.isclose(total, 0):
        return 0.0                                 # flat image: nothing but DC
    return float(power[distance_grid(image.shape) <= cutoff].sum() / total)

 