"""FIR filter design and separable image filtering.

FIR:  y[n] = sum_k h[k] x[n-k]      H(z) = sum_k h[k] z^-k
Design by the window method: h[k] = h_ideal[k] * w[k].
"""
import numpy as np
from scipy import signal


# ------------------------------------------------------------------ design
def _check_design(num_taps: int, cutoff: float) -> None:
    if num_taps < 3 or num_taps % 2 == 0:
        raise ValueError("num_taps must be an odd integer >= 3.")
    if not 0.0 < cutoff < 1.0:
        raise ValueError("cutoff must be in (0, 1); 1 = Nyquist.")


def design_lowpass_fir(num_taps: int = 21, cutoff: float = 0.3) -> np.ndarray:
    """Windowed-sinc low-pass FIR (Hamming window), written from the math.

    h_ideal[k] = sin(wc (k - a)) / (pi (k - a)),  a = (M-1)/2,  wc = cutoff*pi
    """
    _check_design(num_taps, cutoff)
    wc = cutoff * np.pi
    k = np.arange(num_taps)
    alpha = (num_taps - 1) / 2
    # np.sinc(x) = sin(pi x)/(pi x)  ->  sin(wc t)/(pi t) = (wc/pi) sinc(wc t/pi)
    h_ideal = (wc / np.pi) * np.sinc(wc * (k - alpha) / np.pi)
    h = h_ideal * np.hamming(num_taps)
    return h / h.sum()          # unit gain at DC


def design_highpass_fir(num_taps: int = 21, cutoff: float = 0.3) -> np.ndarray:
    """High-pass by spectral inversion: h_hp = delta[k - alpha] - h_lp."""
    _check_design(num_taps, cutoff)
    h = -design_lowpass_fir(num_taps, cutoff)
    h[(num_taps - 1) // 2] += 1.0
    return h


def design_fir_scipy(num_taps: int, cutoff: float, kind: str = "lowpass"):
    """Reference design with scipy.signal.firwin (used only to verify ours)."""
    return signal.firwin(num_taps, cutoff, window="hamming",
                         pass_zero=(kind == "lowpass"))


def get_fir(kind: str, num_taps: int = 21, cutoff: float = 0.3) -> np.ndarray:
    kind = kind.lower()
    if kind == "lowpass":
        return design_lowpass_fir(num_taps, cutoff)
    if kind == "highpass":
        return design_highpass_fir(num_taps, cutoff)
    raise ValueError(f"Unknown FIR type: {kind}")


# --------------------------------------------------------------- analysis
def impulse_response(h: np.ndarray, length=None) -> np.ndarray:
    """Response to a unit impulse. For an FIR filter this is h itself."""
    length = length or len(h)
    delta = np.zeros(length); delta[0] = 1.0
    return signal.lfilter(h, [1.0], delta)


def frequency_response(h: np.ndarray, num_points: int = 512):
    """Return (w, H) with w in [0, pi] and H(e^jw) = sum h[k] e^{-jwk}."""
    w = np.linspace(0, np.pi, num_points)
    k = np.arange(len(h))
    H = np.exp(-1j * np.outer(w, k)) @ h
    return w, H


# -------------------------------------------------------------- filtering
def convolve1d_manual(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full 1D convolution y[n] = sum_k h[k] x[n-k] (length N+M-1)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.zeros(len(x) + len(h) - 1)
    for k, hk in enumerate(h):
        y[k:k + len(x)] += hk * x      # each tap adds a shifted, scaled copy
    return y


def filter_rows(image: np.ndarray, h: np.ndarray) -> np.ndarray:
    """1D FIR filter along every row ('same' size, zero padding).

    The 'same' output is the central part of the full convolution, which
    removes the (M-1)/2 sample delay of the linear-phase filter.
    """
    f = image.astype(np.float64)
    full = np.zeros((f.shape[0], f.shape[1] + len(h) - 1))
    for k, hk in enumerate(h):
        full[:, k:k + f.shape[1]] += hk * f
    s = (len(h) - 1) // 2
    return full[:, s:s + f.shape[1]]


def apply_fir_separable(image: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Filter rows, then columns (equivalent to 2D kernel h[m] h[n])."""
    if image.ndim != 2:
        raise ValueError("image must be a 2D (grayscale) array.")
    rows = filter_rows(image, h)
    return filter_rows(rows.T, h).T


def separable_kernel(h: np.ndarray) -> np.ndarray:
    """The 2D kernel equivalent to separable filtering: outer(h, h)."""
    return np.outer(h, h)