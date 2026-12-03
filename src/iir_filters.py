"""IIR (Butterworth) filter design and separable image filtering.

IIR: y[n] = sum_k b[k] x[n-k] - sum_k a[k] y[n-k]      H(z) = B(z)/A(z)
Butterworth: |H(jW)|^2 = 1 / (1 + (W/Wc)^(2N)), designed with the bilinear
transform (pre-warped cutoff).
"""
import numpy as np
from scipy import signal


# ------------------------------------------------------------------ design
def _check_design(order: int, cutoff: float) -> None:
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("order must be an integer >= 1.")
    if order > 12:
        raise ValueError("order > 12 is not supported (numerical safety).")
    if not 0.0 < cutoff < 1.0:
        raise ValueError("cutoff must be in (0, 1); 1 = Nyquist.")


def design_butterworth(order: int = 4, cutoff: float = 0.3,
                       kind: str = "lowpass"):
    """Design a digital Butterworth filter. Returns (b, a).

    cutoff is normalized: 1 = Nyquist, so cutoff=0.3 -> 0.3*pi rad/sample.
    """
    _check_design(order, cutoff)
    kind = kind.lower()
    if kind not in ("lowpass", "highpass"):
        raise ValueError(f"Unknown IIR type: {kind}")
    return signal.butter(order, cutoff, btype=kind)


def design_butterworth_sos(order: int = 4, cutoff: float = 0.3,
                           kind: str = "lowpass") -> np.ndarray:
    """Same filter as second-order sections (numerically robust)."""
    _check_design(order, cutoff)
    kind = kind.lower()
    if kind not in ("lowpass", "highpass"):
        raise ValueError(f"Unknown IIR type: {kind}")
    return signal.butter(order, cutoff, btype=kind, output="sos")


# --------------------------------------------------------------- analysis
def frequency_response(b, a, num_points: int = 512):
    """Return (w, H) with H(e^jw) = B(e^jw)/A(e^jw), w in [0, pi]."""
    w = np.linspace(0, np.pi, num_points)
    z_inv = np.exp(-1j * w)
    B = np.polyval(np.asarray(b)[::-1], z_inv)   # sum b[k] z^-k
    A = np.polyval(np.asarray(a)[::-1], z_inv)
    return w, B / A


def poles_and_zeros(b, a):
    """Poles = roots of A(z), zeros = roots of B(z) (in powers of z)."""
    return np.roots(b), np.roots(a)


def is_stable(a) -> bool:
    """A causal IIR filter is stable iff all poles satisfy |p| < 1."""
    return bool(np.all(np.abs(np.roots(a)) < 1.0))


def impulse_response(b, a, length: int = 64) -> np.ndarray:
    """Response to a unit impulse (infinite in theory; truncated here)."""
    delta = np.zeros(length); delta[0] = 1.0
    return signal.lfilter(b, a, delta)


# -------------------------------------------------------------- filtering
def difference_equation_manual(b, a, x) -> np.ndarray:
    """Direct form I, written like the equation (a[0] must be 1)."""
    b = np.asarray(b, dtype=np.float64); a = np.asarray(a, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if abs(a[0] - 1.0) > 1e-12:
        b, a = b / a[0], a / a[0]
    y = np.zeros(len(x))
    for n in range(len(x)):
        acc = 0.0
        for k in range(len(b)):
            if n - k >= 0:
                acc += b[k] * x[n - k]
        for k in range(1, len(a)):
            if n - k >= 0:
                acc -= a[k] * y[n - k]
        y[n] = acc
    return y


def apply_iir_separable(image: np.ndarray, sos: np.ndarray,
                        zero_phase: bool = False) -> np.ndarray:
    """Filter rows then columns with an IIR filter.

    zero_phase=False : causal sosfilt (phase distortion, shifts edges)
    zero_phase=True  : forward-backward sosfiltfilt (no phase distortion)
    """
    if image.ndim != 2:
        raise ValueError("image must be a 2D (grayscale) array.")
    f = image.astype(np.float64)
    fn = signal.sosfiltfilt if zero_phase else signal.sosfilt
    rows = fn(sos, f, axis=1)
    return fn(sos, rows, axis=0)