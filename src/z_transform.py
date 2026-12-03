"""Z-transform analysis of the project's FIR and IIR filters.

X(z) = sum_n x[n] z^-n          H(z) = B(z) / A(z)
H(z) = k * prod(z - z_i) / prod(z - p_i)
Evaluating H on the unit circle z = e^{jw} gives the frequency response.
"""
import numpy as np

_TOL = 1e-12   # relative size below which a coefficient is treated as 0


def _validate(b, a):
    """Return b, a as float arrays normalized so that a[0] = 1."""
    b = np.atleast_1d(np.asarray(b, dtype=np.float64))
    a = np.atleast_1d(np.asarray(a, dtype=np.float64))
    if b.ndim != 1 or a.ndim != 1 or b.size == 0 or a.size == 0:
        raise ValueError("b and a must be non-empty 1D sequences.")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(a))):
        raise ValueError("b and a must be finite.")
    if a[0] == 0:
        raise ValueError("a[0] must be non-zero.")
    if not np.any(b):
        raise ValueError("b must not be all zeros.")
    return b / a[0], a / a[0]


# ----------------------------------------------------- Z-transform / H(z)
def ztransform_at(x, z) -> complex:
    """X(z) = sum x[n] z^-n for a finite sequence, evaluated at one point."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("x must be a non-empty 1D sequence.")
    if z == 0:
        raise ValueError("z must be non-zero.")
    # Horner's rule on the polynomial in z^-1 (np.polyval wants the
    # highest power first, hence the reversal).
    return np.polyval(x[::-1], 1.0 / complex(z))


def evaluate_H(b, a, z):
    """H(z) = B(z^-1) / A(z^-1) at any complex point(s) z."""
    b, a = _validate(b, a)
    zinv = 1.0 / np.asarray(z, dtype=np.complex128)
    return np.polyval(b[::-1], zinv) / np.polyval(a[::-1], zinv)


def unit_circle_response(b, a, num_points: int = 512):
    """H on the unit circle z = e^{jw}, w in [0, pi]: the frequency response."""
    w = np.linspace(0, np.pi, num_points)
    return w, evaluate_H(b, a, np.exp(1j * w))


def _poly_text(c, digits, max_terms):
    parts = []
    for k, ck in enumerate(c):
        if abs(ck) < _TOL:
            continue
        body = f"{abs(ck):.{digits}f}" + ("" if k == 0 else f" z^-{k}")
        parts.append(("-" if ck < 0 else "+", body))
    if not parts:
        return "0"
    truncated = max_terms is not None and len(parts) > max_terms
    if truncated:
        parts = parts[:max_terms]
    text = ("-" if parts[0][0] == "-" else "") + parts[0][1]
    for sign, body in parts[1:]:
        text += f" {sign} {body}"
    return text + (" + ..." if truncated else "")


def transfer_function_string(b, a, digits: int = 4, max_terms=None) -> str:
    """Human-readable H(z); max_terms shortens long FIR numerators."""
    b, a = _validate(b, a)
    num = _poly_text(b, digits, max_terms)
    if len(a) == 1:                       # FIR: denominator is 1
        return f"H(z) = {num}"
    return f"H(z) = ({num}) / ({_poly_text(a, digits, max_terms)})"


# ------------------------------------------------------ poles and zeros
def _roots_and_leading(c):
    """Roots of a polynomial in z (highest power first) and its leading coef.

    Coefficients that are numerically zero (e.g. h[0] ~ 1e-18 of a
    windowed-sinc FIR) are cleaned first. Without this, np.roots would
    return a meaningless zero of size ~1e15.
    """
    c = np.array(c, dtype=np.float64)
    small = np.abs(c) < _TOL * np.max(np.abs(c))
    c[small] = 0.0
    c = c[np.flatnonzero(~small)[0]:]       # drop negligible leading coefs
    return np.roots(c), c[0]                # trailing zeros -> roots at z=0


def zpk(b, a):
    """Return (zeros, poles, gain) so that H(z) = k prod(z-z_i)/prod(z-p_i).

    b and a are padded to the same length first, so every pole/zero at
    z = 0 is counted (an M-tap FIR has M-1 poles at the origin).
    """
    b, a = _validate(b, a)
    n = max(len(b), len(a))
    b = np.pad(b, (0, n - len(b)))
    a = np.pad(a, (0, n - len(a)))
    zeros, kb = _roots_and_leading(b)
    poles, ka = _roots_and_leading(a)
    return zeros, poles, kb / ka


def stability_report(b, a) -> dict:
    """Stability of a causal filter: stable iff every |pole| < 1."""
    _, poles, _ = zpk(b, a)
    max_radius = float(np.max(np.abs(poles))) if poles.size else 0.0
    return {"poles": poles, "max_radius": max_radius,
            "margin": 1.0 - max_radius, "stable": max_radius < 1.0}


# --------------------------------------------------------------- plotting
def plot_pole_zero(ax, zeros, poles, title: str = ""):
    """Pole-zero plot with the unit circle; repeated roots show as 'xN'."""
    zeros, poles = np.asarray(zeros), np.asarray(poles)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), "k--", lw=0.8)
    ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
    ax.scatter(zeros.real, zeros.imag, facecolors="none",
               edgecolors="tab:blue", s=55, label="zeros")
    ax.scatter(poles.real, poles.imag, marker="x", color="tab:red",
               s=55, label="poles")
    for pts, dy in ((zeros, 8), (poles, -14)):
        counts = {}
        for p in pts:
            key = (round(p.real, 2) + 0.0, round(p.imag, 2) + 0.0)
            counts[key] = counts.get(key, 0) + 1
        for (x, y), n in counts.items():
            if n > 1:
                ax.annotate(f"x{n}", (x, y), textcoords="offset points",
                            xytext=(6, dy), fontsize=9)
    allpts = np.concatenate([zeros, poles, [1.0]])
    lim = min(max(1.5, 1.2 * float(np.max(np.abs(allpts)))), 3.0)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_title(title); ax.set_xlabel("Re(z)"); ax.set_ylabel("Im(z)")
    ax.legend(loc="lower left", fontsize=8); ax.grid(True, alpha=0.3)