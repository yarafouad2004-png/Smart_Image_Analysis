"""Phase 6 demo: Z-transform analysis of the project's FIR and IIR filters."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.fir_filters import design_highpass_fir, design_lowpass_fir
from src.iir_filters import design_butterworth, impulse_response
from src.z_transform import (evaluate_H, plot_pole_zero, stability_report,
                             transfer_function_string, unit_circle_response,
                             zpk, ztransform_at)

ROOT = Path(__file__).resolve().parent
FILTERS = {
    "FIR low-pass (21 taps)": (design_lowpass_fir(21, 0.3), [1.0]),
    "FIR high-pass (21 taps)": (design_highpass_fir(21, 0.3), [1.0]),
    "IIR low-pass (N=4)": design_butterworth(4, 0.3),
    "IIR high-pass (N=4)": design_butterworth(4, 0.3, "highpass"),
}

print(f"{'Filter':26s}{'zeros':>7s}{'poles':>7s}{'max|p|':>9s}{'stable':>8s}")
for name, (b, a) in FILTERS.items():
    z, p, k = zpk(b, a)
    rep = stability_report(b, a)
    print(f"{name:26s}{len(z):7d}{len(p):7d}{rep['max_radius']:9.4f}"
          f"{str(rep['stable']):>8s}")

print()
print("IIR low-pass :", transfer_function_string(*design_butterworth(4, 0.3)))
print("FIR low-pass :", transfer_function_string(design_lowpass_fir(21, 0.3),
                                                 [1.0], max_terms=6))
b4, a4 = design_butterworth(4, 0.3)
print("Butterworth poles:", np.round(zpk(b4, a4)[1], 4))

# Convolution theorem check: Y(z0) = H(z0) X(z0)
h = design_lowpass_fir(21, 0.3)
x = np.random.default_rng(0).random(30)
z0 = 1.3 + 0.4j
lhs = ztransform_at(np.convolve(x, h), z0)
rhs = evaluate_H(h, [1.0], z0) * ztransform_at(x, z0)
print("|Y(z0) - H(z0)X(z0)| =", abs(lhs - rhs))

fig, ax = plt.subplots(2, 4, figsize=(19, 9))
for a_, (name, (b, a)) in zip(ax[0], FILTERS.items()):
    z, p, _ = zpk(b, a)
    plot_pole_zero(a_, z, p, name)

w, H_f = unit_circle_response(*FILTERS["FIR low-pass (21 taps)"])
_, H_i = unit_circle_response(b4, a4)
ax[1, 0].plot(w / np.pi, abs(H_f), label="FIR low-pass")
ax[1, 0].plot(w / np.pi, abs(H_i), label="Butterworth N=4")
ax[1, 0].set_title("|H(z)| on the unit circle"); ax[1, 0].set_xlabel("w / pi")
ax[1, 0].grid(True); ax[1, 0].legend()

g = np.linspace(-1.5, 1.5, 300)          # even count -> z = 0 is never hit
Z = g[None, :] + 1j * g[:, None]
with np.errstate(all="ignore"):
    surf = 20 * np.log10(np.abs(evaluate_H(b4, a4, Z)))
ax[1, 1].imshow(np.clip(surf, -60, 40), extent=(-1.5, 1.5, -1.5, 1.5),
                origin="lower", cmap="viridis")
t = np.linspace(0, 2 * np.pi, 400)
ax[1, 1].plot(np.cos(t), np.sin(t), "w--", lw=1)
ax[1, 1].set_title("|H(z)| in dB over the z-plane (IIR LP)")

bu, au = [1.0], [1.0, -2.5, 1.0]
zu, pu, _ = zpk(bu, au)
plot_pole_zero(ax[1, 2], zu, pu, "Unstable example (pole at 2)")

ax[1, 3].semilogy(np.abs(impulse_response(b4, a4, 30)) + 1e-16, label="Butterworth (stable)")
ax[1, 3].semilogy(np.abs(impulse_response(bu, au, 30)), label="a = [1, -2.5, 1] (unstable)")
ax[1, 3].set_title("|h[n]|"); ax[1, 3].set_xlabel("n")
ax[1, 3].grid(True); ax[1, 3].legend()

plt.tight_layout()
out = ROOT / "results" / "phase6_ztransform.png"
plt.savefig(out, dpi=120)
print("Saved:", out)
plt.show()