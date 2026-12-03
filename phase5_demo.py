"""Phase 5 demo: Butterworth IIR on a noisy image, causal vs zero-phase, vs FIR."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.convolution import to_display
from src.fir_filters import apply_fir_separable, design_lowpass_fir
from src.fir_filters import frequency_response as fir_resp
from src.iir_filters import (apply_iir_separable, design_butterworth,
                             design_butterworth_sos, frequency_response,
                             is_stable)
from src.image_acquisition import load_image, to_grayscale
from src.noise_generation import add_gaussian_noise

ROOT = Path(__file__).resolve().parent
img = to_grayscale(load_image(ROOT / "dataset" / "test_images" / "camera.png"))
noisy = add_gaussian_noise(img, sigma=25, seed=42)

order, cutoff = 4, 0.3
b, a = design_butterworth(order, cutoff)
sos = design_butterworth_sos(order, cutoff)
print("b =", b.round(5))
print("a =", a.round(5))
print("Stable:", is_stable(a))

causal = apply_iir_separable(noisy, sos, zero_phase=False)
zero = apply_iir_separable(noisy, sos, zero_phase=True)
hp = apply_iir_separable(img, design_butterworth_sos(order, cutoff, "highpass"),
                         zero_phase=True)
fir = apply_fir_separable(noisy, design_lowpass_fir(21, cutoff))

mse = lambda x, y: float(np.mean((x - y) ** 2))
print("MSE noisy        :", round(mse(noisy, img), 2))
print("MSE IIR causal   :", round(mse(causal, img), 2))
print("MSE IIR zero-phase:", round(mse(zero, img), 2))
print("MSE FIR (21 taps):", round(mse(fir, img), 2))

fig, ax = plt.subplots(2, 4, figsize=(18, 9))
ims = [("Noisy", noisy), ("IIR causal (lfilter)", causal),
       ("IIR zero-phase (filtfilt)", zero), ("FIR 21 taps", fir)]
for a_, (t, im) in zip(ax[0], ims):
    a_.imshow(im, cmap="gray"); a_.set_title(t); a_.axis("off")
ax[1, 0].imshow(to_display(hp), cmap="gray"); ax[1, 0].set_title("IIR high-pass")
ax[1, 0].axis("off")

w, H = frequency_response(b, a)
_, Hf = fir_resp(design_lowpass_fir(21, cutoff))
ax[1, 1].plot(w / np.pi, abs(H), label=f"Butterworth N={order}")
ax[1, 1].plot(w / np.pi, abs(Hf), "--", label="FIR 21 taps")
ax[1, 1].set_title("|H| comparison"); ax[1, 1].grid(True); ax[1, 1].legend()
ax[1, 1].set_xlabel("w / pi")
for n in (2, 4, 8):
    ww, HH = frequency_response(*design_butterworth(n, cutoff))
    ax[1, 2].plot(ww / np.pi, abs(HH), label=f"N={n}")
ax[1, 2].set_title("Effect of order"); ax[1, 2].grid(True); ax[1, 2].legend()
ax[1, 3].plot(noisy[100, :], alpha=0.4, label="noisy")
ax[1, 3].plot(causal[100, :], label="causal")
ax[1, 3].plot(zero[100, :], label="zero-phase")
ax[1, 3].set_title("Row 100 (causal shifts)"); ax[1, 3].legend()
plt.tight_layout()
out = ROOT / "results" / "phase5_iir.png"
plt.savefig(out, dpi=120)
print("Saved:", out)
plt.show()