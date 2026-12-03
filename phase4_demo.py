"""Phase 4 demo: FIR low/high-pass on a noisy image + frequency response."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.convolution import to_display
from src.fir_filters import (apply_fir_separable, frequency_response,
                             get_fir, impulse_response)
from src.image_acquisition import load_image, to_grayscale
from src.noise_generation import add_gaussian_noise

ROOT = Path(__file__).resolve().parent
img = to_grayscale(load_image(ROOT / "dataset" / "test_images" / "camera.png"))
noisy = add_gaussian_noise(img, sigma=25, seed=42)

h_lp = get_fir("lowpass", 21, 0.3)
h_hp = get_fir("highpass", 21, 0.3)
den = apply_fir_separable(noisy, h_lp)
edges = apply_fir_separable(img, h_hp)

mse = lambda a, b: float(np.mean((a - b) ** 2))
print("MSE noisy vs clean   :", round(mse(noisy, img), 2))
print("MSE denoised vs clean:", round(mse(den, img), 2))
print("First 5 coefficients :", h_lp[:5].round(5))

fig, ax = plt.subplots(2, 3, figsize=(15, 9))
ax[0, 0].imshow(img, cmap="gray"); ax[0, 0].set_title("Original")
ax[0, 1].imshow(noisy, cmap="gray"); ax[0, 1].set_title("Noisy (sigma=25)")
ax[0, 2].imshow(den, cmap="gray"); ax[0, 2].set_title("FIR low-pass (21 taps)")
ax[1, 0].imshow(to_display(edges), cmap="gray"); ax[1, 0].set_title("FIR high-pass")
for a in ax[0]: a.axis("off")
ax[1, 0].axis("off")

w, H1 = frequency_response(h_lp); _, H2 = frequency_response(h_hp)
ax[1, 1].plot(w / np.pi, abs(H1), label="Low-pass")
ax[1, 1].plot(w / np.pi, abs(H2), label="High-pass")
ax[1, 1].set_title("Frequency response |H|"); ax[1, 1].set_xlabel("w / pi")
ax[1, 1].grid(True); ax[1, 1].legend()
ax[1, 2].stem(impulse_response(h_lp)); ax[1, 2].set_title("Impulse response h[k]")
plt.tight_layout()
out = ROOT / "results" / "phase4_fir.png"
plt.savefig(out, dpi=120)
print("Saved:", out)
plt.show()