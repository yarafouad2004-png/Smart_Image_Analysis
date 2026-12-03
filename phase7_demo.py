import os

import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from src import frequency_analysis as fa

CUTOFF = 0.08  # cycles/pixel

img = data.camera().astype(float)
F = fa.spectrum(img)
low_i, _ = fa.split_frequencies(img, CUTOFF, "ideal")
low_g, high_g = fa.split_frequencies(img, CUTOFF, "gaussian")

fig, ax = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
panels = [
    (img, "Original"),
    (fa.magnitude_spectrum(F), "Magnitude (linear)"),
    (fa.log_magnitude(F), "Log magnitude (shifted)"),
    (fa.log_magnitude(np.fft.fft2(img)), "Log magnitude (not shifted)"),
    (low_i, "Ideal low-pass (ringing)"),
    (low_g, "Gaussian low-pass"),
    (high_g, "Gaussian high-pass"),
]
for a, (im, title) in zip(ax.flat, panels):
    a.imshow(im, cmap="gray")
    a.set_title(title)
    a.axis("off")

# DTFT (continuous curve) vs DFT (samples) for one image row segment
x = img[256, 200:216] - img[256, 200:216].mean()
w = np.linspace(0, 2 * np.pi, 600)
k = np.arange(x.size)
last = ax[1, 3]
last.plot(w / np.pi, np.abs(fa.dtft_1d(x, w)), label="DTFT")
last.plot(2 * k / x.size, np.abs(np.fft.fft(x)), "o", label="DFT samples")
last.set_xlabel("w / pi")
last.set_title("DTFT vs DFT")
last.legend()

print(f"Low-frequency energy ratio: {fa.low_frequency_energy_ratio(img, CUTOFF):.4f}")
os.makedirs("results", exist_ok=True)
fig.savefig("results/phase7_frequency.png", dpi=120)
plt.show()