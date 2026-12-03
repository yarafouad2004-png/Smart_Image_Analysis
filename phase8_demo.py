import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage import data

from src import feature_extraction as fe
from src import image_metrics as im

img = data.camera().astype(float)

# Gaussian noise (fixed seed so results repeat), then Gaussian smoothing
rng = np.random.default_rng(42)
noisy = np.clip(img + rng.normal(0, 20, img.shape), 0, 255)
denoised = ndimage.gaussian_filter(noisy, sigma=1)

for name, value in fe.extract_features(img).items():
    print(f"{name:20s} {value:.4f}")
for name, test in (("noisy", noisy), ("denoised", denoised)):
    print(f"{name:9s} MSE = {im.mse(img, test):8.2f}  PSNR = {im.psnr(img, test):.2f} dB")

fig, ax = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
panels = [(img, "Original"), (noisy, "Noisy"), (denoised, "Denoised"),
          (fe.edge_magnitude(img), "Sobel magnitude"),
          (fe.edge_map(img), "Edge map (T = 100)")]
for a, (picture, title) in zip(ax.flat, panels):
    a.imshow(picture, cmap="gray")
    a.set_title(title)
    a.axis("off")

ax[1, 2].bar(np.arange(256), fe.histogram(img), width=1)
ax[1, 2].set_title("Histogram")
ax[1, 2].set_xlabel("Intensity")
ax[1, 2].set_ylabel("Pixels")

os.makedirs("results", exist_ok=True)
fig.savefig("results/phase8_features.png", dpi=120)
plt.show()