"""Phase 3 demo: apply Gaussian, Laplacian and Sobel to a sample image."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.convolution import (apply_kernel, demo_pixel_calculation,
                             get_kernel, sobel_edges, to_display)
from src.image_acquisition import load_image, to_grayscale

ROOT = Path(__file__).resolve().parent
img = to_grayscale(load_image(ROOT / "dataset" / "test_images" / "camera.png"))

blur = apply_kernel(img, "gaussian", size=7, sigma=1.5)
lap = apply_kernel(img, "laplacian")
gx, gy, mag, _ = sobel_edges(img)

# One pixel, step by step
d = demo_pixel_calculation(img, get_kernel("gaussian", 3, 1.0), 100, 100)
print("Patch:\n", d["patch"].round(1))
print("Output pixel (100,100) =", round(d["value"], 3))
print("Original pixel         =", round(img[100, 100], 3))

fig, ax = plt.subplots(2, 3, figsize=(14, 9))
items = [("Original", img), ("Gaussian 7x7, sigma=1.5", blur),
         ("Laplacian", to_display(lap)), ("Sobel Gx", to_display(gx)),
         ("Sobel Gy", to_display(gy)), ("Sobel magnitude", to_display(mag))]
for a, (title, im) in zip(ax.ravel(), items):
    a.imshow(im, cmap="gray"); a.set_title(title); a.axis("off")
plt.tight_layout()
out = ROOT / "results" / "phase3_convolution.png"
plt.savefig(out, dpi=120)
print("Saved:", out)
plt.show()