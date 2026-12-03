"""Export a few built-in sample images to dataset/test_images/.

Run once:  python export_samples.py
These images ship with scikit-image, so no download is needed.
"""
from pathlib import Path

import cv2
import numpy as np
from skimage import data

OUT = Path(__file__).resolve().parent / "dataset" / "test_images"

SAMPLES = {
    "astronaut": data.astronaut,   # RGB portrait-style photo
    "coffee": data.coffee,         # RGB object photo
    "chelsea_cat": data.chelsea,   # RGB animal photo
    "camera": data.camera,         # grayscale cameraman
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, loader in SAMPLES.items():
        img = loader()
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)  # save as 3-channel
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if ok:
            buf.tofile(str(OUT / f"{name}.png"))
            print(f"[saved] {name}.png  shape={img.shape}")
        else:
            print(f"[fail]  {name}")


if __name__ == "__main__":
    main()