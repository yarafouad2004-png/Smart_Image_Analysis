"""Image acquisition: load, validate, resize and convert images.

An image is a 2D discrete signal f[m, n]; a color image has 3 such signals
(R, G, B). Everything downstream in the project works on these arrays.
"""
from pathlib import Path

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class ImageError(Exception):
    """Raised when an image cannot be loaded or is invalid."""


def load_image(path) -> np.ndarray:
    """Load an image from disk as an RGB uint8 array of shape (H, W, 3)."""
    path = Path(path)
    if not path.exists():
        raise ImageError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ImageError(f"Unsupported file type: {path.suffix}")

    # np.fromfile + imdecode (instead of cv2.imread) also works with
    # non-ASCII Windows paths.
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
          raise ImageError(f"File is empty: {path.name}")
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImageError(f"File is not a valid image: {path.name}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_image_bytes(raw: bytes) -> np.ndarray:
    """Decode an uploaded image (bytes) to RGB. Used by the Streamlit upload."""
    if not raw:
        raise ImageError("Empty file.")
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImageError("The uploaded file is not a valid image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def validate_image(img: np.ndarray) -> None:
    """Check that img is a non-empty 2D (gray) or 3-channel (RGB) array."""
    if not isinstance(img, np.ndarray):
        raise ImageError("Image must be a NumPy array.")
    if img.size == 0:
        raise ImageError("Image is empty.")
    if img.ndim == 2:
        return
    if img.ndim == 3 and img.shape[2] == 3:
        return
    raise ImageError(f"Unexpected image shape: {img.shape}")


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert RGB to grayscale: Y = 0.299 R + 0.587 G + 0.114 B.

    Returns a float64 array in [0, 255]. If img is already 2D it is
    returned as float64 unchanged.
    """
    validate_image(img)
    img = img.astype(np.float64)
    if img.ndim == 2:
        return img
    weights = np.array([0.299, 0.587, 0.114])
    return img @ weights  # (H, W, 3) @ (3,) -> (H, W)


def resize_keep_aspect(img: np.ndarray, max_side: int = 512) -> np.ndarray:
    """Shrink img so its longest side is at most max_side pixels.

    Smaller images are returned unchanged. Large images make the manual
    convolution slow, so the app resizes them first.
    """
    validate_image(img)
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / longest
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def image_info(img: np.ndarray) -> dict:
    """Return basic facts about an image (for display in the dashboard)."""
    validate_image(img)
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    return {
        "height": h,
        "width": w,
        "channels": channels,
        "dtype": str(img.dtype),
        "total_pixels": h * w,
        "min_value": float(img.min()),
        "max_value": float(img.max()),
    }


def list_images(folder) -> list:
    """List supported image files in a folder (sorted)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in SUPPORTED_EXTENSIONS)
