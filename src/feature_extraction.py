"""Phase 8: measurable features of a grayscale image (values 0..255)."""
import numpy as np
from scipy import ndimage

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


def _check_image(image):
    """Return the image as float64; reject non-2D or out-of-range input."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("Expected a non-empty 2D grayscale image.")
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 255:
        raise ValueError("Pixel values must be in the range 0..255.")
    return image


def histogram(image):
    """h[k] = number of pixels with intensity k, k = 0..255."""
    levels = np.rint(_check_image(image)).astype(np.int64)
    return np.bincount(levels.ravel(), minlength=256)


def pixel_distribution(image):
    """p[k] = h[k] / (M*N): probability of each intensity."""
    h = histogram(image)
    return h / h.sum()


def edge_magnitude(image):
    """Sobel gradient magnitude G = sqrt(Gx^2 + Gy^2)."""
    f = _check_image(image)
    gx = ndimage.convolve(f, SOBEL_X, mode="reflect")
    gy = ndimage.convolve(f, SOBEL_Y, mode="reflect")
    return np.hypot(gx, gy)


def edge_map(image, threshold=100.0):
    """True where the gradient magnitude exceeds the threshold."""
    if threshold < 0:
        raise ValueError("threshold must be non-negative.")
    return edge_magnitude(image) > threshold


def extract_features(image, threshold=100.0):
    """Return the main statistical and edge features as a dictionary."""
    f = _check_image(image)
    low, high = f.min(), f.max()
    michelson = (high - low) / (high + low) if high + low > 0 else 0.0
    return {
        "mean": float(f.mean()),                 # average brightness
        "std": float(f.std()),                   # spread of intensities
        "min": float(low),
        "max": float(high),
        "rms_contrast": float(f.std() / 255),    # std normalised to 0..1
        "michelson_contrast": float(michelson),  # uses only the two extremes
        "edge_density": float(edge_map(f, threshold).mean()),  # edge fraction
    }