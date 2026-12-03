"""2D convolution and spatial kernels (Gaussian, Laplacian, Sobel).

Convolution:  g[m,n] = sum_i sum_j h[i,j] * f[m-i, n-j]
Correlation:  g[m,n] = sum_i sum_j h[i,j] * f[m+i, n+j]
Convolution equals correlation with the kernel rotated by 180 degrees.
"""
import numpy as np

# ----------------------------------------------------------------- kernels
LAPLACIAN = np.array([[0, 1, 0],
                      [1, -4, 1],
                      [0, 1, 0]], dtype=np.float64)

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)

SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float64)


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Build a normalized 2D Gaussian kernel (sums to 1)."""
    if size < 1 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer.")
    if sigma <= 0:
        raise ValueError("sigma must be > 0.")
    r = size // 2
    i, j = np.mgrid[-r:r + 1, -r:r + 1]
    k = np.exp(-(i ** 2 + j ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def get_kernel(name: str, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Return a kernel by name: gaussian, laplacian, sobel_x, sobel_y."""
    name = name.lower()
    if name == "gaussian":
        return gaussian_kernel(size, sigma)
    if name == "laplacian":
        return LAPLACIAN.copy()
    if name == "sobel_x":
        return SOBEL_X.copy()
    if name == "sobel_y":
        return SOBEL_Y.copy()
    raise ValueError(f"Unknown kernel: {name}")


# ------------------------------------------------------------- convolution
def _check_inputs(image: np.ndarray, kernel: np.ndarray) -> None:
    if image.ndim != 2:
        raise ValueError("image must be a 2D (grayscale) array.")
    if kernel.ndim != 2:
        raise ValueError("kernel must be 2D.")
    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("kernel dimensions must be odd.")


def correlate2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Sliding-window correlation with zero padding ('same' output size)."""
    _check_inputs(image, kernel)
    f = image.astype(np.float64)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(f, ((ph, ph), (pw, pw)), mode="constant")
    out = np.zeros_like(f)
    H, W = f.shape
    # Instead of looping over every pixel, loop over the kernel entries:
    # each kernel weight multiplies a shifted copy of the whole image.
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + H, j:j + W]
    return out


def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """True 2D convolution = correlation with the kernel flipped 180 degrees."""
    _check_inputs(image, kernel)
    return correlate2d(image, kernel[::-1, ::-1])


def convolve2d_naive(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Pixel-by-pixel convolution, written exactly like the equation.

    Slow (4 nested loops). Used only on small arrays to verify the fast
    version and to teach the formula.
    """
    _check_inputs(image, kernel)
    f = image.astype(np.float64)
    kh, kw = kernel.shape
    a, b = kh // 2, kw // 2
    H, W = f.shape
    out = np.zeros_like(f)
    for m in range(H):
        for n in range(W):
            s = 0.0
            for i in range(-a, a + 1):
                for j in range(-b, b + 1):
                    mm, nn = m - i, n - j
                    if 0 <= mm < H and 0 <= nn < W:   # zero padding
                        s += kernel[i + a, j + b] * f[mm, nn]
            out[m, n] = s
    return out


# --------------------------------------------------------- image helpers
def to_display(arr: np.ndarray) -> np.ndarray:
    """Scale any float array to uint8 [0, 255] for display (min-max)."""
    arr = np.asarray(arr, dtype=np.float64)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return np.zeros(arr.shape, dtype=np.uint8)
    return ((arr - lo) / (hi - lo) * 255).astype(np.uint8)


def apply_kernel(image: np.ndarray, name: str, size: int = 5,
                 sigma: float = 1.0) -> np.ndarray:
    """Convolve a grayscale image with a named kernel (float result)."""
    return convolve2d(image, get_kernel(name, size, sigma))


def sobel_edges(image: np.ndarray):
    """Return (Gx, Gy, magnitude, direction_radians) of a grayscale image."""
    gx = correlate2d(image, SOBEL_X)   # gradient convention: correlation
    gy = correlate2d(image, SOBEL_Y)
    magnitude = np.hypot(gx, gy)
    direction = np.arctan2(gy, gx)
    return gx, gy, magnitude, direction


def demo_pixel_calculation(image: np.ndarray, kernel: np.ndarray,
                           m: int, n: int) -> dict:
    """Show how ONE output pixel of a convolution is computed.

    Returns the image patch, the flipped kernel, the element-wise products
    and their sum, which equals the output pixel value.
    """
    _check_inputs(image, kernel)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image.astype(np.float64), ((ph, ph), (pw, pw)))
    patch = padded[m:m + kh, n:n + kw]          # window centred at (m, n)
    flipped = kernel[::-1, ::-1]
    products = patch * flipped
    return {"patch": patch, "flipped_kernel": flipped,
            "products": products, "value": float(products.sum())}