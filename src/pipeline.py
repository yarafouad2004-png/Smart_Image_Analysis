"""Phase 9: connect all modules into one processing chain.

load -> grayscale -> (noise) -> filter -> features and metrics

cutoff is always normalized so that 1 = Nyquist (same as the FIR/IIR modules).
"""
import numpy as np

from src import convolution as conv
from src import feature_extraction as fe
from src import fir_filters as fir
from src import frequency_analysis as fa
from src import iir_filters as iir
from src import image_acquisition as acq
from src import image_metrics as metrics
from src import noise_generation as noise
from src import z_transform as zt

# Filters whose output is still an image, so MSE/PSNR are meaningful
SMOOTHERS = ("gaussian", "fir_lowpass", "iir_lowpass", "fft_lowpass")
# Filters whose output is detail/edges (signed values or gradient strength)
DETAIL = ("laplacian", "sobel", "fir_highpass", "iir_highpass", "fft_highpass")
FILTERS = SMOOTHERS + DETAIL
NOISE_TYPES = ("none", "gaussian", "salt_pepper")


def load_grayscale(path, max_side=512):
    """Load an image file and return a float grayscale array."""
    rgb = acq.load_image(path)
    return acq.to_grayscale(acq.resize_keep_aspect(rgb, max_side))


def add_noise(image, kind="none", sigma=20.0, amount=0.05, seed=42):
    """Return a noisy copy of the image (fixed seed = repeatable results)."""
    if kind == "none":
        return image.copy()
    if kind == "gaussian":
        return noise.add_gaussian_noise(image, sigma, seed)
    if kind == "salt_pepper":
        return noise.add_salt_pepper_noise(image, amount, seed)
    raise ValueError(f"Unknown noise type: {kind}")


def _reflect_filter(image, pad, function):
    """Mirror the borders, filter, then crop (avoids dark zero-padded edges)."""
    padded = np.pad(image, pad, mode="reflect")
    return function(padded)[pad:-pad, pad:-pad]


def apply_filter(image, method, cutoff=0.3, num_taps=21, order=4, sigma=1.0):
    """Apply one filter and return the raw float result."""
    if method == "gaussian":
        return _reflect_filter(
            image, 2, lambda x: conv.apply_kernel(x, "gaussian", 5, sigma))
    if method == "laplacian":
        return _reflect_filter(
            image, 1, lambda x: conv.apply_kernel(x, "laplacian"))
    if method == "sobel":
        return _reflect_filter(image, 1, lambda x: conv.sobel_edges(x)[2])
    if method in ("fir_lowpass", "fir_highpass"):
        h = fir.get_fir(method.split("_")[1], num_taps, cutoff)
        return _reflect_filter(
            image, num_taps // 2, lambda x: fir.apply_fir_separable(x, h))
    if method in ("iir_lowpass", "iir_highpass"):
        sos = iir.design_butterworth_sos(order, cutoff, method.split("_")[1])
        # forward-backward filtering: no shift, effective gain is |H|^2
        return iir.apply_iir_separable(image, sos, zero_phase=True)
    if method in ("fft_lowpass", "fft_highpass"):
        # frequency module uses cycles/pixel: Nyquist = 0.5
        low, high = fa.split_frequencies(image, cutoff / 2)
        return low if method == "fft_lowpass" else high
    raise ValueError(f"Unknown filter: {method}")


def filter_analysis(method, cutoff=0.3, num_taps=21, order=4):
    """Z-domain description of an FIR/IIR filter; None for other filters."""
    family, _, kind = method.partition("_")
    if family == "fir":
        b, a = fir.get_fir(kind, num_taps, cutoff), np.array([1.0])
    elif family == "iir":
        b, a = iir.design_butterworth(order, cutoff, kind)
    else:
        return None
    zeros, poles, _ = zt.zpk(b, a)
    report = zt.stability_report(b, a)
    return {"b": b, "a": a, "zeros": zeros, "poles": poles,
            "stable": report["stable"], "max_radius": report["max_radius"],
            "H": zt.transfer_function_string(b, a, max_terms=6)}


def run_pipeline(image, method, noise_type="none", cutoff=0.3,
                 num_taps=21, order=4):
    """Run the full chain on a grayscale image and collect the results."""
    original = np.asarray(image, dtype=np.float64)
    if original.ndim != 2 or min(original.shape) < 32:
        raise ValueError("Need a grayscale image of at least 32x32 pixels.")
    noisy = add_noise(original, noise_type)
    raw = apply_filter(noisy, method, cutoff, num_taps, order)

    result = {
        "original": original,
        "noisy": noisy,
        "features_original": fe.extract_features(original),
        "analysis": filter_analysis(method, cutoff, num_taps, order),
        "features_output": None,
        "metrics": None,
    }
    if method in SMOOTHERS:
        output = np.clip(raw, 0, 255)
        result["output"] = output
        result["features_output"] = fe.extract_features(output)
        result["metrics"] = {
            "mse_before": metrics.mse(original, noisy),
            "psnr_before": metrics.psnr(original, noisy),
            "mse_after": metrics.mse(original, output),
            "psnr_after": metrics.psnr(original, output),
        }
    else:
        # signed detail values are rescaled to 0..255 for display only
        result["output"] = conv.to_display(raw)
    return result