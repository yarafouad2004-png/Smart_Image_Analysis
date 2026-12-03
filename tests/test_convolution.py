import numpy as np
import pytest
from scipy import signal

from src.convolution import (LAPLACIAN, SOBEL_X, convolve2d, convolve2d_naive,
                             correlate2d, demo_pixel_calculation,
                             gaussian_kernel, sobel_edges, to_display)

rng = np.random.default_rng(0)


def test_matches_scipy_convolve():
    img = rng.random((20, 25))
    k = rng.random((3, 5))
    expected = signal.convolve2d(img, k, mode="same", boundary="fill")
    assert np.allclose(convolve2d(img, k), expected)


def test_matches_scipy_correlate():
    img = rng.random((15, 15))
    k = rng.random((3, 3))
    expected = signal.correlate2d(img, k, mode="same", boundary="fill")
    assert np.allclose(correlate2d(img, k), expected)


def test_naive_equals_fast():
    img = rng.random((8, 9))
    k = rng.random((3, 3))
    assert np.allclose(convolve2d_naive(img, k), convolve2d(img, k))


def test_identity_kernel():
    img = rng.random((10, 10))
    ident = np.zeros((3, 3)); ident[1, 1] = 1
    assert np.allclose(convolve2d(img, ident), img)


def test_impulse_response_is_kernel():
    # Convolving a unit impulse returns the kernel itself.
    img = np.zeros((7, 7)); img[3, 3] = 1
    k = rng.random((3, 3))
    out = convolve2d(img, k)
    assert np.allclose(out[2:5, 2:5], k)


def test_gaussian_sums_to_one_and_symmetric():
    g = gaussian_kernel(7, 1.5)
    assert g.sum() == pytest.approx(1.0)
    assert np.allclose(g, g.T) and np.allclose(g, g[::-1, ::-1])


def test_gaussian_preserves_constant_image_interior():
    img = np.full((20, 20), 100.0)
    out = convolve2d(img, gaussian_kernel(5, 1.0))
    assert np.allclose(out[3:-3, 3:-3], 100.0)


def test_laplacian_zero_on_constant_image():
    out = convolve2d(np.full((10, 10), 50.0), LAPLACIAN)
    assert np.allclose(out[1:-1, 1:-1], 0.0)


def test_sobel_detects_vertical_edge():
    img = np.zeros((10, 10)); img[:, 5:] = 255
    gx, gy, mag, _ = sobel_edges(img)
    assert np.all(mag[2:-2, 4] > 0) and np.allclose(gy[2:-2, 2:-2], 0)
    assert mag[5, 1] == pytest.approx(0)     # flat region -> no edge


def test_conv_vs_corr_differ_for_asymmetric_kernel():
    img = rng.random((10, 10))
    assert not np.allclose(convolve2d(img, SOBEL_X), correlate2d(img, SOBEL_X))
    assert np.allclose(convolve2d(img, SOBEL_X), -correlate2d(img, SOBEL_X))


def test_demo_pixel_matches_full_convolution():
    img = rng.random((8, 8)); k = rng.random((3, 3))
    d = demo_pixel_calculation(img, k, 4, 4)
    assert d["value"] == pytest.approx(convolve2d(img, k)[4, 4])


def test_input_validation():
    with pytest.raises(ValueError):
        convolve2d(np.zeros((5, 5, 3)), np.ones((3, 3)))
    with pytest.raises(ValueError):
        convolve2d(np.zeros((5, 5)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        gaussian_kernel(4, 1.0)


def test_to_display_range():
    out = to_display(np.array([[-5.0, 0.0], [5.0, 10.0]]))
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255