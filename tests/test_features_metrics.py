import numpy as np
import pytest
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio

from src import feature_extraction as fe
from src import image_metrics as im

rng = np.random.default_rng(0)
A = rng.integers(0, 256, (20, 30)).astype(np.uint8)
B = rng.integers(0, 256, (20, 30)).astype(np.uint8)


def test_histogram_counts_all_pixels():
    h = fe.histogram(A)
    assert h.size == 256 and h.sum() == A.size
    assert np.isclose(fe.pixel_distribution(A).sum(), 1)


def test_constant_image():
    f = fe.extract_features(np.full((10, 10), 50))
    assert f["mean"] == 50 and f["std"] == 0
    assert f["michelson_contrast"] == 0 and f["edge_density"] == 0


def test_black_image_does_not_divide_by_zero():
    assert fe.extract_features(np.zeros((5, 5)))["michelson_contrast"] == 0


def test_vertical_step_edge():
    img = np.zeros((10, 10))
    img[:, 5:] = 255
    edges = fe.edge_map(img)
    assert edges[:, 4:6].all() and edges.sum() == 20
    assert np.isclose(fe.extract_features(img)["edge_density"], 0.2)


def test_metrics_match_skimage():
    assert np.isclose(im.mse(A, B), mean_squared_error(A, B))
    assert np.isclose(im.psnr(A, B),
                      peak_signal_noise_ratio(A, B, data_range=255))


def test_uint8_does_not_wrap():
    assert im.mse(np.uint8([[0]]), np.uint8([[255]])) == 255 ** 2


def test_identical_images():
    assert im.mse(A, A) == 0 and im.psnr(A, A) == float("inf")


def test_invalid_inputs():
    with pytest.raises(ValueError):
        fe.histogram(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        fe.histogram(np.full((4, 4), 300))
    with pytest.raises(ValueError):
        fe.edge_map(A, -1)
    with pytest.raises(ValueError):
        im.mse(A, A[:5])