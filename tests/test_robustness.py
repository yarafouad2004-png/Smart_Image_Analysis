"""Phase 11: edge cases and bad inputs through the whole pipeline."""
import cv2
import numpy as np
import pytest

from src import image_acquisition as acq
from src import pipeline

RNG = np.random.default_rng(0)


def write_image(path, array):
    """Save an image in a way that also works with non-English Windows paths."""
    ok, buffer = cv2.imencode(path.suffix, array)
    assert ok
    path.write_bytes(buffer.tobytes())
    return path


@pytest.mark.parametrize("value", [0, 1, 128, 254, 255])
@pytest.mark.parametrize("method", pipeline.FILTERS)
def test_flat_images(value, method):
    gray = acq.to_grayscale(np.full((40, 40, 3), value, np.uint8))
    for noise in pipeline.NOISE_TYPES:
        out = pipeline.run_pipeline(gray, method, noise)["output"]
        assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 255


@pytest.mark.parametrize("shape", [(32, 32), (33, 57), (200, 32)])
def test_odd_and_small_shapes(shape):
    image = RNG.integers(0, 256, shape).astype(float)
    for method in pipeline.FILTERS:
        out = pipeline.run_pipeline(image, method, order=8, num_taps=61)
        assert out["output"].shape == shape


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_gray_color_and_transparent_files(tmp_path, channels):
    array = RNG.integers(0, 256, (50, 60, channels)).astype(np.uint8)
    path = write_image(tmp_path / "image.png", array)
    assert pipeline.load_grayscale(path).shape == (50, 60)


def test_arabic_file_name(tmp_path):
    path = write_image(tmp_path / "صورة تجربة.jpg", np.zeros((40, 40), np.uint8))
    assert pipeline.load_grayscale(path).shape == (40, 40)


@pytest.mark.parametrize("name, content", [
    ("broken.png", b"this is not an image"),
    ("empty.jpg", b""),
    ("notes.txt", b"hello"),
])
def test_bad_files_give_a_clear_error(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises((acq.ImageError, cv2.error)) as info:
        pipeline.load_grayscale(path)
    assert info.type is acq.ImageError


def test_very_wide_image_is_rejected(tmp_path):
    path = write_image(tmp_path / "wide.png", np.zeros((40, 2000), np.uint8))
    with pytest.raises(ValueError):
        pipeline.run_pipeline(pipeline.load_grayscale(path), "gaussian")


@pytest.mark.parametrize("cutoff", [0.0, 1.0, -0.2])
@pytest.mark.parametrize("method", ["fir_lowpass", "iir_lowpass"])
def test_invalid_cutoff(method, cutoff):
    with pytest.raises(ValueError):
        pipeline.apply_filter(np.zeros((40, 40)), method, cutoff)