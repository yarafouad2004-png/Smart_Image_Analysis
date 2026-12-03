import numpy as np
import pytest

from src.image_acquisition import (ImageError, decode_image_bytes, image_info,
                                   load_image, resize_keep_aspect,
                                   to_grayscale, validate_image)


def test_grayscale_formula_pure_colors():
    red = np.zeros((1, 1, 3), dtype=np.uint8); red[..., 0] = 255
    green = np.zeros((1, 1, 3), dtype=np.uint8); green[..., 1] = 255
    blue = np.zeros((1, 1, 3), dtype=np.uint8); blue[..., 2] = 255
    assert to_grayscale(red)[0, 0] == pytest.approx(0.299 * 255)
    assert to_grayscale(green)[0, 0] == pytest.approx(0.587 * 255)
    assert to_grayscale(blue)[0, 0] == pytest.approx(0.114 * 255)


def test_grayscale_white_is_255():
    white = np.full((4, 4, 3), 255, dtype=np.uint8)
    assert np.allclose(to_grayscale(white), 255.0)


def test_grayscale_shape():
    img = np.random.randint(0, 256, (10, 20, 3), dtype=np.uint8)
    assert to_grayscale(img).shape == (10, 20)


def test_resize_keeps_aspect_ratio():
    img = np.zeros((1000, 500, 3), dtype=np.uint8)
    out = resize_keep_aspect(img, max_side=200)
    assert out.shape[:2] == (200, 100)


def test_resize_small_image_unchanged():
    img = np.zeros((50, 60, 3), dtype=np.uint8)
    assert resize_keep_aspect(img, 512) is img


def test_invalid_inputs():
    with pytest.raises(ImageError):
        validate_image(np.zeros((0, 0)))
    with pytest.raises(ImageError):
        validate_image(np.zeros((5, 5, 4)))
    with pytest.raises(ImageError):
        decode_image_bytes(b"not an image")
    with pytest.raises(ImageError):
        load_image("does_not_exist.png")


def test_image_info():
    info = image_info(np.zeros((8, 6, 3), dtype=np.uint8))
    assert info["height"] == 8 and info["width"] == 6 and info["channels"] == 3