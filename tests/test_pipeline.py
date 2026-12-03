import cv2
import numpy as np
import pytest

from src import pipeline
from src.image_acquisition import ImageError

y, x = np.mgrid[0:64, 0:80]
IMG = 128 + 60 * np.sin(2 * np.pi * x / 40) + 40 * np.cos(2 * np.pi * y / 32)


@pytest.mark.parametrize("method", pipeline.FILTERS)
def test_every_filter_runs(method):
    result = pipeline.run_pipeline(IMG, method)
    out = result["output"]
    assert out.shape == IMG.shape and np.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 255
    assert (result["metrics"] is not None) == (method in pipeline.SMOOTHERS)


@pytest.mark.parametrize("method", pipeline.SMOOTHERS)
def test_smoothing_reduces_gaussian_noise(method):
    m = pipeline.run_pipeline(IMG, method, "gaussian")["metrics"]
    assert m["psnr_after"] > m["psnr_before"]


@pytest.mark.parametrize("method", ["fir_lowpass", "iir_lowpass"])
def test_flat_image_keeps_its_borders(method):
    flat = np.full((48, 48), 100.0)
    assert np.allclose(pipeline.apply_filter(flat, method), 100)


def test_analysis_only_for_fir_and_iir():
    assert pipeline.filter_analysis("iir_lowpass")["stable"]
    assert pipeline.filter_analysis("fir_highpass")["max_radius"] == 0
    assert pipeline.filter_analysis("gaussian") is None


def test_load_grayscale(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(cv2.imencode(".png", np.zeros((600, 900, 3), np.uint8))[1])
    assert pipeline.load_grayscale(path).shape == (341, 512)


def test_invalid_inputs(tmp_path):
    with pytest.raises(ImageError):
        pipeline.load_grayscale(tmp_path / "missing.png")
    with pytest.raises(ValueError):
        pipeline.run_pipeline(IMG, "median")
    with pytest.raises(ValueError):
        pipeline.run_pipeline(IMG, "gaussian", "poisson")
    with pytest.raises(ValueError):
        pipeline.run_pipeline(np.zeros((8, 8)), "gaussian")