import numpy as np
import pytest
from scipy import signal

from src.convolution import convolve2d
from src.fir_filters import (apply_fir_separable, convolve1d_manual,
                             design_fir_scipy, design_highpass_fir,
                             design_lowpass_fir, frequency_response,
                             impulse_response, separable_kernel)
from src.noise_generation import add_gaussian_noise, add_salt_pepper_noise

rng = np.random.default_rng(1)


def test_manual_conv1d_matches_numpy():
    x = rng.random(30); h = rng.random(7)
    assert np.allclose(convolve1d_manual(x, h), np.convolve(x, h))


def test_lowpass_matches_scipy_firwin():
    ours = design_lowpass_fir(21, 0.3)
    ref = design_fir_scipy(21, 0.3, "lowpass")
    assert np.allclose(ours, ref, atol=1e-10)


def test_lowpass_dc_gain_one_and_symmetric():
    h = design_lowpass_fir(31, 0.4)
    assert h.sum() == pytest.approx(1.0)
    assert np.allclose(h, h[::-1])            # symmetric -> linear phase


def test_highpass_blocks_dc_passes_nyquist():
    h = design_highpass_fir(31, 0.4)
    _, H = frequency_response(h)
    assert abs(H[0]) < 1e-10                  # DC removed
    assert abs(H[-1]) == pytest.approx(1.0, abs=0.05)


def test_lowpass_frequency_response_shape():
    h = design_lowpass_fir(41, 0.3)
    w, H = frequency_response(h)
    assert abs(H[0]) == pytest.approx(1.0)
    assert abs(H[np.argmin(abs(w - 0.8 * np.pi))]) < 0.02   # stopband


def test_frequency_response_matches_scipy_freqz():
    h = design_lowpass_fir(21, 0.3)
    w, H = frequency_response(h, 256)
    _, H_ref = signal.freqz(h, worN=w)
    assert np.allclose(H, H_ref)


def test_impulse_response_equals_coefficients():
    h = design_lowpass_fir(15, 0.5)
    assert np.allclose(impulse_response(h), h)


def test_separable_equals_2d_convolution():
    img = rng.random((24, 30)); h = design_lowpass_fir(7, 0.4)
    assert np.allclose(apply_fir_separable(img, h),
                       convolve2d(img, separable_kernel(h)))


def test_lowpass_keeps_constant_image_interior():
    img = np.full((40, 40), 80.0); h = design_lowpass_fir(9, 0.4)
    out = apply_fir_separable(img, h)
    assert np.allclose(out[6:-6, 6:-6], 80.0)


def test_invalid_design_inputs():
    with pytest.raises(ValueError):
        design_lowpass_fir(20, 0.3)           # even taps
    with pytest.raises(ValueError):
        design_lowpass_fir(21, 1.2)           # cutoff out of range


def test_noise_functions():
    img = np.full((100, 100), 128.0)
    g = add_gaussian_noise(img, 10, seed=0)
    assert abs(g.mean() - 128) < 1 and 8 < g.std() < 12
    sp = add_salt_pepper_noise(img, 0.1, seed=0)
    frac = np.mean((sp == 0) | (sp == 255))
    assert 0.08 < frac < 0.12
    with pytest.raises(ValueError):
        add_salt_pepper_noise(img, 2.0)