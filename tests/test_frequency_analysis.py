import numpy as np
import pytest

from src import frequency_analysis as fa

IMG = np.random.default_rng(0).random((16, 12)) * 255


def test_manual_dft_matches_fft():
    assert np.allclose(fa.dft2_manual(IMG), np.fft.fft2(IMG))


def test_dft_is_sampled_dtft():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    w = 2 * np.pi * np.arange(4) / 4
    assert np.allclose(fa.dtft_1d(x, w), np.fft.fft(x))


def test_dc_is_at_centre():
    F = fa.spectrum(IMG)
    assert np.isclose(F[8, 6], IMG.sum())


@pytest.mark.parametrize("kind", ["ideal", "gaussian"])
def test_low_plus_high_is_original(kind):
    low, high = fa.split_frequencies(IMG, 0.15, kind)
    assert np.allclose(low + high, IMG)


def test_constant_image_has_no_high_frequencies():
    low, high = fa.split_frequencies(np.full((9, 11), 80.0), 0.1)
    assert np.allclose(low, 80) and np.allclose(high, 0)


def test_cosine_peaks():
    n = np.arange(64)
    img = np.tile(np.cos(2 * np.pi * 8 * n / 64), (64, 1))
    mag = fa.magnitude_spectrum(fa.spectrum(img))
    peaks = np.argwhere(mag > 0.5 * mag.max())
    assert peaks.tolist() == [[32, 24], [32, 40]]


def test_energy_ratio():
    assert fa.low_frequency_energy_ratio(np.full((8, 8), 5.0), 0.1) == 0.0
    assert np.isclose(fa.low_frequency_energy_ratio(IMG, 1.0), 1.0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        fa.spectrum(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        fa.lowpass_mask((8, 8), 0)
    with pytest.raises(ValueError):
        fa.lowpass_mask((8, 8), 0.1, "box")