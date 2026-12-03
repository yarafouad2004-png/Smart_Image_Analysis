import numpy as np
import pytest
from scipy import signal

from src.fir_filters import design_highpass_fir, design_lowpass_fir
from src.iir_filters import design_butterworth, impulse_response
from src.z_transform import (evaluate_H, stability_report,
                             transfer_function_string, zpk, ztransform_at)

rng = np.random.default_rng(3)

FILTERS = {
    "fir_lowpass": (design_lowpass_fir(21, 0.3), [1.0]),
    "fir_highpass": (design_highpass_fir(21, 0.3), [1.0]),
    "iir_lowpass": design_butterworth(4, 0.3),
    "iir_highpass": design_butterworth(4, 0.3, "highpass"),
}


def test_ztransform_known_value():
    # X(2) = 1 + 2/2 + 3/4 = 2.75
    assert ztransform_at([1, 2, 3], 2.0) == pytest.approx(2.75)


def test_geometric_series_roc():
    # x[n] = 0.5^n  ->  X(z) = 1 / (1 - 0.5/z) for |z| > 0.5
    x = 0.5 ** np.arange(200)
    assert ztransform_at(x, 2.0) == pytest.approx(1 / (1 - 0.5 / 2.0))


@pytest.mark.parametrize("name", list(FILTERS))
def test_evaluate_H_matches_freqz(name):
    b, a = FILTERS[name]
    w = np.linspace(0, np.pi, 200)
    _, H_ref = signal.freqz(b, a, worN=w)
    assert np.allclose(evaluate_H(b, a, np.exp(1j * w)), H_ref)


@pytest.mark.parametrize("name", list(FILTERS))
def test_zpk_reconstructs_response(name):
    b, a = FILTERS[name]
    zeros, poles, k = zpk(b, a)
    z = np.exp(1j * np.linspace(0, np.pi, 200))
    H_zpk = (k * np.prod(z[:, None] - zeros, axis=1)
             / np.prod(z[:, None] - poles, axis=1))
    assert np.allclose(H_zpk, evaluate_H(b, a, z), atol=1e-6, rtol=1e-6)


def test_butterworth_zeros_location():
    zl, _, _ = zpk(*design_butterworth(4, 0.3, "lowpass"))
    zh, _, _ = zpk(*design_butterworth(4, 0.3, "highpass"))
    assert len(zl) == 4 and np.all(np.abs(zl + 1) < 0.01)   # at z = -1
    assert len(zh) == 4 and np.all(np.abs(zh - 1) < 0.01)   # at z = +1


def test_fir_poles_origin_and_reciprocal_zeros():
    h = design_lowpass_fir(21, 0.3)
    zeros, poles, _ = zpk(h, [1.0])
    assert len(poles) == 20 and np.all(np.abs(poles) < 1e-12)
    assert stability_report(h, [1.0])["stable"]
    # symmetric h (linear phase): if z0 is a zero then 1/z0 is a zero
    for z0 in zeros[(np.abs(zeros) > 1e-2) & (np.abs(zeros) < 1e2)]:
        assert np.min(np.abs(zeros - 1 / z0)) < 1e-4


def test_stability_report():
    ok = stability_report(*design_butterworth(4, 0.3))
    assert ok["stable"] and 0 < ok["max_radius"] < 1 and ok["margin"] > 0
    bad = stability_report([1.0], [1.0, -2.5, 1.0])    # poles at 2 and 0.5
    assert not bad["stable"]
    assert bad["max_radius"] == pytest.approx(2.0)
    assert bad["margin"] < 0


def test_unstable_impulse_response_grows():
    h = impulse_response([1.0], [1.0, -2.5, 1.0], 30)
    assert abs(h[-1]) > 1e6


def test_transfer_function_string():
    s = transfer_function_string([1.0, 0.5], [1.0, -0.2])
    assert "z^-1" in s and "0.5000" in s and "0.2000" in s and "/" in s
    assert "/" not in transfer_function_string([1.0, 0.5], [1.0])  # FIR


def test_convolution_property():
    # y = h * x  <=>  Y(z) = H(z) X(z)
    h = design_lowpass_fir(21, 0.3)
    x = rng.random(30)
    y = np.convolve(x, h)
    z0 = 1.3 + 0.4j
    assert ztransform_at(y, z0) == pytest.approx(
        evaluate_H(h, [1.0], z0) * ztransform_at(x, z0))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        zpk([1.0], [0.0, 1.0])          # a[0] = 0
    with pytest.raises(ValueError):
        zpk([], [1.0])
    with pytest.raises(ValueError):
        ztransform_at([1, 2], 0)