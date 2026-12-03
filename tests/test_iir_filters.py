import numpy as np
import pytest
from scipy import signal

from src.fir_filters import apply_fir_separable, design_lowpass_fir
from src.iir_filters import (apply_iir_separable, design_butterworth,
                             design_butterworth_sos, difference_equation_manual,
                             frequency_response, impulse_response, is_stable,
                             poles_and_zeros)

rng = np.random.default_rng(2)


def test_manual_difference_equation_matches_lfilter():
    b, a = design_butterworth(4, 0.3)
    x = rng.random(60)
    assert np.allclose(difference_equation_manual(b, a, x),
                       signal.lfilter(b, a, x))


def test_frequency_response_matches_scipy_freqz():
    b, a = design_butterworth(3, 0.4)
    w, H = frequency_response(b, a, 256)
    _, H_ref = signal.freqz(b, a, worN=w)
    assert np.allclose(H, H_ref)


def test_lowpass_dc_gain_one_and_minus3db_at_cutoff():
    b, a = design_butterworth(5, 0.3)
    w, H = frequency_response(b, a, 2001)
    assert abs(H[0]) == pytest.approx(1.0)
    idx = np.argmin(abs(w - 0.3 * np.pi))
    assert abs(H[idx]) == pytest.approx(1 / np.sqrt(2), abs=0.01)


def test_highpass_blocks_dc():
    b, a = design_butterworth(4, 0.3, "highpass")
    _, H = frequency_response(b, a)
    assert abs(H[0]) < 1e-6 and abs(H[-1]) == pytest.approx(1.0, abs=0.01)


def test_higher_order_is_sharper():
    w, H2 = frequency_response(*design_butterworth(2, 0.3), 512)
    _, H8 = frequency_response(*design_butterworth(8, 0.3), 512)
    i = np.argmin(abs(w - 0.6 * np.pi))
    assert abs(H8[i]) < abs(H2[i])


@pytest.mark.parametrize("order", [1, 2, 4, 6, 8])
def test_butterworth_poles_inside_unit_circle(order):
    b, a = design_butterworth(order, 0.3)
    assert is_stable(a)
    p = np.abs(poles_and_zeros(b, a)[1])
    assert np.all(p < 1.0)


def test_unstable_denominator_detected():
    assert not is_stable([1.0, -2.5, 1.0])       # root at 2.0 (outside)


def test_impulse_response_decays():
    b, a = design_butterworth(4, 0.3)
    h = impulse_response(b, a, 200)
    assert abs(h[-1]) < 1e-6


def test_constant_image_preserved_by_lowpass():
    img = np.full((40, 40), 90.0)
    sos = design_butterworth_sos(3, 0.3)
    out = apply_iir_separable(img, sos, zero_phase=True)
    assert np.allclose(out[10:-10, 10:-10], 90.0, atol=1e-3)


def test_zero_phase_does_not_shift_edge():
    img = np.zeros((30, 60)); img[:, 30:] = 255
    sos = design_butterworth_sos(4, 0.3)
    zp = apply_iir_separable(img, sos, zero_phase=True)[15]
    causal = apply_iir_separable(img, sos, zero_phase=False)[15]
    mid_zp = np.argmin(abs(zp - 127.5))
    mid_c = np.argmin(abs(causal - 127.5))
    assert abs(mid_zp - 30) <= 1        # centred on the true edge
    assert mid_c > mid_zp               # causal output is delayed


def test_invalid_inputs():
    with pytest.raises(ValueError):
        design_butterworth(0, 0.3)
    with pytest.raises(ValueError):
        design_butterworth(4, 1.5)
    with pytest.raises(ValueError):
        design_butterworth(4, 0.3, "bandpass")
    with pytest.raises(ValueError):
        apply_iir_separable(np.zeros((4, 4, 3)), design_butterworth_sos())


def test_iir_vs_fir_order_needed():
    # A 4th-order IIR needs only 5 coefficients; the FIR needs many more taps.
    b, a = design_butterworth(4, 0.3)
    assert len(b) == 5 and len(design_lowpass_fir(21, 0.3)) == 21
    img = rng.random((20, 20))
    assert apply_fir_separable(img, design_lowpass_fir(21, 0.3)).shape == img.shape