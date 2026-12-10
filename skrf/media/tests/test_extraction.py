import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from skrf.frequency import Frequency
from skrf.media import (
    CPW,
    DefinedGammaZ0,
    DistributedCircuit,
    extract_gamma_two_lines,
    extract_line_parameters,
)
from skrf.network import Network

RTOL = 1e-9
V_PHASE = 1.5e8  # phase velocity of the synthetic lines, in m/s


def synthetic_gamma(freq, alpha=20.0):
    """Lossy, dispersionless gamma in 1/m."""
    return alpha + 1j * 2 * np.pi * freq.f / V_PHASE


@pytest.fixture
def freq():
    return Frequency(1, 10, 10, "GHz")


@pytest.fixture
def media(freq):
    """Lossy line with complex characteristic impedance, in a 50 ohm system."""
    return DefinedGammaZ0(freq, z0=35 - 4j, gamma=synthetic_gamma(freq), z0_port=50)


@pytest.mark.parametrize("length", [1e-3, 10e-3, 50e-3])
def test_lossy_line_complex_z0(media, length):
    line = media.line(length, "m")
    gamma, z0 = extract_line_parameters(line, length=length)
    assert gamma.shape == z0.shape == (len(media),)
    assert_allclose(gamma, media.gamma, rtol=RTOL)
    assert_allclose(z0, media.z0, rtol=RTOL)


def test_no_length_returns_gamma_times_length(media):
    length = 10e-3
    line = media.line(length, "m")
    gamma_l, z0 = extract_line_parameters(line)
    assert_allclose(gamma_l, media.gamma * length, rtol=RTOL)
    assert_allclose(z0, media.z0, rtol=RTOL)


def test_symmetric_line_does_not_warn(media):
    line = media.line(10e-3, "m")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        extract_line_parameters(line, length=10e-3)


def test_cpw_frequency_dependent_z0():
    freq = Frequency(0.1, 20, 200, "GHz")
    cpw = CPW(freq, z0_port=50, w=100e-6, s=50e-6, ep_r=10, h=500e-6, tand=0.001)
    length = 2e-3
    gamma, z0 = extract_line_parameters(cpw.line(length, "m"), length=length)
    assert np.ptp(cpw.z0.real) > 0  # the impedance really varies with frequency
    assert_allclose(gamma, cpw.gamma, rtol=RTOL)
    assert_allclose(z0, cpw.z0, rtol=RTOL)


def test_distributed_circuit_frequency_dependent_z0():
    freq = Frequency(0.1, 20, 200, "GHz")
    media = DistributedCircuit(freq, z0_port=50, C=1e-12, L=1e-6, R=1e3, G=1e-2)
    length = 30e-3
    gamma, z0 = extract_line_parameters(media.line(length, "m"), length=length)
    assert np.ptp(media.z0.real) > 0
    assert_allclose(gamma, media.gamma, rtol=RTOL)
    assert_allclose(z0, media.z0, rtol=RTOL)


def test_electrically_long_line():
    freq = Frequency(0.1, 20, 801, "GHz")
    media = DefinedGammaZ0(freq, z0=45 + 2j, gamma=synthetic_gamma(freq, alpha=5.0), z0_port=50)
    length = 0.3
    gamma, z0 = extract_line_parameters(media.line(length, "m"), length=length)
    # 40 wavelengths at the top of the band
    assert media.gamma.imag[-1] * length > 2 * np.pi * 39
    assert_allclose(gamma.imag, media.gamma.imag, rtol=RTOL)
    assert_allclose(gamma, media.gamma, rtol=RTOL)
    assert_allclose(z0, media.z0, rtol=RTOL)


@pytest.mark.parametrize("s_def", ["power", "pseudo", "traveling"])
def test_complex_and_different_port_impedances(media, s_def):
    length = 10e-3
    line = media.line(length, "m")
    line.renormalize([40 + 5j, 60 - 8j], s_def=s_def)
    assert line.s_def == s_def
    assert not np.allclose(line.z0[:, 0], line.z0[:, 1])
    gamma, z0 = extract_line_parameters(line, length=length)
    assert_allclose(gamma, media.gamma, rtol=RTOL)
    assert_allclose(z0, media.z0, rtol=RTOL)


@pytest.mark.parametrize("s_def", ["power", "pseudo", "traveling"])
def test_abcd_with_complex_and_different_port_impedances(media, s_def):
    """Network built from the analytic ABCD matrix of the line."""
    length = 10e-3
    gamma_l = media.gamma * length
    z0_line = media.z0
    abcd = np.empty((len(media), 2, 2), dtype=complex)
    abcd[:, 0, 0] = abcd[:, 1, 1] = np.cosh(gamma_l)
    abcd[:, 0, 1] = z0_line * np.sinh(gamma_l)
    abcd[:, 1, 0] = np.sinh(gamma_l) / z0_line
    ntwk = Network(frequency=media.frequency, z0=[40 + 5j, 60 - 8j], s_def=s_def, s=np.zeros((len(media), 2, 2)))
    ntwk.a = abcd
    gamma, z0 = extract_line_parameters(ntwk, length=length)
    assert_allclose(gamma, media.gamma, rtol=RTOL)
    assert_allclose(z0, media.z0, rtol=RTOL)


def test_lossless_line_at_half_wave_resonance():
    """Z0 is NaN where sinh(gamma*l) = 0, gamma is still continued correctly."""
    length = 10e-3
    f0 = 10e9  # beta * length = pi here
    freq = Frequency.from_f([2, 4, 6, 8, 10, 12, 14, 16, 18, 20], unit="GHz")
    gamma_true = 1j * np.pi * freq.f / f0 / length
    media = DefinedGammaZ0(freq, z0=45, gamma=gamma_true, z0_port=50)
    gamma, z0 = extract_line_parameters(media.line(length, "m"), length=length)

    resonances = np.isclose(freq.f % f0, 0)
    assert resonances.sum() == 2  # 10 and 20 GHz
    assert np.all(np.isnan(z0[resonances]))
    assert_allclose(z0[~resonances], 45, rtol=RTOL)
    # the S-parameter conversions have a noise floor of about 1e-8 at the resonances
    assert_allclose(gamma.imag * length, gamma_true.imag * length, rtol=1e-7)
    assert_allclose(gamma.real * length, 0, atol=1e-7)


def test_two_lines_recover_gamma_behind_transitions(media):
    """Same shunt capacitor and short line of another impedance at both ends of two lines."""
    transition = media.shunt_capacitor(0.2e-12) ** media.line(1, "mm", z0=70)
    length_short, length_long = 5e-3, 8e-3
    short = transition ** media.line(length_short, "m") ** transition.flipped()
    long = transition ** media.line(length_long, "m") ** transition.flipped()

    gamma = extract_gamma_two_lines(short, long, delta_length=length_long - length_short)
    assert gamma.shape == (len(media),)
    assert_allclose(gamma, media.gamma, rtol=RTOL)

    # without the transitions cancelling, the single-line extraction is off
    gamma_single, _ = extract_line_parameters(long, length=length_long)
    assert np.max(np.abs(gamma_single - media.gamma) / np.abs(media.gamma)) > 1e-2


def test_two_lines_with_different_transitions_at_each_end(media):
    left = media.shunt_capacitor(0.2e-12) ** media.line(1, "mm", z0=70)
    right = media.line(0.5, "mm", z0=30) ** media.shunt_capacitor(0.05e-12)
    short = left ** media.line(5e-3, "m") ** right
    long = left ** media.line(8e-3, "m") ** right
    gamma = extract_gamma_two_lines(short, long, delta_length=3e-3)
    assert_allclose(gamma, media.gamma, rtol=RTOL)


def test_two_lines_complex_and_different_port_impedances(media):
    transition = media.shunt_capacitor(0.2e-12) ** media.line(1, "mm", z0=70)
    short = transition ** media.line(5e-3, "m") ** transition.flipped()
    long = transition ** media.line(8e-3, "m") ** transition.flipped()
    for ntwk in (short, long):
        ntwk.renormalize([40 + 5j, 60 - 8j], s_def="pseudo")
    gamma = extract_gamma_two_lines(short, long, delta_length=3e-3)
    assert_allclose(gamma, media.gamma, rtol=RTOL)


def test_two_lines_electrically_long_length_difference():
    freq = Frequency(0.1, 20, 801, "GHz")
    media = DefinedGammaZ0(freq, z0=45, gamma=synthetic_gamma(freq, alpha=5.0), z0_port=50)
    transition = media.shunt_capacitor(0.1e-12)
    short = transition ** media.line(0.05, "m") ** transition.flipped()
    long = transition ** media.line(0.15, "m") ** transition.flipped()
    gamma = extract_gamma_two_lines(short, long, delta_length=0.1)
    assert media.gamma.imag[-1] * 0.1 > 2 * np.pi * 12
    assert_allclose(gamma, media.gamma, rtol=RTOL)


def test_two_lines_lossless_below_half_wave():
    freq = Frequency(1, 10, 10, "GHz")
    media = DefinedGammaZ0(freq, z0=50, gamma=synthetic_gamma(freq, alpha=0), z0_port=50)
    transition = media.shunt_capacitor(0.1e-12)
    short = transition ** media.line(5e-3, "m") ** transition.flipped()
    long = transition ** media.line(8e-3, "m") ** transition.flipped()
    gamma = extract_gamma_two_lines(short, long, delta_length=3e-3)
    assert_allclose(gamma.imag, media.gamma.imag, rtol=RTOL)
    assert_allclose(gamma.real, 0, atol=1e-6)


def test_mixed_mode_differential_line():
    """Two uncoupled 50 ohm lines: the differential mode has a 100 ohm impedance."""
    freq = Frequency(1, 10, 10, "GHz")
    media = DefinedGammaZ0(freq, z0=50, gamma=synthetic_gamma(freq), z0_port=50)
    length = 10e-3
    line = media.line(length, "m")
    s = np.zeros((len(freq), 4, 4), dtype=complex)
    s[:, [[0], [2]], [0, 2]] = line.s
    s[:, [[1], [3]], [1, 3]] = line.s
    ntwk = Network(frequency=freq, s=s, z0=50)
    ntwk.se2gmm(p=2)
    gamma, z0 = extract_line_parameters(ntwk.subnetwork([0, 1]), length=length)
    assert_allclose(gamma, media.gamma, rtol=RTOL)
    assert_allclose(z0, 100, rtol=RTOL)


def test_errors_for_non_two_ports(media):
    one_port = media.match(nports=1)
    three_port = media.match(nports=3)
    two_port = media.line(10e-3, "m")
    for ntwk in (one_port, three_port):
        with pytest.raises(ValueError, match="2-port"):
            extract_line_parameters(ntwk)
        with pytest.raises(ValueError, match="2-port"):
            extract_gamma_two_lines(ntwk, two_port, 1e-3)
        with pytest.raises(ValueError, match="2-port"):
            extract_gamma_two_lines(two_port, ntwk, 1e-3)


def test_errors_for_invalid_arguments(media):
    short, long = media.line(5e-3, "m"), media.line(8e-3, "m")
    for length in (0, -1e-3):
        with pytest.raises(ValueError, match="length"):
            extract_line_parameters(short, length=length)
        with pytest.raises(ValueError, match="delta_length"):
            extract_gamma_two_lines(short, long, delta_length=length)
    other = DefinedGammaZ0(Frequency(2, 11, 10, "GHz"), z0=35 - 4j, gamma=1j, z0_port=50).line(8e-3, "m")
    with pytest.raises(ValueError, match="frequency"):
        extract_gamma_two_lines(short, other, delta_length=3e-3)


def test_warns_for_asymmetric_network(media):
    asymmetric = media.line(10e-3, "m") ** media.shunt_capacitor(0.5e-12)
    with pytest.warns(UserWarning, match="not symmetric"):
        gamma, z0 = extract_line_parameters(asymmetric, length=10e-3)
    assert gamma.shape == z0.shape == (len(media),)
