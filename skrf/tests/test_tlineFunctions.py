import unittest
import warnings

import numpy as np
import pytest
from numpy import array, imag, linspace, pi, real
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
from scipy.constants import epsilon_0, mu_0

import skrf.tlineFunctions as tlFuncs
from skrf.frequency import Frequency
from skrf.media import CPW, DefinedGammaZ0, DistributedCircuit
from skrf.network import Network
from skrf.tlineFunctions import extract_gamma_two_lines, extract_line_parameters

RTOL = 1e-9
V_PHASE = 1.5e8  # phase velocity of the synthetic lines, in m/s


class TestBasicTransmissionLine(unittest.TestCase):
    """
    Test reflection coefficient-related functions
    """

    def setUp(self):
        # define example test case
        self.d = 1.5  # line length [m]
        self.z0 = 100  # line characteristic impedance [Ohm]
        self.zin = 40 - 280j  # line input impedance [Ohm]

    def test_input_reflection_coefficient(self):
        """
        Test the input reflection coefficient value of the line.
        """
        Gamma_in = tlFuncs.zl_2_Gamma0(self.z0, self.zin)

        expected_Gamma_in = (self.zin - self.z0)/(self.zin + self.z0)

        assert_equal(Gamma_in, expected_Gamma_in)

    def test_propagation_constant_from_reflection_coefficient(self):
        """
        Test the propagation constant value deduced from reflection coef
        """
        Gamma_in = tlFuncs.zl_2_Gamma0(self.z0, self.zin)
        Gamma_l = -1  # short

        gamma = tlFuncs.reflection_coefficient_2_propagation_constant(Gamma_in,
                                                                 Gamma_l,
                                                                 self.d)
        expected_gamma = 0.02971 + 1.272j

        assert_almost_equal(real(gamma), real(expected_gamma), decimal=4)
        assert_almost_equal(imag(gamma), imag(expected_gamma), decimal=4)

    def test_propagation_constant_from_scalar_and_list_reflection_coefficients(self):
        """
        Test that numbers and lists are accepted, not only arrays
        """
        expected_gamma = 0.1 + 20j
        d = 0.05
        Gamma_l = 0.5
        Gamma_in = Gamma_l * np.exp(-2 * expected_gamma * d)

        gamma = tlFuncs.reflection_coefficient_2_propagation_constant(Gamma_in, Gamma_l, d)
        assert_almost_equal(gamma, expected_gamma)

        gamma = tlFuncs.reflection_coefficient_2_propagation_constant(
            [Gamma_in, Gamma_in], [Gamma_l, Gamma_l], d)
        assert_almost_equal(gamma, [expected_gamma, expected_gamma])

        # beta is folded into [0, pi/d)
        Gamma_in = Gamma_l * np.exp(-2 * (0.1 - 20j) * d)
        gamma = tlFuncs.reflection_coefficient_2_propagation_constant(Gamma_in, Gamma_l, d)
        assert_almost_equal(gamma, 0.1 + 1j * (-20 % (pi / d)))


class ElectricalLengthTests(unittest.TestCase):
    """
    Test the functions related to electrical length conversions.
    """
    def setUp(self):
        self.d = 1.5  # m
        self.gamma0 = 0.2 + 5j
        self.gammas = 0.2 + 1j*linspace(1, 10, num=50)
        self.f0 = 50e6
        self.fs = linspace(1, 50, num=50)*1e6
        self.theta0 = self.gamma0 * self.d
        self.thetas = self.gammas * self.d


    def gamma_from_f(self, f0):
        """
        Dummy gamma(f)

        Parameters
        ----------
        f0 : number of array-like
            frequency in Hz

        Returns
        -------
        gamma : number of array-like
            propagation constant

        """
        return (0.2 + 5j)*f0

    def test_electrical_length_from_length(self):
        """
        Test the conversions from physical distance to electrical lengths.
        """
        # test for gamma passed as scalar
        theta_scalar = tlFuncs.electrical_length(self.gamma0, self.f0, self.d)
        theta_scalar_expected = self.gamma0 * self.d
        assert_almost_equal(theta_scalar, theta_scalar_expected)

        # test for gamma passed as array like
        theta_array = tlFuncs.electrical_length(self.gammas, self.f0, self.d)
        theta_array_expected = self.gammas * self.d
        assert_almost_equal(theta_array, theta_array_expected)

        # test for gamma passed as function
        theta_function = tlFuncs.electrical_length(self.gamma_from_f, self.fs, self.d)
        theta_function_expected = self.gamma_from_f(self.fs) * self.d
        assert_almost_equal(theta_function, theta_function_expected)


    def test_length_from_electrical_distance(self):
        """
        Test the conversions from electrical length to physical distances.
        """
        # test for gamma passed as scalar
        d_scalar = tlFuncs.electrical_length_2_distance(self.theta0, self.gamma0, self.f0, deg=False)
        d_scalar_expected = real(self.theta0 / self.gamma0)
        assert_almost_equal(d_scalar, d_scalar_expected)

        # test for gamma passed as array-like
        d_array = tlFuncs.electrical_length_2_distance(self.theta0, self.gammas, self.f0, deg=False)
        d_array_expected = real(self.theta0 / self.gammas)
        assert_almost_equal(d_array, d_array_expected)

        # test for gamma passed as function
        d_function = tlFuncs.electrical_length_2_distance(self.theta0, self.gamma_from_f, self.fs, deg=False)
        d_function_expected = real(self.theta0 / self.gamma_from_f(self.fs))
        assert_almost_equal(d_function, d_function_expected)
        # with theta passed as array
        d_function = tlFuncs.electrical_length_2_distance(self.thetas, self.gamma_from_f, self.fs, deg=False)
        d_function_expected = real(self.thetas / self.gamma_from_f(self.fs))
        assert_almost_equal(d_function, d_function_expected)

        # with theta passed in degrees
        d_scalar = tlFuncs.electrical_length_2_distance(self.theta0*180/pi, self.gamma0, self.f0, deg=True)
        d_scalar_expected = real(self.theta0 / self.gamma0)
        assert_almost_equal(d_scalar, d_scalar_expected)





class TestVoltageCurrentPropagation(unittest.TestCase):
    def setUp(self):
        pass

    def test_d_zero(self):
        """
        Propagate voltage and current on a d=0 transmission line.
        Voltage and current are of course equal.
        """
        gamma = array([1j])
        d = 0
        z0 = 50
        v1 = 3
        i1 = 2
        theta = gamma * d

        v2, i2 = tlFuncs.voltage_current_propagation(v1, i1, z0, theta)

        assert_almost_equal(v2, v1)
        assert_almost_equal(i2, i1)

    def test_d_wavelength(self):
        """
        Propagate voltage and current on a d=lambda lossless transmission line.
        Voltage and current are equal.
        """
        z0 = 50
        rng = np.random.default_rng()
        v1 = rng.random()
        i1 = rng.random()
        theta = 1j*2*pi

        v2, i2 = tlFuncs.voltage_current_propagation(v1, i1, z0, theta)
        assert_almost_equal(v2, v1)
        assert_almost_equal(i2, i1)

    def test_d_half_wavelength(self):
        """
        Propagate voltage and current on a d=lambda/2 lossless transmission line.
        Voltage and current are inversed.
        """
        z0 = 50
        rng = np.random.default_rng()
        v1 = rng.random()
        i1 = rng.random()
        theta = 1j*pi

        v2, i2 = tlFuncs.voltage_current_propagation(v1, i1, z0, theta)

        assert_almost_equal(v2, -v1)
        assert_almost_equal(i2, -i1)

    def test_scalar_theta_per_frequency_inputs(self):
        """A single quarter wavelength applies to each impedance."""
        v1 = array([1., 2.])
        i1 = array([0.02, 0.01])
        z0 = array([50., 75.])
        for inputs in ((v1, i1, z0), (v1.tolist(), i1.tolist(), z0.tolist())):
            v2, i2 = tlFuncs.voltage_current_propagation(*inputs, theta=1j*pi/2)
            assert_allclose(v2, -1j * z0 * i1, atol=1e-14)
            assert_allclose(i2, -1j * v1 / z0, atol=1e-14)

    def test_matched_lines_broadcast_over_lengths(self):
        """On a matched line only the forward wave propagates."""
        z0 = array([[50.], [75.]])
        theta = array([0., 0.1 + 0.5j, 0.2 + 1j])
        v2, i2 = tlFuncs.voltage_current_propagation(1., 1/z0, z0, theta)

        expected = np.broadcast_to(np.exp(-theta), (2, 3))
        assert_allclose(v2, expected)
        assert_allclose(i2, expected / z0)

    def test_2d_theta_per_frequency_inputs(self):
        """
        Propagate (nfreqs,) voltage, current and z0 on a (nfreqs, ntheta) electrical length,
        including square and single column theta.
        The reference is the same function called with explicitly column-shaped (nfreqs, 1) inputs,
        which bypass the 1D input alignment.
        """
        z0 = array([50., 75.])
        v1 = array([1., 2.])
        i1 = array([0.02, 0.01])
        gamma = array([0.1 + 1j, 0.2 + 2j])
        for d in ([0., 0.5, 1.], [0.3, 0.7], [0.7]):
            theta = gamma[:, np.newaxis] * array(d)
            v2, i2 = tlFuncs.voltage_current_propagation(v1, i1, z0, theta)
            v2_expected, i2_expected = tlFuncs.voltage_current_propagation(
                v1[:, np.newaxis], i1[:, np.newaxis], z0[:, np.newaxis], theta)
            assert_equal(v2.shape, theta.shape)
            assert_equal(i2.shape, theta.shape)
            assert_allclose(v2, v2_expected, rtol=1e-12, atol=1e-12, err_msg=f"d={d}")
            assert_allclose(i2, i2_expected, rtol=1e-12, atol=1e-12, err_msg=f"d={d}")

    def test_2d_theta_quarter_wavelength(self):
        """
        Propagate (nfreqs,) inputs on a square (nfreqs, ntheta) lossless quarter-wavelength line, against
        the closed-form values v2 = -j*z0*i1 and i2 = -j*v1/z0 of each frequency row.
        """
        z0 = array([50., 75.])
        v1 = array([1., 2.])
        i1 = array([0.02, 0.01])
        theta = np.full((2, 2), 1j*pi/2)
        v2, i2 = tlFuncs.voltage_current_propagation(v1, i1, z0, theta)
        assert_equal(v2.shape, theta.shape)
        assert_equal(i2.shape, theta.shape)
        assert_allclose(v2, np.broadcast_to(-1j*(z0*i1)[:, np.newaxis], theta.shape), rtol=1e-12, atol=1e-12)
        assert_allclose(i2, np.broadcast_to(-1j*(v1/z0)[:, np.newaxis], theta.shape), rtol=1e-12, atol=1e-12)

    def test_broadcasting_preserved(self):
        """
        Scalar inputs, inputs not of length nfreqs and 1D theta keep NumPy broadcasting.
        The reference is the same function called with the inputs explicitly broadcast to theta,
        made at least 2D, so that the reference call bypasses the 1D input alignment.
        """
        gamma = array([0.1 + 1j, 0.2 + 2j])
        theta_2d = gamma[:, np.newaxis] * array([0., 0.5, 1.])
        theta_1d = (0.1 + 1j) * array([0., 0.3, 0.7])
        v1_1d = array([1., 2., 0.5])
        i1_1d = array([0.02, 0.01, 0.03])
        cases = [
            (1., 0.02, 50., theta_2d),  # scalars on (nfreqs, ntheta) theta
            (v1_1d, i1_1d, 50., theta_2d),  # (ntheta,) inputs on (nfreqs, ntheta) theta, nfreqs != ntheta
            (v1_1d, i1_1d, 50., theta_1d),  # inputs along a 1D theta, e.g. positions
            (array([1., 2.]), array([0.02, 0.01]), array([50., 75.]), gamma * 0.7),  # 1D theta along frequency
            (array([1.]), array([0.02]), array([50.]), theta_1d[np.newaxis, :]),  # single frequency (1, ntheta)
        ]
        for v1, i1, z0, theta in cases:
            v2, i2 = tlFuncs.voltage_current_propagation(v1, i1, z0, theta)
            theta_ref = np.atleast_2d(theta)
            v2_expected, i2_expected = tlFuncs.voltage_current_propagation(
                np.broadcast_to(v1, theta_ref.shape), np.broadcast_to(i1, theta_ref.shape),
                np.broadcast_to(z0, theta_ref.shape), theta_ref)
            assert_equal(v2.shape, theta.shape)
            assert_equal(i2.shape, theta.shape)
            assert_allclose(v2, v2_expected.reshape(theta.shape), rtol=1e-12, atol=1e-12)
            assert_allclose(i2, i2_expected.reshape(theta.shape), rtol=1e-12, atol=1e-12)


class SurfaceImpedanceTests(unittest.TestCase):
    """
    Test the rough surface impedance (transmission line taper method).

    rtol=1e-5 is the tightest safe tolerance: surface_impedance refines only
    until it converges to rtol=1e-6 (its default), and the actual deviations
    are at the 1e-7 level.
    """

    def setUp(self):
        self.f = np.array([1e9, 10e9, 100e9])
        self.sigma_cu = 58e6

    def test_smooth_limit(self):
        """Zero roughness recovers the smooth surface impedance (1+j)*Rs."""
        Zs = tlFuncs.surface_impedance(self.f, {'sigma': self.sigma_cu}, rms_roughness=0)
        Rs = tlFuncs.surface_resistivity(self.f, rho=1/self.sigma_cu, mu_r=1)
        assert_allclose(Zs, (1 + 1j)*Rs, rtol=1e-5)

    def test_smooth_coated_stack(self):
        """Zero roughness with a coating recovers the closed-form input impedance
        of a nickel layer on copper (single impedance transformation)."""
        thickness = 0.5e-6
        sigma_ni, mu_r_ni = 14.5e6, 5
        mats = [{}, {'sigma': sigma_ni, 'mu_r': mu_r_ni}, {'sigma': self.sigma_cu}]
        Zs = tlFuncs.surface_impedance(self.f, mats, rms_roughness=0, boundary_loc=[0, thickness])

        omega = 2*pi*self.f
        ep_ni = epsilon_0 - 1j*sigma_ni/omega  # complex permittivity of the conductors
        ep_cu = epsilon_0 - 1j*self.sigma_cu/omega
        eta_ni = np.sqrt(mu_r_ni*mu_0/ep_ni)
        eta_cu = np.sqrt(mu_0/ep_cu)
        gamma_ni = 1j*omega*np.sqrt(mu_r_ni*mu_0*ep_ni)
        tanh = np.tanh(gamma_ni*thickness)
        expected = eta_ni*(eta_cu + eta_ni*tanh)/(eta_ni + eta_cu*tanh)
        assert_allclose(Zs, expected, rtol=1e-5)

    def test_rough_copper(self):
        """Copper with 1 um rms roughness, against reference values computed with
        the original implementation (https://github.com/ZiadHatab/rough-surface-impedance)."""
        Zs = tlFuncs.surface_impedance(self.f, {'sigma': self.sigma_cu}, rms_roughness=1e-6)
        expected = np.array([0.01075887 + 0.04411716j,
                             0.06303392 + 0.33560499j,
                             0.46406747 + 2.60106873j])
        assert_allclose(Zs, expected, rtol=1e-5)

    def test_copper_on_substrate(self):
        """Bottom side of a microstrip trace: copper against the substrate, rough
        at the copper-substrate boundary (reference values, see test_rough_copper)."""
        Zs = tlFuncs.surface_impedance(self.f, [{'ep_r': 3.2}, {'sigma': self.sigma_cu}],
                                       rms_roughness=0.5e-6)
        expected = np.array([0.00902692 + 0.02705257j,
                             0.04167908 + 0.19687927j,
                             0.27426501 + 1.51542669j])
        assert_allclose(Zs, expected, rtol=1e-5)

    def test_enig_stack(self):
        """Top side of a microstrip trace with ENIG finish: a nearly flat stack of
        gold, nickel and copper (reference values, see test_rough_copper)."""
        mats = [{}, {'sigma': 41.1e6}, {'sigma': 14.5e6, 'mu_r': 20}, {'sigma': self.sigma_cu}]
        Zs = tlFuncs.surface_impedance(self.f, mats, rms_roughness=5e-9,
                                       boundary_loc=[0, 0.05e-6, 4.05e-6])
        expected = np.array([0.07131567 + 0.0552591j,
                             0.18954272 + 0.10120029j,
                             0.34927317 + 0.12440614j])
        assert_allclose(Zs, expected, rtol=1e-5)

    def test_invalid_inputs(self):
        """Erroneous inputs raise ValueError."""
        with self.assertRaises(ValueError):  # non-positive frequency
            tlFuncs.surface_impedance(0, {'sigma': self.sigma_cu}, 1e-6)
        with self.assertRaises(ValueError):  # unknown material key (typo)
            tlFuncs.surface_impedance(1e9, {'sigma': self.sigma_cu, 'epr': 4}, 1e-6)
        with self.assertRaises(ValueError):  # boundaries not in increasing depth order
            tlFuncs.surface_impedance(1e9, [{}, {'sigma': 14.5e6}, {'sigma': self.sigma_cu}], 1e-6,
                                      boundary_loc=[1e-6, 0])



# Line parameter extraction (extract_line_parameters, extract_gamma_two_lines)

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
