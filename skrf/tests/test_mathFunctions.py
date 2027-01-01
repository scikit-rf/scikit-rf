import unittest

import numpy as np
import pytest
from numpy import inf, isnan, log, pi
from numpy.testing import assert_almost_equal, assert_equal

import skrf.mathFunctions as mFuncs
from skrf.constants import EIG_MIN, INF
from skrf.mathFunctions import LOG_OF_NEG, rand_c, set_rand_rng
from skrf.network import Network


class TestUnitConversions(unittest.TestCase):
    """
    Test unit-conversion functions
    """

    def setUp(self):
        pass

    def test_complex_2_magnitude(self):
        """
        Test complex to magnitude conversion with:
            5 = 3 + 4j
        """
        assert_almost_equal(mFuncs.complex_2_magnitude(3+4j), 5.0)


    def test_complex_2_db10(self):
        """
        Test complex to db10 conversion with:
            10 [dB] = 10 * log10(6+8j)
        """
        assert_almost_equal(mFuncs.complex_2_db10(6+8j), 10.0)


    def test_complex_2_degree(self):
        """
        Test complex to degree conversion with:
            90 = angle(0 + 1j)
        """
        assert_almost_equal(mFuncs.complex_2_degree(0+1j), 90.0)


    def test_complex_2_quadrature(self):
        """
        Test complex to quadrature conversion with:
            2, pi  = abs(2j), angle(2j) * abs(2j)
        """
        assert_almost_equal(mFuncs.complex_2_quadrature(0+2j), (2, pi))


    def test_complex_components(self):
        """
        Test complex components:
        """
        assert_almost_equal(mFuncs.complex_components(0+2j), (0, 2, 90, 2, pi))


    def test_complex_2_reim(self):
        """
        Test complex to (real, imag) conversion:
        """
        assert_almost_equal(mFuncs.complex_2_reim(1+2j), (1,2))


    def test_magnitude_2_db(self):
        """
        Test magnitude to db conversion
        """
        assert_almost_equal(mFuncs.magnitude_2_db(10, True), 20)
        assert_almost_equal(mFuncs.magnitude_2_db(10, False), 20)

        with pytest.warns(RuntimeWarning, match="divide by zero"):
            assert_almost_equal(mFuncs.magnitude_2_db(0), -inf)
        with pytest.warns(RuntimeWarning, match="invalid value encountered in log10"):
            assert_almost_equal(mFuncs.magnitude_2_db(-1, True), LOG_OF_NEG)
            assert_almost_equal(mFuncs.magnitude_2_db([10, -1], True), [20, LOG_OF_NEG])
            self.assertTrue(isnan(mFuncs.magnitude_2_db(-1, False)))

        assert_equal(mFuncs.mag_2_db, mFuncs.magnitude_2_db) # Just an alias


    def test_mag_2_db10(self):
        """
        Test magnitude to db10 conversion
        """
        assert_almost_equal(mFuncs.mag_2_db10(10, True), 10)
        assert_almost_equal(mFuncs.mag_2_db10(10, False), 10)

        with pytest.warns(RuntimeWarning, match="divide by zero"):
            assert_almost_equal(mFuncs.magnitude_2_db(0), -inf)
        with pytest.warns(RuntimeWarning, match="invalid value encountered in log10"):
            assert_almost_equal(mFuncs.mag_2_db10(-1, True), LOG_OF_NEG)
            assert_almost_equal(mFuncs.mag_2_db10([10, -1], True), [10, LOG_OF_NEG])
            self.assertTrue(isnan(mFuncs.mag_2_db10(-1, False)))


    def test_db10_2_mag(self):
        """
        Test db10 to mag conversion
        """
        assert_almost_equal(mFuncs.db10_2_mag(3+4j), 10**((3+4j)/10))


    def test_magdeg_2_reim(self):
        """
        Test (mag,deg) to (re+j*im)
        """
        assert_almost_equal(mFuncs.magdeg_2_reim(1, 90), (0+1j))


    def test_dbdeg_2_reim(self):
        """
        Test (db, deg) to (re+j*im)
        """
        assert_almost_equal(mFuncs.dbdeg_2_reim(20,90), (0+10j))


    def test_np_2_db(self):
        """
        Test Np to dB conversion with:
            1 [Np] = 20/ln(10) [dB]
        """
        assert_almost_equal(mFuncs.np_2_db(1), 20/log(10))


    def test_db_2_np(self):
        """
        Test dB to Np conversion with:
            1 [dB] = ln(10)/20 [Np]
        """
        assert_almost_equal(mFuncs.db_2_np(1), log(10)/20)


    def test_radian_2_degree(self):
        assert_almost_equal(mFuncs.radian_2_degree(pi), 180)


    def test_feet_2_meter(self):
        """
        Test feet to meter length conversion
        """
        assert_almost_equal(mFuncs.feet_2_meter(0.01), 0.003048)
        assert_almost_equal(mFuncs.feet_2_meter(1), 0.3048)


    def test_meter_2_feet(self):
        """
        Test meter to feet length conversion
        """
        assert_almost_equal(mFuncs.meter_2_feet(0.01), 0.0328084)
        assert_almost_equal(mFuncs.meter_2_feet(1), 3.28084)


    def test_db_per_100feet_2_db_per_100meter(self):
        """
        Test attenuation unit conversion dB/100feet to dB/100m
        """
        assert_almost_equal(mFuncs.db_per_100feet_2_db_per_100meter(), mFuncs.meter_2_feet(), decimal=2)
        assert_almost_equal(mFuncs.db_per_100feet_2_db_per_100meter(2.5), 8.2, decimal=2)
        assert_almost_equal(mFuncs.db_per_100feet_2_db_per_100meter(0.28), 0.92, decimal=2)

    def test_inf_to_num(self):
        """
        Test inf_to_num function
        """
        # scalar
        assert_equal(mFuncs.inf_to_num(np.inf), INF)
        assert_equal(mFuncs.inf_to_num(-np.inf), -INF)

        # array
        x = np.array([0, np.inf, 0, -np.inf])
        y = np.array([0, INF, 0, -INF])
        assert_equal(mFuncs.inf_to_num(x), y)

    def test_sqrt_known_sign(self):
        """
        Test that the result squares back to z_squared, with the root
        chosen by the sign of z_approx
        """
        # principal root already has the requested sign
        assert_almost_equal(mFuncs.sqrt_known_sign(2j, 1+1j), 1+1j)
        # negated root is requested, conjugate is not a square root
        assert_almost_equal(mFuncs.sqrt_known_sign(2j, -1-1j), -1-1j)
        assert_almost_equal(mFuncs.sqrt_known_sign(4, -2), -2)

        # array: z_approx equals the exact root in every quadrant/axis
        z = np.array([1+1j, -1-1j, 1-1j, -1+1j, 2, -2, 3j, -3j])
        r = mFuncs.sqrt_known_sign(z * z, z)
        np.testing.assert_allclose(r, z)
        np.testing.assert_allclose(r * r, z * z)

    def test_quadratic_roots(self):
        def check(a, b, c, expected):
            roots = np.sort_complex(np.array(mFuncs.quadratic_roots(a, b, c)).ravel())
            np.testing.assert_allclose(roots, np.sort_complex(np.array(expected, dtype=complex)), rtol=1e-15)

        check(1, 3, 2, [-1, -2])
        check(1, 0, -1, [1, -1])
        check(1, 2, 2, [-1-1j, -1+1j])
        check(1, 0, 0, [0, 0])
        check(1, 2, 0, [0, -2])
        # linear equation
        check(0, 2, -8, [4, 4])
        # the textbook formula loses the smaller root to cancellation
        check(1, 1e8, 1, [-1e8, -1e-8])
        check(1, -1e8, 1, [1e8, 1e-8])
        check(1, 1e8j, 1, [-1e8j, 1e-8j])
        check(1e-20, -1, 1, [1, 1e20])

        # array with scalar coefficients
        x1, x2 = mFuncs.quadratic_roots(1, np.array([-3, 1e8]), 2)
        np.testing.assert_allclose(x1 + x2, [3, -1e8])
        np.testing.assert_allclose(x1 * x2, 2)

    def test_null(self):
        for a, nullity in ((np.array([[1., 2., 3.], [0., 1., 0.]]), 1),
                           (np.array([[1, 1j], [0, 0]]), 1),
                           (np.array([[1, 1j, 0], [0, 0, 0]]), 2)):
            with self.subTest(a=a):
                z = mFuncs.null(a)
                self.assertEqual(z.shape, (a.shape[1], nullity))
                np.testing.assert_allclose(a @ z, 0, atol=1e-14)
                np.testing.assert_allclose(z.conj().T @ z, np.eye(nullity), atol=1e-14)

    def test_null_absolute_tolerance(self):
        a = np.array([[2., 0., 0.], [0., 0.5, 0.]])
        self.assertEqual(mFuncs.null(a, eps=0.25).shape, (3, 1))
        self.assertEqual(mFuncs.null(a, eps=0.5).shape, (3, 2))

    def test_null_rejects_stacked_matrices(self):
        with self.assertRaises(ValueError):
            mFuncs.null(np.zeros((2, 2, 2)))

    def test_rsolve(self):
        rng = np.random.default_rng()
        A = rng.random((3, 2, 2)) + 1j*rng.random((3, 2, 2))
        B = rng.random((3, 2, 2)) + 1j*rng.random((3, 2, 2))
        # Make sure they are not singular
        A = mFuncs.nudge_eig(A)
        B = mFuncs.nudge_eig(B)

        x = mFuncs.rsolve(A, B)
        np.testing.assert_allclose(x @ A, B)

    def test_flatten_c_mat(self):
        s = np.array([[1+2j, 3+4j], [5+6j, 7+8j]])

        # column by column is the default
        assert_equal(mFuncs.flatten_c_mat(s), [1, 2, 5, 6, 3, 4, 7, 8])
        assert_equal(mFuncs.flatten_c_mat(s, order='C'), [1, 2, 3, 4, 5, 6, 7, 8])

    def test_nudge_eig(self):
        A = np.zeros((3, 2, 2))
        cond_A = np.linalg.cond(A)
        A2 = mFuncs.nudge_eig(A)

        self.assertFalse(A is A2)
        self.assertTrue(np.all(np.linalg.cond(A2) < cond_A))
        np.testing.assert_allclose(A2, A, atol=1e-9)

    def test_nudge_eig2(self):
        A = np.diag([1, 1, 1, 1]).reshape(1, 4, 4)
        A2 = mFuncs.nudge_eig(A)
        self.assertTrue(A is A2)

    def test_nudge_eig_preserves_unaffected_frequencies(self):
        matrices = np.array([[[1, 1], [0, 1]], [[1, 1], [1, 1]]], dtype=complex)
        original = matrices.copy()
        nudged = mFuncs.nudge_eig(matrices, cond=1e-3)

        np.testing.assert_array_equal(matrices, original)
        self.assertFalse(np.shares_memory(nudged, matrices))
        np.testing.assert_array_equal(nudged[0], original[0])
        np.testing.assert_allclose(nudged[1], [[1.001, 0.999], [0.999, 1.001]])

    def test_nudge_eig_returns_plain_array_for_network_parameter(self):
        network = Network(s=np.array([np.eye(2), np.ones((2, 2))]))
        matrices = network.s
        matrices.flags.writeable = False
        nudged = mFuncs.nudge_eig(matrices, cond=1e-3)

        self.assertIs(type(nudged), np.ndarray)
        self.assertFalse(np.shares_memory(nudged, matrices))

    def test_nudge_default_params(self):
        "Test default params and passing different optional params"
        # check that Minimum eigenvalue is correctly passed
        A = np.zeros((3, 2, 2))
        A2 = mFuncs.nudge_eig(A)
        np.testing.assert_allclose(A2[:,0,0], EIG_MIN)
        A3 = mFuncs.nudge_eig(A, min_eig=1e-10)
        np.testing.assert_allclose(A3[:,0,0], 1e-10)


class TestRandom(unittest.TestCase):
    """
    Test set_rand_rng().
    """
    def setUp(self):
        pass

    def test_set_rand_rng(self):
        set_rand_rng(np.random.default_rng(seed=42))
        result1_seed42 = rand_c(2, 2)

        set_rand_rng(np.random.default_rng(seed=43))
        result1_seed43 = rand_c(2, 2)

        set_rand_rng(np.random.default_rng(seed=42))
        result2_seed42 = rand_c(2, 2)

        set_rand_rng(np.random.default_rng(seed=43))
        result2_seed43 = rand_c(2, 2)

        self.assertTrue((result1_seed42 == result2_seed42).all())
        self.assertTrue((result1_seed43 == result2_seed43).all())
        self.assertFalse((result1_seed42 == result1_seed43).all())
        self.assertFalse((result2_seed42 == result2_seed43).all())


class TestPsd2TimeDomain(unittest.TestCase):
    """
    Test psd2TimeDomain().
    """
    def setUp(self):
        self.f = np.linspace(0, 10e9, 101)

    def test_window(self):
        y = np.exp(-2j * pi * self.f * 1e-9)
        t_rect, s_rect = mFuncs.psd2TimeDomain(self.f, y, windowType='rect')
        self.assertEqual(len(t_rect), 2 * len(self.f) - 1)
        self.assertEqual(len(s_rect), 2 * len(self.f) - 1)

        # the default is a hamming window
        t, s = mFuncs.psd2TimeDomain(self.f, y)
        _, s_ref = mFuncs.psd2TimeDomain(self.f, y * np.hamming(len(self.f)), windowType='rect')
        assert_almost_equal(t, t_rect)
        assert_almost_equal(s, s_ref)

    def test_impulse_delay_on_ifft_grid(self):
        # Three one-sided samples including DC give five time bins.
        f = np.array([0., 1e9, 2e9])
        delay = 0.2e-9
        t, s = mFuncs.psd2TimeDomain(f, np.exp(-2j * pi * f * delay), windowType='rect')
        np.testing.assert_allclose(t[np.argmax(s)], delay)
        np.testing.assert_allclose(np.diff(t), delay)

    def test_impulse_position(self):
        # a flat spectrum is an impulse at t = 0
        t, s = mFuncs.psd2TimeDomain(self.f, np.ones(len(self.f)), windowType='rect')
        self.assertEqual(t[np.argmax(s)], 0)

        # and a linear phase delays it
        t, s = mFuncs.psd2TimeDomain(self.f, np.exp(-2j * pi * self.f * 1e-9), windowType='rect')
        assert_almost_equal(t[np.argmax(s)], 1e-9)
