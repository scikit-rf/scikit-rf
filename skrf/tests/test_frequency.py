import os
import unittest
import warnings
from io import StringIO
from unittest.mock import patch

import numpy as np

import skrf as rf
from skrf.frequency import InvalidFrequencyWarning


class FrequencyTestCase(unittest.TestCase):
    """ """

    def setUp(self):
        """ """
        self.test_dir = os.path.dirname(os.path.abspath(__file__)) + "/"

    def test_create_linear_sweep(self):
        freq = rf.Frequency(1, 10, 10, "ghz")
        self.assertTrue((freq.f == np.linspace(1, 10, 10) * 1e9).all())
        self.assertTrue((freq.f_scaled == np.linspace(1, 10, 10)).all())
        self.assertTrue(freq.sweep_type == "lin")

    def test_create_log_sweep(self):
        freq = rf.Frequency(1, 10, 10, "ghz", sweep_type="log")
        # Check end points
        self.assertTrue(freq.f[0] == 1e9)
        self.assertTrue(freq.f[-1] == 10e9)
        spacing = [freq.f[i + 1] / freq.f[i] for i in range(len(freq.f) - 1)]
        # Check that frequency is increasing
        self.assertTrue(all(s > 1 for s in spacing))
        # Check that ratio of adjacent frequency points is identical
        self.assertTrue(all(abs(spacing[i] - spacing[0]) < 1e-10 for i in range(len(spacing))))
        self.assertTrue(freq.sweep_type == "log")

    def test_create_rando_sweep(self):
        f = np.array([1, 5, 200])
        freq = rf.Frequency.from_f(f, unit="khz")
        self.assertTrue((freq.f == f * 1e3).all())
        self.assertTrue((freq.f_scaled == f).all())

        # TODO : in next release
        # with self.assertRaises(AttributeError):
        #     # number of point is a property and can't be set
        #     freq.npoints = 10

    def test_configurable_default_unit(self):
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "GHz"):
            for sweep, expected in (("lin", [1, 5.5, 10]), ("log", [1, np.sqrt(10), 10])):
                with self.subTest(sweep=sweep):
                    freq = rf.Frequency(1, 10, 3, sweep_type=sweep)
                    self.assertEqual(freq.unit, "GHz")
                    np.testing.assert_allclose(freq.f, np.array(expected) * 1e9)
                    np.testing.assert_allclose(freq.f_scaled, expected)

            freq_from_f = rf.Frequency.from_f([1, 5, 10])
            self.assertEqual(freq_from_f.unit, "GHz")
            self.assertTrue((freq_from_f.f == np.array([1, 5, 10]) * 1e9).all())
            self.assertTrue((freq_from_f.f_scaled == np.array([1, 5, 10])).all())

    def test_explicit_input_unit_is_converted_to_default(self):
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "GHz"):
            freq = rf.Frequency(1, 10, 10, unit="MHz")
            self.assertEqual(freq.unit, "GHz")
            self.assertTrue((freq.f == np.linspace(1, 10, 10) * 1e6).all())
            np.testing.assert_allclose(freq.f_scaled, np.linspace(1, 10, 10) * 1e-3)

            freq_from_f = rf.Frequency.from_f([1, 5, 10], unit="MHz")
            self.assertEqual(freq_from_f.unit, "GHz")
            np.testing.assert_array_equal(freq_from_f.f, [1e6, 5e6, 10e6])
            np.testing.assert_allclose(freq_from_f.f_scaled, [0.001, 0.005, 0.01])

    def test_passive_default_uses_hz_for_omitted_units(self):
        self.assertIsNone(rf.constants.FREQ_UNIT_DEFAULT)
        for freq in (rf.Frequency(1, 2, 2), rf.Frequency.from_f([1, 2])):
            self.assertEqual(freq.unit, "Hz")
            np.testing.assert_array_equal(freq.f, [1, 2])
            np.testing.assert_array_equal(freq.f_scaled, [1, 2])

    def test_default_unit_is_case_insensitive(self):
        for unit in ("GHz", "ghz", "GHZ"):
            with self.subTest(unit=unit), patch.object(rf.constants, "FREQ_UNIT_DEFAULT", unit):
                for freq in (rf.Frequency(1, 2, 2), rf.Frequency.from_f([1, 2])):
                    self.assertEqual(freq.unit, "GHz")
                    np.testing.assert_array_equal(freq.f, [1e9, 2e9])
                    np.testing.assert_array_equal(freq.f_scaled, [1, 2])

    def test_default_change_only_affects_new_objects(self):
        for factory in (lambda: rf.Frequency(1, 2, 2), lambda: rf.Frequency.from_f([1, 2])):
            with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "Hz"):
                old = factory()
                with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "GHz"):
                    new = factory()
                    self.assertEqual(old.unit, "Hz")
                    np.testing.assert_array_equal(old.f, [1, 2])
                    np.testing.assert_array_equal(old.f_scaled, [1, 2])
                    self.assertEqual(new.unit, "GHz")
                    np.testing.assert_array_equal(new.f, [1e9, 2e9])
                self.assertEqual(new.unit, "GHz")
                np.testing.assert_array_equal(new.f_scaled, [1, 2])
                self.assertEqual(factory().unit, "Hz")

    def test_default_unit_does_not_emit_deprecation_warning(self):
        for default in ("Hz", "GHz"):
            with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", default):
                with warnings.catch_warnings():
                    warnings.simplefilter("error", DeprecationWarning)
                    rf.Frequency(1, 2, 2)
                    rf.Frequency.from_f([1, 2])
                    rf.Frequency(1, 2, 2, unit="MHz")
                    rf.Frequency.from_f([1, 2], unit="MHz")

    def test_invalid_configured_unit(self):
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "invalid"):
            for unit in (None, "Hz", "invalid"):
                with self.subTest(unit=unit):
                    with self.assertRaises(KeyError):
                        rf.Frequency(1, 2, 2, unit=unit)
                    with self.assertRaises(KeyError):
                        rf.Frequency.from_f([1, 2], unit=unit)

    def test_copy_and_slice_preserve_units_after_default_change(self):
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", None):
            original = rf.Frequency.from_f([1, 2, 3], unit="MHz")
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "GHz"):
            copied = original.copy()
            sliced = original[1:]
            self.assertIsNot(copied, original)
            self.assertEqual(copied.unit, "MHz")
            self.assertEqual(sliced.unit, "MHz")
            np.testing.assert_array_equal(copied.f, original.f)
            np.testing.assert_array_equal(sliced.f, [2e6, 3e6])

            copied.unit = "GHz"
            self.assertEqual(original.unit, "MHz")
            np.testing.assert_array_equal(copied.f, original.f)
            np.testing.assert_allclose(copied.f_scaled, [0.001, 0.002, 0.003])

    def test_configured_default_with_scalar_and_empty_input(self):
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "GHz"):
            scalar = rf.Frequency.from_f(2)
            self.assertEqual(scalar.unit, "GHz")
            np.testing.assert_array_equal(scalar.f, [2e9])
            np.testing.assert_array_equal(scalar.f_scaled, [2])
            for empty in (rf.Frequency(), rf.Frequency.from_f([])):
                self.assertEqual(empty.unit, "GHz")
                self.assertEqual(empty.f.size, 0)

    def test_touchstone_input_unit_is_converted_to_default(self):
        for unit, multiplier in (("Hz", 1), ("MHz", 1e6)):
            with self.subTest(unit=unit), patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "GHz"):
                touchstone = StringIO(f"# {unit} S RI R 50\n1 0.1 0\n2 0.2 0\n")
                touchstone.name = "unit_test.s1p"
                network = rf.Network(touchstone)
                self.assertEqual(network.frequency.unit, "GHz")
                np.testing.assert_array_equal(network.f, np.array([1, 2]) * multiplier)
                np.testing.assert_allclose(network.frequency.f_scaled, np.array([1, 2]) * multiplier / 1e9)
                np.testing.assert_allclose(network.s[:, 0, 0], [0.1, 0.2])

    def test_rando_sweep_from_touchstone(self):
        """
        this also tests the ability to read a touchstone file.
        """
        rando_sweep_ntwk = rf.Network(os.path.join(self.test_dir, "ntwk_arbitrary_frequency.s2p"))
        self.assertTrue((rando_sweep_ntwk.f == np.array([1, 4, 10, 20])).all())

    def test_slicer(self):
        a = rf.Frequency.from_f([1, 2, 4, 5, 6], unit="GHz")

        b = a["2-5ghz"]
        tinyfloat = 1e-12
        self.assertTrue((abs(b.f - [2e9, 4e9, 5e9]) < tinyfloat).all())

    def test_frequency_check(self):
        with self.assertWarns(InvalidFrequencyWarning):
            freq = rf.Frequency.from_f([2, 1], unit="Hz")

        with self.assertWarns(InvalidFrequencyWarning):
            freq = rf.Frequency.from_f([1, 2, 2], unit="Hz")

        with self.assertWarns(InvalidFrequencyWarning):
            freq = rf.Frequency.from_f([1, 2, 2], unit="Hz")
            inv = freq.drop_non_monotonic_increasing()
            self.assertListEqual(inv, [2])
            self.assertTrue(np.allclose(freq.f, [1, 2]))

    def test_drop_non_monotonic_increasing_empty(self):
        freq = rf.Frequency.from_f([], unit="Hz")
        self.assertEqual(freq.drop_non_monotonic_increasing(), [])
        self.assertEqual(freq.npoints, 0)

    def test_drop_non_monotonic_increasing_large_start(self):
        # Subtracting one Hz rounds back to the first frequency.
        freq = rf.Frequency.from_f([1e17, 2e17], unit="Hz")
        self.assertEqual(freq.drop_non_monotonic_increasing(), [])
        np.testing.assert_array_equal(freq.f, [1e17, 2e17])

    def test_drop_non_monotonic_increasing_after_step_back(self):
        with self.assertWarns(InvalidFrequencyWarning):
            freq = rf.Frequency.from_f([1, 2, 5, 3, 4, 6], unit="Hz")

        # 4 follows 3, but it is still below the 5 that is kept.
        self.assertListEqual(freq.drop_non_monotonic_increasing(), [3, 4])
        np.testing.assert_array_equal(freq.f, [1, 2, 5, 6])

    def test_immutability(self):
        """
        To avoid corner cases, it is not be possible to change the
        frequency points directly.
        """
        a = rf.Frequency.from_f([1, 2, 4, 5, 6], unit="Hz")
        with self.assertRaises(AttributeError):
            a.f = [1, 2]
        with self.assertRaises(AttributeError):
            a.npoints = 10
        with self.assertRaises(AttributeError):
            a.start = 2
        with self.assertRaises(AttributeError):
            a.stop = 10

    def test_round_to(self):
        freq = rf.Frequency.from_f([0.1, 1.2, 3.5], unit='Hz')
        freq.round_to('Hz')
        np.testing.assert_allclose(freq.f, [0, 1, 4])

        freq = rf.Frequency.from_f([1.4e6, 2.6e6], unit='Hz')
        freq.round_to('MHz')
        np.testing.assert_allclose(freq.f, [1e6, 3e6])

        freq = rf.Frequency.from_f([12, 18], unit='Hz')
        freq.round_to(5)
        np.testing.assert_allclose(freq.f, [10, 20])

    def test_frequency_math(self):
        from operator import add, floordiv, mod, mul, sub, truediv

        # Test all the basic operators
        for op in (add, sub, mul, floordiv, truediv, mod):
            # Test 2 Frequency objects
            a = rf.Frequency(1, 10, 10, "GHz")
            b = rf.Frequency.from_f(10, "Hz")
            self.assertTrue(np.array_equal(op(a, b).f, op(a.f, b.f)))

            # Test a Frequency object and an integer
            c = rf.Frequency(1, 10, 10, "GHz")
            d = 5
            self.assertTrue(np.array_equal(op(c, d).f, op(c.f, d)))

            # Test a Frequency object and a float
            e = rf.Frequency(1, 10, 10, "GHz")
            f_ = 5.31
            self.assertTrue(np.array_equal(op(e, f_).f, op(e.f, f_)))

            # Test a Frequency object and a numpy array of the appropriate length
            g = rf.Frequency(1, 10, 10, "GHz")
            h = np.linspace(10, 100, g.f.size)
            self.assertTrue(np.array_equal(op(g, h).f, op(g.f, h)))

            # Test a Frequency object and a numpy array of an inappropriate length
            i = rf.Frequency(1, 10, 10, "GHz")
            j = np.linspace(10, 100, g.f.size * 2)
            with self.assertRaises(ValueError) as context:
                np.array_equal(op(i, j).f, op(i.f, j))

    def test_t_padded_lowpass_even_length(self):
        freq = rf.Frequency.from_f(np.arange(5) * 1e9, unit="Hz")
        t = freq._t_padded(n=8, bandpass=False)
        expected = np.array([-500, -375, -250, -125, 0, 125, 250, 375]) * 1e-12
        np.testing.assert_allclose(t, expected, rtol=1e-12, atol=0)
        self.assertEqual(t[4], 0.0)

        network = rf.Network(frequency=freq, s=np.ones(5))
        t_imp, h = network.impulse_response(window=None, n=8)
        np.testing.assert_allclose(t_imp, expected, rtol=1e-12, atol=0)
        self.assertEqual(t_imp[np.argmax(h)], 0.0)

        t_step, _ = network.step_response(window=None, n=8)
        np.testing.assert_array_equal(t_step, t_imp)

suite = unittest.TestLoader().loadTestsFromTestCase(FrequencyTestCase)
unittest.TextTestRunner(verbosity=2).run(suite)
