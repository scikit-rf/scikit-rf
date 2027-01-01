import io
import itertools
import os
import pickle
import sys
import tempfile
import unittest
import warnings
import zipfile
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy import signal

import skrf as rf
from skrf.circuit import Circuit
from skrf.constants import S_DEF_HFSS_DEFAULT, S_DEFINITIONS
from skrf.frequency import Frequency, InvalidFrequencyWarning
from skrf.mathFunctions import complex_2_degree, complex_2_magnitude
from skrf.media import CPW, DefinedGammaZ0, DistributedCircuit
from skrf.network import (
    a2s,
    a2z,
    concat_ports,
    connect,
    fix_z0_shape,
    g2s,
    h2s,
    impedance_mismatch,
    innerconnect,
    n_twoports_2_nport,
    one_port_2_two_port,
    parallelconnect,
    renormalize_s,
    s2a,
    s2g,
    s2h,
    s2s,
    s2s_active,
    s2t,
    s2vswr_active,
    s2y,
    s2z,
    stitch,
    subnetwork,
    t2s,
    two_port_reflect,
    twoport_to_nport,
    y2s,
    y2z,
    z2a,
    z2s,
    z2y,
)
from skrf.networkSet import tuner_constellation

try:
    from skrf.plotting import plot_contour
except ImportError:
    pass

class NetworkTestCase(unittest.TestCase):
    """
    Network class operation test case.
    The following is true, as tested by lihan in ADS,
        test3 == test1 ** test2

    To test for 2N-port deembeding Meas, Fix and DUT are created such as:
    ::
        Meas == Fix ** DUT
            Meas             Fix           DUT
         +---------+     +---------+   +---------+
        -|0       4|-   -|0       4|---|0       4|-
        -|1       5|- = -|1       5|---|1       5|-
        -|2       6|-   -|2       6|---|2       6|-
        -|3       7|-   -|3       7|---|3       7|-
         +---------+     +---------+   +---------+

    Note:
    -----
    due to the complexity of inv computations, there will be an unavoidable
    precision loss. thus Fix.inv ** Meas will show a small difference with DUT.
    """
    def setUp(self):
        """
        this also tests the ability to read touchstone files
        without an error
        """
        self.test_dir = os.path.dirname(os.path.abspath(__file__))+'/'
        self.ntwk1 = rf.Network(os.path.join(self.test_dir, 'ntwk1.s2p'))
        self.ntwk2 = rf.Network(os.path.join(self.test_dir, 'ntwk2.s2p'))
        self.ntwk3 = rf.Network(os.path.join(self.test_dir, 'ntwk3.s2p'))
        self.freq = rf.Frequency(75,110,101,'ghz')
        self.cpw =  CPW(self.freq, w=10e-6, s=5e-6, ep_r=10.6)
        l1 = self.cpw.line(0.20, 'm', z0=50)
        l2 = self.cpw.line(0.07, 'm', z0=50)
        l3 = self.cpw.line(0.47, 'm', z0=50)
        self.l2 = l2
        freq = Frequency(0, 9, 10, 'GHz')
        m50 = DefinedGammaZ0(frequency = freq, z0_port = 50, z0 = 50)
        self.o1 = m50.open()
        self.splitter = m50.splitter(nports = 3, z0 = [10, 20, 30])
        self.splitter.port_names = ["a", "b", "c"]
        self.thru = concat_ports([m50.thru()] * 2, port_order='second')
        self.thru.renormalize([1, 2, 3, 4])
        self.Fix = concat_ports([l1, l1, l1, l1])
        self.DUT = concat_ports([l2, l2, l2, l2])
        self.Meas = concat_ports([l3, l3, l3, l3])
        self.Fix2 = concat_ports([l1, l1, l1, l1], port_order='first')
        self.DUT2 = concat_ports([l2, l2, l2, l2], port_order='first')
        self.Meas2 = concat_ports([l3, l3, l3, l3], port_order='first')
        self.fet = rf.Network(os.path.join(self.test_dir, 'fet.s2p'))
        self.rng = np.random.default_rng()
        self.ntwk_noise = rf.Network(os.path.join(self.test_dir,'ntwk_noise.s2p'))

    def test_network_copy(self):
        n = self.ntwk1
        n._ext_attrs['_is_circuit_port'] = True
        n2 = n.copy()
        self.assertEqual( n.frequency, n2.frequency)
        self.assertNotEqual( id(n.frequency), id(n2.frequency))
        self.assertNotEqual( id(n.frequency.f), id(n2.frequency.f))

        n.frequency.f[0] = 0
        self.assertNotEqual(n2.frequency.f[0], 0)

        self.assertEqual(True, n2._ext_attrs.get('_is_circuit_port', False))

    def test_two_port_reflect(self):
        number_of_data_points = 10
        f = rf.Frequency.from_f(np.linspace(2e6, 3e6, number_of_data_points), unit="Hz")
        n=rf.Network(frequency=f, s=np.linspace(0.1, .8, number_of_data_points), name='test')
        n2 = two_port_reflect(n, n)
        self.assertEqual(n2.name, n.name + '-' + n.name )
        self.assertEqual(n2.s.shape, (number_of_data_points, 2, 2))
        np.testing.assert_array_equal(n2.s[:, 0, 1], np.zeros(number_of_data_points))
        np.testing.assert_array_equal(n2.s[:, 0, 0], n.s.flatten())

        n2 = two_port_reflect(n, n, name = 'new_name')
        self.assertEqual(n2.name, 'new_name' )

    def test_network_empty_frequency_range(self):
        number_of_data_points = 10
        f = rf.Frequency.from_f(np.linspace(2e6, 3e6, number_of_data_points), unit="Hz")
        n=rf.Network(
            frequency=f,
            s=np.linspace(0.1, .8, number_of_data_points),
            name='test',
            z0=np.linspace(50, 50.1,number_of_data_points ))
        empty_network = n[n.f < 0]
        self.assertIn('1-Port Network', repr(empty_network))

    def test_network_sequence_frequency_with_f_unit(self):
        n=rf.Network(frequency=self.freq.f, f_unit=self.freq.unit)
        np.allclose(n.f, self.freq.f)
        n=rf.Network(f=self.freq.f, f_unit=self.freq.unit)
        np.allclose(n.f, self.freq.f)

    def test_configured_unit_preserves_raw_frequency_input(self):
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "GHz"):
            raw_hz = rf.Network(f=[1e6, 2e6], s=[0.1, 0.2])
            explicit = rf.Network(f=[1, 2], f_unit="MHz", s=[0.1, 0.2])
            sequence = rf.Network(frequency=[1, 2], f_unit="MHz", s=[0.1, 0.2])
            self.assertEqual(rf.constants.FREQ_UNIT_DEFAULT, "GHz")

        for network, unit, scaled in (
            (raw_hz, "GHz", [0.001, 0.002]),
            (explicit, "MHz", [1, 2]),
            (sequence, "MHz", [1, 2]),
        ):
            with self.subTest(unit=unit, network=network):
                self.assertEqual(network.frequency.unit, unit)
                np.testing.assert_array_equal(network.f, [1e6, 2e6])
                np.testing.assert_allclose(network.frequency.f_scaled, scaled)

    def test_configured_unit_does_not_mutate_source_frequencies(self):
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", None):
            original = rf.Frequency.from_f([1, 2], unit="MHz")
        for default, f_unit, expected in (("GHz", None, "GHz"), ("GHz", "kHz", "kHz"), (None, "kHz", "kHz")):
            with self.subTest(default=default, f_unit=f_unit), patch.object(rf.constants, "FREQ_UNIT_DEFAULT", default):
                network = rf.Network(frequency=original, noise_freq=original, s=[0.1, 0.2], f_unit=f_unit)
                for frequency in (network.frequency, network.noise_freq):
                    self.assertIsNot(frequency, original)
                    self.assertEqual(frequency.unit, expected)
                    np.testing.assert_array_equal(frequency.f, [1e6, 2e6])

        self.assertEqual(original.unit, "MHz")
        np.testing.assert_array_equal(original.f, [1e6, 2e6])

    def test_timedomain(self):
        t = self.ntwk1.s11.s_time
        s = self.ntwk1.s11.s
        self.assertTrue(len(t)== len(s))

    def test_time_gate(self):
        ntwk = self.ntwk1
        gated = self.ntwk1.s11.time_gate(0,.2, t_unit='ns')
        self.assertTrue(len(gated)== len(ntwk))

    def test_windowed_matched_thru(self):
        s = np.zeros((4, 2, 2), dtype=complex)
        s[:, 0, 1] = s[:, 1, 0] = 1
        ntwk = rf.Network(f=[1, 2, 3, 4], f_unit='GHz', s=s)

        # The periodic Hann window sums to 2. Normalization doubles the
        # transmission terms and leaves both reflection terms at zero.
        expected = np.zeros_like(s)
        expected[:, 0, 1] = expected[:, 1, 0] = [0, 1, 2, 1]
        np.testing.assert_allclose(ntwk.windowed('hann').s, expected)

    def test_windowed_zero_after_windowing(self):
        # The Hann window removes the only nonzero sample.
        ntwk = rf.Network(f=[1, 2, 3, 4], f_unit='GHz', s=[1, 0, 0, 0])
        np.testing.assert_array_equal(ntwk.windowed('hann').s, np.zeros_like(ntwk.s))

    def test_time_gate_custom_window(self):
        for window in ["hamming", ('kaiser', 6)]:
            gated1 = self.ntwk1.s11.time_gate(0,.2, t_unit='ns', window=window, fft_window=window)

            # the time-domain gate is symmetric, the frequency-domain window is periodic
            gate_window = partial(signal.get_window, window, fftbins=False)
            fft_window = partial(signal.get_window, window)

            gated2 = self.ntwk1.s11.time_gate(0,.2, t_unit='ns', window=gate_window, fft_window=fft_window)
            assert gated1 == gated2

    def test_time_gate_preserves_flat_response(self):
        """A flat response gated around t=0 must come back unchanged.

        The gate is a symmetric window whose peak sample sits on t = 0, so the zero-lag term
        of the frequency-domain kernel is exactly one and a constant reflection coefficient is
        passed through untouched. A periodic window is symmetric about sample `window_width / 2`
        instead, which puts the peak half a sample late and scales the gated data by a constant
        slightly below one.
        """
        s0 = 0.9 - 0.3j

        # Sweep an even and an odd number of frequency points and an even and an odd
        # half-width k. The resulting gate width 2 * k + 1 is always odd, which is
        # intended: only an odd window has a single center sample on which
        # gate(t = 0) = 1 can be imposed, so the invariant does not apply to even widths.
        for npoints in (256, 257):
            freq = Frequency(67, 110, npoints, unit='GHz')
            ntwk = rf.Network(frequency=freq, s=np.full(npoints, s0))
            dt = 1 / (npoints * freq.step)

            for k in (20, 21):
                # gate edges placed exactly on time samples, so that the gate covers
                # the 2 * k + 1 samples centered on t = 0 without any rounding ambiguity
                for method, kwargs in (('convolution', {'conv_mode': 'wrap'}),
                                       ('convolution', {'conv_mode': 'reflect'}),
                                       ('fft', {'fft_window': None})):
                    gated = ntwk.time_gate(center=0, span=2 * k * dt, t_unit='s',
                                           window=('kaiser', 10), method=method, **kwargs)
                    np.testing.assert_allclose(
                        gated.s.flatten(), s0, rtol=1e-12, atol=1e-12,
                        err_msg=f'npoints={npoints}, k={k}, method={method}, {kwargs}')

    def test_time_gate_spans_closed_interval(self):
        """The gate covers the closed sample interval [start, stop], both edges included."""
        npoints = 128
        freq = Frequency(1, npoints, npoints, unit='GHz')
        dt = 1 / (npoints * freq.step)
        center_idx = npoints // 2
        k = 10

        # impulses on the two gate edge samples and on the first sample outside the gate
        t_domain = np.zeros(npoints, dtype=complex)
        t_domain[[center_idx - k, center_idx + k, center_idx + k + 1]] = 1
        ntwk = rf.Network(frequency=freq, s=np.fft.fft(np.fft.ifftshift(t_domain)))

        t_expected = t_domain.copy()
        t_expected[center_idx + k + 1] = 0
        expected = np.fft.fft(np.fft.ifftshift(t_expected))

        # a boxcar gate keeps the samples it covers untouched, so this pins the gate
        # support without depending on the shape of the window
        for method, kwargs in (('fft', {'fft_window': None}),
                               ('convolution', {'conv_mode': 'wrap'})):
            gated = ntwk.time_gate(center=0, span=2 * k * dt, t_unit='s',
                                   window='boxcar', method=method, **kwargs)
            np.testing.assert_allclose(gated.s.flatten(), expected, rtol=1e-12, atol=1e-12,
                                       err_msg=f'method={method}, {kwargs}')

    def test_time_gate_raises(self):
        ntwk = self.ntwk1
        with pytest.warns(DeprecationWarning, match="Time unit not passed"):
            gated = self.ntwk1.s11.time_gate(0,.2)

        self.assertTrue(len(gated)== len(ntwk))

        with pytest.warns(DeprecationWarning, match="Time unit not passed"):
            gated = self.ntwk1.s11.time_gate(0,.2, t_unit='')
        self.assertTrue(len(gated)== len(ntwk))

    def test_autogate(self):
        l1 = self.cpw.line(0.1, 'm', z0=50)
        l2 = self.cpw.line(0.1, 'm', z0=30)
        l3 = self.cpw.line(0.1, 'm', z0=50)

        ntwk = l1 ** l2 ** l3

        # Auto gate should not raise
        gated = ntwk.s11.time_gate()
        self.assertTrue(len(gated)== len(ntwk))

    def test_autogate_ignores_t_unit(self):
        """In auto-gate mode `t_unit` has nothing to label, so it must not change the result.

        `t_unit` states the unit of `start`, `stop`, `center` and `span`. When all four are
        None the gate is determined by the data alone: the centre is the tallest time-domain
        peak and the span is the distance to the second tallest. Passing a different unit for
        arguments that were not passed cannot move the gate.

        The gate edges land on the same integer sample indices whatever the unit, so all three
        networks come out of identical FFT operations and the comparison is exact.

        The second assertion pins the gate against a reference built here, without calling
        `time_gate()`: two reflections are placed by hand at -8 and +20 samples from t = 0, so
        the documented auto-gate rule (centre on the tallest peak, span equal to the distance
        between the two tallest) puts a boxcar over the closed sample interval [20-14, 20+14].

        The third assertion covers the mixed case, where one of centre and span is given and
        the other is detected. The given one is expressed in `t_unit` and the detected one is
        not, so the gate must land on the same samples for every unit there too.
        """
        npoints = 128
        freq = Frequency(1, npoints, npoints, unit='GHz')
        dt = 1 / (npoints * freq.step)
        center_idx = npoints // 2  # index of t = 0 on the fftshift-ed time axis

        # a 1e-9 floor keeps s_time_db finite for the peak finder; it is 180 dB below the
        # reflections and cannot move them
        t_domain = np.full(npoints, 1e-9, dtype=complex)
        t_domain[center_idx - 8] = 0.4
        t_domain[center_idx + 20] = 1.0
        ntwk = rf.Network(frequency=freq, s=np.fft.fft(np.fft.ifftshift(t_domain)))

        # a boxcar gate and no frequency-domain window keep the covered samples untouched,
        # so the result is pinned without depending on the shape of any window
        gated = {unit: ntwk.time_gate(window='boxcar', fft_window=None, t_unit=unit)
                 for unit in ('s', 'ns', 'ps')}

        for unit in ('s', 'ps'):
            np.testing.assert_array_equal(
                gated[unit].s, gated['ns'].s,
                err_msg=f"auto-gate result differs between t_unit='{unit}' and t_unit='ns'")

        s_td = np.fft.fftshift(np.fft.ifft(ntwk.s[:, 0, 0]))
        lo, hi = center_idx + 20 - 14, center_idx + 20 + 14
        reference_td = np.zeros(npoints, dtype=complex)
        reference_td[lo:hi + 1] = s_td[lo:hi + 1]
        reference = np.fft.fft(np.fft.ifftshift(reference_td))

        for unit in ('s', 'ns', 'ps'):
            np.testing.assert_array_equal(
                gated[unit].s[:, 0, 0], reference,
                err_msg=f"auto-gate with t_unit='{unit}' does not match the hand-built gate")

        # mixed case: one bound comes from the caller in t_unit, the other is detected
        per_second = {'s': 1.0, 'ns': 1e9, 'ps': 1e12}
        for unit, factor in per_second.items():
            for given in ({'center': 20 * dt * factor}, {'span': 28 * dt * factor}):
                mixed = ntwk.time_gate(window='boxcar', fft_window=None, t_unit=unit, **given)
                np.testing.assert_array_equal(
                    mixed.s[:, 0, 0], reference,
                    err_msg=f"t_unit='{unit}' with {given} does not match the hand-built gate")

    def test_lpi(self):
        """Test low pass impulse response against data generated with METAS VNA Tools."""

        path = Path(self.test_dir) / "metas_tdr"

        for fname in ["short_10ps_dc_50g", "short_10ps_dc_40g"]:

            netw = rf.Network(path / f"{fname}.s1p")
            ref = np.loadtxt(path / f"{fname}_low_pass_impulse.csv", skiprows=1, delimiter=";")
            t, y = netw.impulse_response(window="boxcar", pad=0, squeeze=True)

            np.testing.assert_allclose(ref[:,0], t * 1e12, rtol=2e-5)
            np.testing.assert_allclose(ref[:,1], y, rtol=5e-5)

    def test_lps(self):
        """Test low pass step response against data generated with METAS VNA Tools."""
        path = Path(self.test_dir) / "metas_tdr"

        for fname in ["short_10ps_dc_50g", "short_10ps_dc_40g"]:
            netw = rf.Network(path / f"{fname}.s1p")
            ref = np.loadtxt(path / f"{fname}_low_pass_step.csv", skiprows=1, delimiter=";")
            t, y = netw.step_response(window="boxcar", pad=0, squeeze=True)

            np.testing.assert_allclose(ref[:, 0], t * 1e12, rtol=2e-5)
            np.testing.assert_allclose(ref[:, 1], y, rtol=5e-5)

    def test_bpi(self):
        """Test band pass impulse response against data generated with METAS VNA Tools."""
        path = Path(self.test_dir) / "metas_tdr"
        for window in ["boxcar", None]:
            # Check if window=None equals to window="boxcar"
            for fname in ["short_10ps_dc_50g", "short_10ps_dc_40g", "short_10ps_10g_50g", "short_10ps_10g_40g"]:

                netw = rf.Network(path / f"{fname}.s1p")
                ref = np.loadtxt(path / f"{fname}_band_pass_impulse.csv", skiprows=1, delimiter=";")
                t, y = netw.impulse_response(window=window, pad=0, squeeze=True, bandpass=True)

                np.testing.assert_allclose(ref[:,0], t * 1e12, rtol=2e-5)
                np.testing.assert_allclose(ref[:,1], np.abs(y), atol=1e-5)

    def test_auto_use_bandpass(self):
        path = Path(self.test_dir) / "metas_tdr"

        for fname in ["short_10ps_dc_50g", "short_10ps_10g_50g"]:

            netw = rf.Network(path / f"{fname}.s1p")
            t, _y = netw.impulse_response(window="boxcar", pad=0, squeeze=True)
            if netw.frequency.start == 0:
                assert len(t) == 2 * len(netw) - 1
            else:
                assert len(t) == len(netw)



    def test_time_transform_v2(self):
        spb = (4, 5)
        data_rate = 5e9
        num_taps = (100, 101)
        for i in range(2):
            tps = 1. / spb[i] / data_rate
            num_points = spb[i] * num_taps[i]
            # Frequency terms should NOT contain Nyquist frequency if number of points is odd
            freq = np.fft.rfftfreq(num_points, d=tps)

            dut = self.ntwk1.copy()
            freq_valid = freq[np.logical_and(freq >= dut.f[0], freq <= dut.f[-1])]
            dut.interpolate_self(rf.Frequency.from_f(freq_valid, unit='hz'))

            dut_dc = dut.extrapolate_to_dc()
            t, y = dut_dc.s21.impulse_response(n=num_points)
            self.assertEqual(len(t), num_points)
            self.assertEqual(len(y), num_points)
            np.testing.assert_allclose(np.diff(t), tps, rtol=1e-9, atol=0)
            t, y = dut_dc.s21.step_response(n=num_points)
            self.assertEqual(len(t), num_points)
            self.assertEqual(len(y), num_points)
            np.testing.assert_allclose(np.diff(t), tps, rtol=1e-9, atol=0)

    def test_time_transform_zero_delay(self):
        df = 1e9
        for n in (8, 9, 64, 65):
            expected_t = np.fft.fftshift(np.fft.fftfreq(n, df))
            for bandpass in (False, True):
                with self.subTest(n=n, bandpass=bandpass):
                    npoints = n if bandpass else n // 2 + 1
                    freq = rf.Frequency.from_f(np.arange(npoints) * df, unit='Hz')
                    netw = rf.Network(frequency=freq, s=np.ones(npoints))

                    t, y = netw.impulse_response(window=None, n=n, bandpass=bandpass)
                    np.testing.assert_allclose(t, expected_t, rtol=1e-12, atol=0)
                    self.assertEqual(t[np.argmax(np.abs(y))], 0)

                    if not bandpass:
                        t_step, _ = netw.step_response(window=None, n=n)
                        np.testing.assert_array_equal(t_step, t)

    def test_impulse_response_dirac(self):
        """
        Test if the impulse response of a perfect transmission line is pure Dirac
        """
        f_points = 10
        freq = rf.Frequency.from_f(np.arange(f_points), unit='Hz')
        s = np.ones(10)
        netw = rf.Network(frequency=freq, s=s)

        t, y = netw.impulse_response("boxcar", pad=0)

        y_true = np.zeros_like(y)
        y_true[t == 0] = 1
        np.testing.assert_almost_equal(y, y_true)

    def test_time_transform_nonlinear_f(self):
        netw_nonlinear_f = rf.Network(os.path.join(self.test_dir, 'ntwk_arbitrary_frequency.s2p'))
        with self.assertRaises(NotImplementedError):
            netw_nonlinear_f.s11.step_response()

    def test_time_transform(self):
        with self.assertWarns(RuntimeWarning):
            self.ntwk1.s11.step_response()

    def test_time_transform_multiport(self):
        dut_dc = self.ntwk1.extrapolate_to_dc()

        y1 = np.zeros((1000, dut_dc.nports, dut_dc.nports))

        for (i,j) in dut_dc.port_tuples:
            oneport = getattr(dut_dc, f's{i+1}{j+1}')
            t1, y1[:,i,j] = oneport.step_response(n=1000)

        t2, y2 = dut_dc.step_response(n=1000)

        np.testing.assert_almost_equal(t1, t2)
        np.testing.assert_almost_equal(y1, y2)

    def test_time_transform_squeeze(self):
        dut_dc = self.ntwk1.extrapolate_to_dc()
        assert dut_dc.s11.step_response()[1].ndim == 1
        assert dut_dc.s11.step_response(squeeze=False)[1].ndim == 3
        assert dut_dc.step_response()[1].ndim == 3
        assert dut_dc.step_response(squeeze=False)[1].ndim == 3

    def test_time_zoom_matches_full_response(self):
        """Zooming onto the time points of the full response returns the same values."""
        dut_dc = self.ntwk1.extrapolate_to_dc()
        for window in (None, "hamming", ("kaiser", 6)):
            for npoints in (len(dut_dc), len(dut_dc) - 1):
                netw = dut_dc[:npoints]
                for bandpass in (False, True):
                    with self.subTest(window=window, npoints=npoints, bandpass=bandpass):
                        t, y = netw.impulse_response(window=window, bandpass=bandpass)
                        part = slice(len(t) // 3, len(t) // 2 + 7)
                        t_zoom, y_zoom = netw.impulse_response(
                            window=window, bandpass=bandpass, t_span=(t[part][0], t[part][-1]), n=len(t[part]))
                        np.testing.assert_allclose(t_zoom, t[part], rtol=0, atol=1e-9 * t[-1])
                        np.testing.assert_allclose(y_zoom, y[part], rtol=0, atol=1e-12)
                        self.assertEqual(np.iscomplexobj(y_zoom), bandpass)

                with self.subTest(window=window, npoints=npoints, response="step"):
                    t, y = netw.step_response(window=window)
                    for part in (slice(None), slice(len(t) // 3, len(t) // 2 + 7)):
                        t_zoom, y_zoom = netw.step_response(
                            window=window, t_span=(t[part][0], t[part][-1]), n=len(t[part]))
                        np.testing.assert_allclose(t_zoom, t[part], rtol=0, atol=1e-9 * t[-1])
                        np.testing.assert_allclose(y_zoom, y[part], rtol=0, atol=1e-11)

    def test_time_zoom_matches_padded_response(self):
        """Between the points of the full response, zooming agrees with zero padding."""
        netw = self.ntwk1.extrapolate_to_dc().s21
        m, pad = len(netw), 9 * len(self.ntwk1)
        for bandpass in (False, True):
            with self.subTest(bandpass=bandpass):
                t, y = netw.impulse_response(pad=pad, bandpass=bandpass)
                # the inverse FFT divides by its length, which includes the padding
                y = y * (len(t) / (m if bandpass else 2 * m - 1))
                part = slice(len(t) // 2 - 20, len(t) // 2 + 200)
                _, y_zoom = netw.impulse_response(
                    bandpass=bandpass, t_span=(t[part][0], t[part][-1]), n=len(t[part]))
                np.testing.assert_allclose(y_zoom, y[part], rtol=0, atol=1e-12)

    def test_time_zoom_metas(self):
        """Test zoomed responses against data generated with METAS VNA Tools."""
        path = Path(self.test_dir) / "metas_tdr"
        for fname in ["short_10ps_dc_50g", "short_10ps_dc_40g"]:
            netw = rf.Network(path / f"{fname}.s1p")
            for kind, func in (("impulse", netw.impulse_response), ("step", netw.step_response)):
                with self.subTest(fname=fname, kind=kind):
                    ref = np.loadtxt(path / f"{fname}_low_pass_{kind}.csv", skiprows=1, delimiter=";")
                    ref = ref[len(ref) // 2 - 10:len(ref) // 2 + 30]
                    t, y = func(window="boxcar", t_span=(ref[0, 0] * 1e-12, ref[-1, 0] * 1e-12), n=len(ref))
                    np.testing.assert_allclose(y, ref[:, 1], rtol=0, atol=1e-4)

    def test_time_zoom_finds_delay(self):
        """A delay between two points of the full response is found by zooming."""
        freq = rf.Frequency(0, 10, 101, unit="GHz")
        delay = 1.22e-9
        gamma = 0.5
        netw = rf.Network(frequency=freq, s=gamma * np.exp(-2j * np.pi * freq.f * delay), z0=50)

        t, y = netw.impulse_response(window=None)
        assert abs(t[np.argmax(y)] - delay) > 20e-12

        t, y = netw.impulse_response(window=None, t_span=(1.2e-9, 1.3e-9), n=1001)
        assert len(t) == 1001
        np.testing.assert_allclose(t[np.argmax(y)], delay, rtol=0, atol=0.06e-12)
        np.testing.assert_allclose(y.max(), gamma, rtol=1e-6)

        # the step response rises to gamma, and is half way up at the delay
        t, y = netw.step_response(t_span=(0.5e-9, 2e-9), n=1501)
        np.testing.assert_allclose([y[0], y[-1]], [0, gamma], rtol=0, atol=5e-3)
        np.testing.assert_allclose(np.interp(gamma / 2, y, t), delay, rtol=0, atol=2e-12)

    def test_time_zoom_shape(self):
        dut_dc = self.ntwk1.extrapolate_to_dc()
        kwargs = {"t_span": (0, 1e-10), "n": 50}
        for name in ("impulse_response", "step_response"):
            with self.subTest(name=name):
                t, y = getattr(dut_dc, name)(**kwargs)
                assert t.shape == (50,)
                assert y.shape == (50, 2, 2)
                assert getattr(dut_dc.s11, name)(**kwargs)[1].shape == (50,)
                assert getattr(dut_dc.s11, name)(squeeze=False, **kwargs)[1].shape == (50, 1, 1)

                for i, j in dut_dc.port_tuples:
                    _, y_oneport = getattr(getattr(dut_dc, f"s{i + 1}{j + 1}"), name)(**kwargs)
                    np.testing.assert_allclose(y[:, i, j], y_oneport, rtol=0, atol=1e-12)

                # without n, there are as many points as in the full response
                assert len(getattr(dut_dc, name)(t_span=(0, 1e-10))[0]) == len(getattr(dut_dc, name)()[0])

    def test_time_zoom_invalid_arguments(self):
        dut_dc = self.ntwk1.extrapolate_to_dc().s11
        nonlinear = rf.Network(os.path.join(self.test_dir, 'ntwk_arbitrary_frequency.s2p')).s11
        for name in ("impulse_response", "step_response"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "pad"):
                    getattr(dut_dc, name)(t_span=(0, 1e-9), pad=10)
                for t_span in ((1e-9, 0), (0, 0), (0, np.nan)):
                    with self.assertRaisesRegex(ValueError, "t_span"):
                        getattr(dut_dc, name)(t_span=t_span)
                for n in (0, 1):
                    with self.assertRaisesRegex(ValueError, "n must be at least 2"):
                        getattr(dut_dc, name)(t_span=(0, 1e-9), n=n)
                with self.assertRaises(NotImplementedError):
                    getattr(nonlinear, name)(t_span=(0, 1e-9))

    def test_time_zoom_step_response_period(self):
        """The zoomed step response is limited to half a period on both sides of zero."""
        dut_dc = self.ntwk1.extrapolate_to_dc().s11
        half = 0.5 / dut_dc.frequency.step
        for t_span in ((-1.01 * half, 0), (0, 1.01 * half)):
            with self.assertRaisesRegex(ValueError, "half a period"):
                dut_dc.step_response(t_span=t_span)
            # the impulse response is periodic, so it has no such limit
            dut_dc.impulse_response(t_span=t_span)

        # the limits themselves are allowed, also if they are rounded up
        dut_dc.step_response(t_span=(-half, half))
        dut_dc.step_response(t_span=(np.nextafter(-half, -1), np.nextafter(half, 1)))

    def test_zoom_ifft(self):
        """Compare zoom_ifft with the sum it stands for."""
        rng = np.random.default_rng(0)
        x = rng.normal(size=(40, 2, 3)) + 1j * rng.normal(size=(40, 2, 3))
        step = 25e6
        t_span, n = (-13e-9, 8e-9), 73
        phase = np.exp(2j * np.pi * step * np.outer(np.linspace(*t_span, n), np.arange(len(x))))

        y = rf.time.zoom_ifft(x, t_span, n, step)
        np.testing.assert_allclose(y, np.einsum("ti,i...->t...", phase, x) / 40, rtol=0, atol=1e-13)

        with self.assertRaisesRegex(ValueError, "n must be at least 2"):
            rf.time.zoom_ifft(x, t_span, 1, step)

        y = rf.time.zoom_ifft(x, t_span, n, step, onesided=True)
        phase[:, 1:] *= 2
        np.testing.assert_allclose(y, np.einsum("ti,i...->t...", phase, x).real / 79, rtol=0, atol=1e-13)

    def test_constructor_empty(self):
        rf.Network()

    def test_constructor_from_values(self):
        rf.Network(f=[1,2],s=[1,2],z0=[1,2] )

    def test_constructor_from_touchstone(self):
        rf.Network(os.path.join(self.test_dir, 'ntwk1.s2p'))

    def test_constructor_from_touchstone_special_encoding(self):
        " Test creating Network from Touchstone file with various file encodings."
        filename_latin1 = os.path.join(self.test_dir, '../io/tests/test_encoding_ISO-8859-1.s2p')
        filename_utf8 = os.path.join(self.test_dir, '../io/tests/test_encoding_UTF-8-SIG.s2p')

        ntwk1 = rf.Network(filename_latin1)
        ntwk1_ = rf.Network(filename_latin1, encoding='latin_1')
        self.assertEqual(ntwk1.comments, ntwk1_.comments)

        ntwk2 = rf.Network(filename_utf8, encoding='utf_8_sig')
        self.assertEqual(ntwk1.comments, ntwk2.comments)

    def test_constructor_from_hfss_touchstone(self):
        # HFSS can provide the port characteristic impedances in its generated touchstone file.
        # Check if reading a HFSS touchstone file with non-50Ohm impedances
        ntwk_hfss = rf.Network(os.path.join(self.test_dir, 'hfss_threeport_DB.s3p'))
        self.assertFalse(np.isclose(ntwk_hfss.z0[0,0], 50))

    def test_constructor_from_pathlib(self):
        rf.Network(Path(self.test_dir) / 'ntwk1.ntwk')

    def test_constructor_from_pickle(self):
        rf.Network(os.path.join(self.test_dir, 'ntwk1.ntwk'))

    def test_constructor_from_fid_touchstone(self):
        filename= os.path.join(self.test_dir, 'ntwk1.s2p')
        with open(filename,'rb') as fid:
            rf.Network(fid)
        with open(filename) as fid:
            rf.Network(fid)

    def test_constructor_from_stringio(self):
        filename= os.path.join(self.test_dir, 'ntwk1.s2p')
        with open(filename) as fid:
            data = fid.read()
            sio = io.StringIO(data)
            sio.name = os.path.basename(filename) # hack a bug to touchstone reader
            rf.Network(sio)

    def test_constructor_from_stringio_hfss(self):
        filename = os.path.join(self.test_dir, 'hfss_oneport.s1p')
        with open(filename) as fid:
            data = fid.read()
            sio = io.StringIO(data)
            sio.name = os.path.basename(filename) # hack a bug to touchstone reader
            rf.Network(sio)

    def test_constructor_from_stringio_name_kwawrg(self):
        filename = os.path.join(self.test_dir, 'ntwk1.s2p')
        with open(filename) as fid:
            data = fid.read()
            sio = io.StringIO(data)
            rf.Network(sio, name=filename)

    def test_different_ext(self):
        filename= os.path.join(self.test_dir, 'ntwk1.s2p')
        for par in ["g", "h", "s", "y", "z"]:
            with open(filename) as fid:
                data = fid.read()
                sio = io.StringIO(data)
                sio.name = f"test.{par}2p"
                rf.Network(sio)

    def test_constructor_from_parameters(self):
        """Test creating Network from all supported parameters
        with default z0 and specified z0.
        """
        random_z0 = self.rng.uniform(0.1, 1, (1, 2)) + \
                1j*self.rng.uniform(0.1, 1, (1, 2))
        for z0 in [None, random_z0]:
            for param in rf.Network.PRIMARY_PROPERTIES:
                params = self.rng.uniform(0.1, 1, (1, 2, 2)) + \
                        1j*self.rng.uniform(0.1, 1, (1, 2, 2))
                kwargs = {param:params}
                if z0 is not None:
                    kwargs['z0'] = z0
                net = rf.Network(**kwargs)
                if z0 is not None:
                    np.testing.assert_allclose(net.z0, z0)
                np.testing.assert_allclose(getattr(net, param), params)

    def test_constructor_from_parameters2(self):
        """Test creating Network from all supported parameters
        with default z0 and specified z0.
        Multiple frequency points and z0 broadcasted
        """
        random_z0 = self.rng.uniform(0.1, 1, 2) + \
                1j*self.rng.uniform(0.1, 1, 2)
        for z0 in [None, random_z0]:
            for param in rf.Network.PRIMARY_PROPERTIES:
                params = self.rng.uniform(0.1, 1, (5, 2, 2)) + \
                        1j*self.rng.uniform(0.1, 1, (5, 2, 2))
                kwargs = {param:params}
                if z0 is not None:
                    kwargs['z0'] = z0
                net = rf.Network(**kwargs)
                if z0 is not None:
                    # Network z0 is broadcasted
                    np.testing.assert_allclose(net.z0[0,:], z0)
                np.testing.assert_allclose(getattr(net, param), params)

    def test_constructor_invalid_networks(self):
        with pytest.raises(Exception) as e_info:
            # z0 size doesn't match
            rf.Network(s=np.zeros((2,2,2)), z0=[1,2,3])
        with pytest.raises(Exception) as e_info:
            # z0 size doesn't match, Z-parameters
            rf.Network(z=np.zeros((2,2,2)), z0=[1,2,3])
        with pytest.raises(Exception) as e_info:
            # Invalid s shape, non-square matrix
            rf.Network(s=np.zeros((2,2,1)))
        with pytest.raises(Exception) as e_info:
            # invalid s shape, too many dimensions
            rf.Network(s=np.zeros((1,2,2,2)))
        with pytest.raises(Exception) as e_info:
            # Multiple input parameters
            rf.Network(s=1, z=1)

    def test_zipped_touchstone(self):
        zippath = os.path.join(self.test_dir, 'ntwks.zip')
        fname = 'ntwk1.s2p'
        rf.Network.zipped_touchstone(fname, zipfile.ZipFile(zippath))

    def test_open_saved_touchstone(self):
        with tempfile.TemporaryDirectory() as tempdir:
            self.ntwk1.write_touchstone('ntwk1Saved1',dir=tempdir)
            ntwk1Saved = rf.Network(os.path.join(tempdir, 'ntwk1Saved1.s2p'))
            self.assertEqual(self.ntwk1, ntwk1Saved)

            # Test that it still works with Pathlib objects
            self.ntwk1.write_touchstone(Path(tempdir) / 'ntwk1Saved2')
            ntwk1Saved = rf.Network(Path(tempdir) / 'ntwk1Saved2.s2p')
            self.assertEqual(self.ntwk1, ntwk1Saved)

    def test_write_touchstone(self):
        ports = 2
        s_random = self.rng.uniform(-1, 1, (self.freq.npoints, ports, ports)) +\
                1j * self.rng.uniform(-1, 1, (self.freq.npoints, ports, ports))
        random_z0 = self.rng.uniform(1, 100, (self.freq.npoints, ports)) +\
                    1j * self.rng.uniform(-100, 100, (self.freq.npoints, ports))
        ntwk = rf.Network(s=s_random, frequency=self.freq, z0=random_z0, name='test_ntwk', s_def='traveling')

        # Writing a network with non-constant z0 should raise
        with pytest.raises(ValueError) as e_info:
            snp = ntwk.write_touchstone(return_string=True)

        # Writing Touchstone and reading it back
        snp = ntwk.write_touchstone(return_string=True, write_z0=True)

        strio = io.StringIO(snp)
        # Required for reading touchstone file
        strio.name = f'StringIO.s{ports}p'
        ntwk2 = rf.Network(strio)

        np.testing.assert_allclose(ntwk2.s, s_random)
        np.testing.assert_allclose(ntwk2.z0, random_z0)

        # Renormalize output to 50 ohms
        snp = ntwk.write_touchstone(return_string=True, r_ref=50)

        # Network should not have been modified
        self.assertTrue(np.all(ntwk.s == s_random))
        self.assertTrue(np.all(ntwk.z0 == random_z0))

        # Read back the written touchstone
        strio = io.StringIO(snp)
        strio.name = f'StringIO.s{ports}p'
        ntwk2 = rf.Network(strio)

        # Renormalize original network to match the written one
        ntwk.renormalize(50)

        np.testing.assert_allclose(ntwk.s, ntwk2.s)
        np.testing.assert_allclose(ntwk.z0, ntwk2.z0)

        ntwk.z0[0, 0] = 1
        # Writing network with non-constant real z0 should fail without r_ref
        with pytest.raises(ValueError) as e_info:
            snp = ntwk.write_touchstone(return_string=True)
        ntwk.z0[0, 0] = 50

        ntwk.renormalize(50 + 1j)

        # Writing complex characteristic impedance should fail
        with pytest.raises(ValueError) as e_info:
            snp = ntwk.write_touchstone(return_string=True)

    def test_write_touchstone_single_noise_frequency(self):
        for frequencies in ([76], [75, 76]):
            frequency = rf.Frequency.from_f(frequencies, unit="GHz")
            s = np.tile([[[0.1, 0.02], [0.75, 0.1j]]], (len(frequency), 1, 1))
            network = rf.Network(frequency=frequency, s=s, z0=50, name="sample")
            network.set_noise_a(rf.Frequency.from_f([76], unit="GHz"), 3.3, 0.2 + 0.2j, 250)

            stream = io.StringIO(network.write_touchstone(return_string=True))
            stream.name = "sample.s2p"
            restored = rf.Network(stream)

            np.testing.assert_array_equal(restored.f, network.f)
            np.testing.assert_allclose(restored.s, network.s)
            np.testing.assert_array_equal(restored.f_noise.f, network.f_noise.f)
            np.testing.assert_allclose(restored.noise, network.noise, rtol=1e-12, atol=0)

    def test_write_touchstone_noise_frequency_unit(self):
        network = self.ntwk_noise
        network.f_noise.unit = "MHz"
        for version in ("1.0", "2.0", "2.1"):
            with self.subTest(version=version):
                stream = io.StringIO(network.write_touchstone(return_string=True, version=version))
                stream.name = "sample.s2p"
                restored = rf.Network(stream)
                np.testing.assert_array_equal(restored.f_noise.f, network.f_noise.f)

    def test_write_touchstone_noise_reference_impedance(self):
        network = self.ntwk_noise
        for version in ("1.0", "2.0", "2.1"):
            with self.subTest(version=version):
                stream = io.StringIO(network.write_touchstone(return_string=True, r_ref=75, version=version))
                stream.name = "sample.s2p"
                restored = rf.Network(stream)

                np.testing.assert_allclose(restored.z0, 75)
                np.testing.assert_allclose(restored.noise, network.noise, rtol=1e-12, atol=0)

    def test_write_touchstone_noisy(self):
        ntwk = self.ntwk_noise

        # Test with and without noise data formatting
        for use_formatting in (False, True):
            # Read back the written touchstone
            if use_formatting:
                ntwkstr = ntwk.write_touchstone(
                    return_string=True,
                    format_spec_freq='{:<6.4f}',
                    format_spec_A='\t{:>6.4f}',
                    format_spec_B='\t{:>6.4f}',
                    format_spec_nf_freq='{:<6.4f}',
                    format_spec_nf_min='\t{:<6.4f}',
                    format_spec_g_opt_mag='\t{:<6.4f}',
                    format_spec_g_opt_phase='\t{:<6.4f}',
                    format_spec_rn='\t{:<6.4f}',
                )
            else:
                ntwkstr = ntwk.write_touchstone(return_string=True)
            strio = io.StringIO(ntwkstr)
            strio.name = 'StringIO.s2p'
            new_ntwk = rf.Network(strio)

            # Only compare to original noise data, not interpolated
            ntwk.resample(ntwk.f_noise)
            new_ntwk.resample(new_ntwk.f_noise)

            # Newly written noise properties should match the original
            np.testing.assert_allclose(ntwk.f_noise.f_scaled, new_ntwk.f_noise.f_scaled)
            np.testing.assert_allclose(ntwk.nfmin, new_ntwk.nfmin)
            np.testing.assert_allclose(ntwk.nfmin_db, new_ntwk.nfmin_db)
            np.testing.assert_allclose(ntwk.g_opt, new_ntwk.g_opt)
            np.testing.assert_allclose(ntwk.rn, new_ntwk.rn)
            np.testing.assert_allclose(ntwk.z0, new_ntwk.z0)

    def test_pickling(self):
        original_ntwk = self.ntwk1
        with tempfile.NamedTemporaryFile(suffix='.ntwk') as fid:
            pickle.dump(original_ntwk, fid, protocol=2)  # Default Python2: 0, Python3: 3
            fid.seek(0)
            unpickled = pickle.load(fid)
        self.assertEqual(original_ntwk, unpickled)

    def test_stitch(self):
        tmp = self.ntwk1.copy()
        tmp.frequency = Frequency.from_f(tmp.f + tmp.f[0], 'Hz')
        with pytest.warns(rf.frequency.InvalidFrequencyWarning):
            c = rf.network.stitch(self.ntwk1, tmp)

    def test_cascade(self):
        self.assertEqual(self.ntwk1 ** self.ntwk2, self.ntwk3)
        self.assertEqual(self.Fix ** self.DUT ** self.Fix.flipped(), self.Meas)

    def test_cascade2(self):
        self.assertEqual(self.ntwk1 >> self.ntwk2, self.ntwk3)
        self.assertEqual(self.Fix2 >> self.DUT2 >> self.Fix2.flipped(), self.Meas2)

    def test_concat_ports(self):
        for idx in range(4):
            i,j = 2*idx, 2*(idx+1)
            self.assertTrue(np.allclose(self.DUT2.s[:, i:j, i:j], self.l2.s)) # check s-parameters
            self.assertTrue(np.allclose(self.DUT2.z0[:, i:j], self.l2.z0)) # check z0
        self.assertTrue(np.all(self.DUT2.port_modes == np.array(['S']*8))) # check port mode

    def test_concat_ports_port_names(self):
        """port_names must cover all ports of the concatenated network.

        They used to be copied from the first network only, which raised an
        IndexError for port_order='second' and gave a too short list otherwise.
        """
        freq = rf.Frequency(1, 1, 1, unit='GHz')

        def two_port(prefix, named=True):
            ntwk = rf.Network(frequency=freq, s=self.rng.random((1, 2, 2)), name=prefix)
            if named:
                ntwk.port_names = [f'{prefix}0', f'{prefix}1']
            return ntwk

        a, b = two_port('a'), two_port('b')
        # 'first' is front-to-back, 'second' left-to-right, see the diagrams in
        # concat_ports. The names must follow the s-parameters either way.
        self.assertEqual(concat_ports([a, b], port_order='first').port_names,
                         ['a0', 'a1', 'b0', 'b1'])
        self.assertEqual(concat_ports([a, b], port_order='second').port_names,
                         ['a0', 'b0', 'a1', 'b1'])
        self.assertEqual(concat_ports([a, b, two_port('c'), two_port('d')],
                                      port_order='first').port_names,
                         ['a0', 'a1', 'b0', 'b1', 'c0', 'c1', 'd0', 'd1'])

        # names are created for the network which doesn't have them
        self.assertEqual(concat_ports([a, two_port('b', named=False)],
                                      port_order='first').port_names,
                         ['a0', 'a1', '0', '1'])
        self.assertIsNone(concat_ports([two_port('a', named=False),
                                        two_port('b', named=False)]).port_names)

    def test_connect(self):
        self.assertEqual(connect(self.ntwk1, 1, self.ntwk2, 0) , \
            self.ntwk3)

        xformer = rf.Network()
        xformer.frequency=rf.Frequency(1, 1, 1, unit='GHz')
        xformer.s = ((0,1),(1,0))  # connects thru
        xformer.z0 = (50,25)  # transforms 50 ohm to 25 ohm
        xformer.port_names = ['50ohm', '25ohm']
        c = connect(xformer,0,xformer,1)  # connect 50 ohm port to 25 ohm port
        self.assertTrue(np.all(np.abs(c.s-rf.network.impedance_mismatch(50, 25)) < 1e-6))
        # the surviving ports are the 25 ohm port of the first xformer and the
        # 50 ohm port of the second one, in that order.
        np.testing.assert_allclose(c.z0, np.array([[25, 50]]))
        self.assertEqual(c.port_names, ['25ohm', '50ohm'])

        xformer_flip = xformer.copy()
        xformer_flip.flip()

        # Test that cascade and connect agree
        c2 = xformer_flip ** xformer_flip
        np.testing.assert_allclose(c.s, c2.s)
        np.testing.assert_allclose(c.z0, c2.z0)
        self.assertEqual(c.port_names, c2.port_names)

    def test_connect_nport_2port(self):
        freq = rf.Frequency(1, 10, npoints=10, unit='GHz')

        # create a line which can be connected to each port
        med = DefinedGammaZ0(freq)
        line = med.line(1, unit='m')
        line.z0 = [10, 20]

        for nport_portnum in [1,2,3,4,5,6,7,8]:

            # create a Nport network with port impedance i at port i
            nport = rf.Network()
            nport.frequency = freq
            nport.s = np.zeros((10, nport_portnum, nport_portnum))
            nport.z0 = np.arange(start=1, stop=nport_portnum + 1)

            # Connect the line to each port and check for port impedance
            for port in range(nport_portnum):
                nport_line = connect(nport, port, line, 0)
                if nport_portnum > 2:
                    # the connected port keeps its index
                    z0_expected = nport.z0.copy()
                    z0_expected[:,port] = line.z0[:,1]
                else:
                    # for one- and two-port networks the s-parameters are not
                    # reordered: the remaining ports of the first network come
                    # first, followed by the remaining port of the line
                    z0_expected = np.hstack(
                        (np.delete(nport.z0, port, axis=1), line.z0[:, [1]]))
                np.testing.assert_allclose(
                        nport_line.z0,
                        z0_expected
                    )

    def test_connect_2port_2port_z0_and_port_names(self):
        """Test correct ordering of z0 and port_names.

        Check that connect matches Circuit.
        """
        freq = rf.Frequency(1, 1, 1, unit='GHz')
        med = DefinedGammaZ0(freq, z0=50)

        # Two passive asymmetric two-ports
        ntwk_a = med.attenuator(-3) ** med.shunt_capacitor(1e-12) ** med.line(30, 'deg')
        ntwk_b = med.line(10, 'deg') ** med.shunt_inductor(2e-9) ** med.attenuator(-6)
        # Circuit requires named networks
        ntwk_a.name, ntwk_b.name = 'A', 'B'
        ntwk_a.port_names, ntwk_b.port_names = ['A0', 'A1'], ['B0', 'B1']

        # Different reference impedances on the two outer ports
        ntwk_a.renormalize([50, 20])
        ntwk_b.renormalize([50, 30])

        ntwk_c = connect(ntwk_a, 0, ntwk_b, 0)

        port1 = Circuit.Port(freq, 'A1', z0=20)
        port2 = Circuit.Port(freq, 'B1', z0=30)
        reference = Circuit([[(port1, 0), (ntwk_a, 1)],
                             [(ntwk_a, 0), (ntwk_b, 0)],
                             [(ntwk_b, 1), (port2, 0)]]).network

        np.testing.assert_allclose(ntwk_c.s, reference.s, atol=1e-12)
        np.testing.assert_allclose(ntwk_c.z0, reference.z0, atol=1e-12)
        self.assertEqual(ntwk_c.port_names, ['A1', 'B1'])

        # Renormalize to get port z0 differences to S-parameters
        renormalized, reference_renormalized = ntwk_c.copy(), reference.copy()
        renormalized.renormalize(50)
        reference_renormalized.renormalize(50)
        np.testing.assert_allclose(renormalized.s, reference_renormalized.s, atol=1e-12)

    def test_connect_port_names_follow_ports(self):
        """port_names must stay a list and follow the ports through connect()."""
        freq = rf.Frequency(1, 1, 1, unit='GHz')

        def nport(nports, prefix, z0):
            ntwk = rf.Network(frequency=freq, z0=z0, name=prefix,
                              s=self.rng.random((1, nports, nports)))
            ntwk.port_names = [f'{prefix}{i}' for i in range(nports)]
            return ntwk

        ntwk_a, ntwk_b = nport(3, 'a', 50), nport(3, 'b', 50)
        ntwk_c = connect(ntwk_a, 1, ntwk_b, 0)
        self.assertIsInstance(ntwk_c.port_names, list)
        self.assertEqual(ntwk_c.port_names, ['a0', 'a2', 'b1', 'b2'])
        # Name based indexing must work on the result
        ntwk_c['a0', 'b2']
        self.assertEqual(ntwk_c.subnetwork([0, 2]).port_names, ['a0', 'b1'])

        # Connecting a 2-port to an N-port. The remaining port of the 2-port
        # takes over the index of the connected port for every port index
        for port in range(4):
            ntwk_a, ntwk_b = nport(4, 'a', 50), nport(2, 'b', 50)
            ntwk_c = connect(ntwk_a, ntwk_a.port_names.index(f'a{port}'), ntwk_b, 0)
            expected = [f'a{i}' for i in range(4)]
            expected[port] = 'b1'
            self.assertEqual(ntwk_c.port_names, expected)

    def test_port_names_are_kept(self):
        """Operations which don't change the ports must keep their names."""
        freq = rf.Frequency(1, 3, 5, unit='GHz')

        def ntwk(nports, prefix, port_names=True, frequency=freq):
            n = rf.Network(frequency=frequency, name=prefix, z0=50,
                           s=self.rng.random((frequency.npoints, nports, nports)))
            if port_names:
                n.port_names = [f'{prefix}{i}' for i in range(nports)]
            return n

        # stitch only concatenates the frequency axis, the ports stay the same
        two_port = ntwk(2, 'a')
        stitched = stitch(two_port, ntwk(2, 'a', frequency=rf.Frequency(4, 6, 5, unit='GHz')))
        self.assertEqual(stitched.port_names, ['a0', 'a1'])
        self.assertIsNone(stitch(ntwk(2, 'u', port_names=False),
                                 ntwk(2, 'v', port_names=False,
                                      frequency=rf.Frequency(4, 6, 5, unit='GHz'))).port_names)

        # two_port_reflect used to keep the single name of the first one-port,
        # which left a two-port with one port name
        short, open_ = ntwk(1, 'short'), ntwk(1, 'open')
        reflect = two_port_reflect(short, open_)
        self.assertEqual(reflect.port_names, ['short0', 'open0'])
        reflect['short0', 'open0']  # name based indexing must work
        # a name is created for the one-port which doesn't have one
        self.assertEqual(two_port_reflect(short, ntwk(1, 'x', port_names=False)).port_names,
                         ['short0', '1'])
        self.assertEqual(two_port_reflect(ntwk(1, 'x', port_names=False), open_).port_names,
                         ['0', 'open0'])
        self.assertIsNone(two_port_reflect(ntwk(1, 'x', port_names=False),
                                           ntwk(1, 'y', port_names=False)).port_names)

        # twoport_to_nport keeps track of where the two-port's ports ended up
        dut = rf.Network(frequency=freq, name='dut', z0=[10, 20],
                         s=self.rng.random((freq.npoints, 2, 2)))
        dut.port_names = ['in', 'out']
        nport = twoport_to_nport(dut, 3, 1, nports=4)
        self.assertEqual(nport.port_names, ['0', 'out', '2', 'in'])
        # the names follow the ports, ie. the z0 of the two-port
        np.testing.assert_allclose(nport.z0[:, 3], dut.z0[:, 0])
        np.testing.assert_allclose(nport.z0[:, 1], dut.z0[:, 1])
        self.assertIsNone(twoport_to_nport(ntwk(2, 'u', port_names=False),
                                           0, 1, nports=3).port_names)

    def test_port_names_length_is_checked(self):
        """There must be a name for every port, or no names at all."""
        freq = rf.Frequency(1, 3, 5, unit='GHz')
        two_port = rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 2, 2)))

        # the constructor names the ports as well
        named = rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 2, 2)),
                           port_names=['in', 'out'])
        self.assertEqual(named.port_names, ['in', 'out'])
        with self.assertRaises(ValueError):
            rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 2, 2)),
                       port_names=['in'])

        with self.assertRaises(ValueError):
            two_port.port_names = ['only_one']
        with self.assertRaises(ValueError):
            two_port.port_names = ['a', 'b', 'c']
        self.assertIsNone(two_port.port_names)

        # names are dropped when the ports they describe are gone
        named.s = self.rng.random((5, 3, 3))
        self.assertIsNone(named.port_names)

        # copy_from sets the s-parameters directly, the names must follow the
        # ports it copies instead of being left over from the previous ones
        three_port = rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 3, 3)),
                                port_names=['a', 'b', 'c'])
        target = rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 2, 2)),
                            port_names=['in', 'out'])
        target.copy_from(three_port)
        self.assertEqual(target.port_names, ['a', 'b', 'c'])
        target.copy_from(rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 2, 2))))
        self.assertIsNone(target.port_names)

    def test_port_names_pickle_roundtrip(self):
        """Reading a pickled Network must keep the names of its ports."""
        freq = rf.Frequency(1, 3, 5, unit='GHz')
        ntwk = rf.Network(frequency=freq, name='p', z0=50,
                          s=self.rng.random((5, 2, 2)), port_names=['in', 'out'])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'p.ntwk')
            ntwk.write(path)
            # rf.Network(file) goes through copy_from, which used to drop them
            self.assertEqual(rf.Network(path).port_names, ['in', 'out'])

    def test_s_def_and_noise_pickle_roundtrip(self):
        """Reading a pickled Network must keep its S-parameter definition and noise."""
        freq = rf.Frequency(1, 3, 5, unit='GHz')
        ntwk = rf.Network(frequency=freq, name='p', z0=50 + 20j, s_def='pseudo',
                          s=self.rng.random((5, 2, 2)))
        ntwk.set_noise_a(freq, nfmin_db=[1, 2, 3, 4, 5], gamma_opt=0.1, rn=10)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'p.ntwk')
            ntwk.write(path)
            read = rf.Network(path)
            self.assertEqual(rf.Network(path, s_def='traveling').s_def, 'traveling')
        self.assertEqual(read.s_def, 'pseudo')
        np.testing.assert_allclose(read.z, ntwk.z)
        np.testing.assert_allclose(read.nfmin_db, [1, 2, 3, 4, 5])

    def test_other_attributes_pickle_roundtrip(self):
        """Reading a pickled Network must keep what Network.copy keeps, and how its noise is interpolated."""
        freq = rf.Frequency(1, 3, 5, unit='GHz')
        ntwk = rf.Network(frequency=freq, name='p', s=self.rng.random((5, 2, 2)), comments='a comment',
                          params={'temperature': 25}, noise_interp_kind='nearest', noise_fill_value=0.)
        ntwk.port_modes = np.array(['D', 'C'])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'p.ntwk')
            ntwk.write(path)
            read = rf.Network(path)
            other = rf.Network(path, params={'voltage': 5}, comments='new', noise_interp_kind='cubic',
                               noise_fill_value=1.)
        self.assertEqual(list(read.port_modes), ['D', 'C'])
        self.assertEqual(read.comments, 'a comment')
        self.assertEqual(read.params, {'temperature': 25})
        for n in (read, ntwk.copy(), ntwk.copy_subset(np.arange(3))):
            self.assertEqual((n.noise_interp_kind, n.noise_fill_value), ('nearest', 0.))
        # an explicit argument wins
        self.assertEqual((other.params, other.comments), ({'voltage': 5}, 'new'))
        self.assertEqual((other.noise_interp_kind, other.noise_fill_value), ('cubic', 1.))

    def test_unpickle_without_s_def_and_noise(self):
        """Networks pickled before these attributes existed can still be read."""
        state = self.ntwk1.__dict__.copy()
        for attr in ('s_def', 'noise', 'noise_freq', 'noise_interp_kind', 'noise_fill_value', 'comments'):
            del state[attr]
        old = rf.Network.__new__(rf.Network)
        old.__setstate__(state)
        self.assertIsNone(old.noise)
        self.assertEqual((old.s_def, old.noise_interp_kind), (self.ntwk1.s_def, 'linear'))
        ntwk = rf.Network()
        ntwk.copy_from(old)
        self.assertEqual(ntwk, self.ntwk1)
        self.assertFalse(ntwk.noisy)

    def test_port_names_are_dropped(self):
        """Operations which leave different ports must not keep their names."""
        freq = rf.Frequency(1, 3, 5, unit='GHz')
        two_port = rf.Network(frequency=freq, name='a', z0=[10, 20],
                              s=self.rng.random((5, 2, 2)), port_names=['in', 'out'])

        # a transmission coefficient is a one-port which is neither of the
        # ports it is measured between
        self.assertIsNone(two_port.s21.port_names)
        self.assertIsNone(two_port.s2_1.port_names)
        self.assertIsNone(two_port.nonreciprocity(1, 2).port_names)
        self.assertIsNone(two_port['in', 'out'].port_names)

        # a reflection coefficient is the port it is measured at, it keeps
        # the name of that port
        self.assertEqual(two_port.s11.port_names, ['in'])
        self.assertEqual(two_port.s22.port_names, ['out'])
        self.assertEqual(two_port.s2_2.port_names, ['out'])
        self.assertEqual(two_port['in', 'in'].port_names, ['in'])
        # the name follows the port, ie. its z0
        np.testing.assert_allclose(two_port.s22.z0[:, 0], two_port.z0[:, 1])
        # a network without names stays without names
        unnamed = rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 2, 2)))
        self.assertIsNone(unnamed.s11.port_names)

        # one_port_2_two_port synthesizes a second port there is no name for
        one_port = rf.Network(frequency=freq, name='o', z0=50,
                              s=self.rng.random((5, 1, 1)), port_names=['refl'])
        self.assertIsNone(one_port_2_two_port(one_port).port_names)

    def test_inv_port_names(self):
        """inv flips the ports, the names must follow like z0 does."""
        freq = rf.Frequency(1, 3, 5, unit='GHz')
        two_port = rf.Network(frequency=freq, name='a', z0=[10, 20],
                              s=self.rng.random((5, 2, 2)), port_names=['in', 'out'])

        inverse = two_port.inv
        self.assertEqual(inverse.port_names, ['out', 'in'])
        # the names describe the same ports as z0 does
        np.testing.assert_allclose(inverse.z0[:, 0], two_port.z0[:, 1])
        np.testing.assert_allclose(inverse.z0[:, 1], two_port.z0[:, 0])

        four_port = rf.Network(frequency=freq, name='b', z0=[10, 20, 30, 40],
                               s=self.rng.random((5, 4, 4)),
                               port_names=['a', 'b', 'c', 'd'])
        self.assertEqual(four_port.inv.port_names, ['c', 'd', 'a', 'b'])

        unnamed = rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 2, 2)))
        self.assertIsNone(unnamed.inv.port_names)

    def test_delay_port_names(self):
        """delay() extends a port, it stays the same port and keeps its name.
        """
        freq = rf.Frequency(1, 3, 5, unit='GHz')

        def nport(nports):
            z0 = [10 * (i + 1) for i in range(nports)]
            return rf.Network(frequency=freq, name='a', z0=z0,
                              s=self.rng.random((5, nports, nports)),
                              port_names=[f'p{i}' for i in range(nports)])

        # delaying any port of a network leaves the ports as they were
        four_port = nport(4)
        for port in range(4):
            delayed = four_port.delay(1, 'ns', port=port)
            self.assertEqual(delayed.port_names, ['p0', 'p1', 'p2', 'p3'])
            np.testing.assert_allclose(delayed.z0, four_port.z0)

        # a name may be used instead of the index, and picks the same port
        self.assertEqual(four_port.delay(1, 'ns', port='p2'),
                         four_port.delay(1, 'ns', port=2))
        with self.assertRaises(KeyError):
            four_port.delay(1, 'ns', port='nope')

        # whichever way delay() orders the ports of a two-port, the names have
        # to describe the same ports z0 does
        two_port = nport(2)
        for port in range(2):
            delayed = two_port.delay(90, 'deg', port=port)
            self.assertEqual([dict(zip(two_port.z0[0].real, two_port.port_names))[z]
                              for z in delayed.z0[0].real],
                             delayed.port_names)

        # a network without names stays without names
        unnamed = rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 2, 2)))
        self.assertIsNone(unnamed.delay(1, 'ns').port_names)
        # d == 0 is a no-op which returns the network itself
        self.assertIs(two_port.delay(0, 'ns'), two_port)

    def test_nonreciprocity_by_port_name(self):
        """nonreciprocity picks a pair of ports, which can be given by name."""
        freq = rf.Frequency(1, 3, 5, unit='GHz')
        three_port = rf.Network(frequency=freq, name='a', z0=[10, 20, 30],
                                s=self.rng.random((5, 3, 3)),
                                port_names=['in', 'out', 'iso'])

        # the s{m}_{n} attributes are one-based, a name means the same port
        self.assertEqual(three_port.nonreciprocity('in', 'out'),
                         three_port.nonreciprocity(1, 2))
        self.assertEqual(three_port.nonreciprocity('out', 'iso'),
                         three_port.nonreciprocity(2, 3))
        self.assertEqual(three_port.nonreciprocity('in', 'iso', normalize=True),
                         three_port.nonreciprocity(1, 3, normalize=True))
        # the result is a pair of ports, not any single one of them
        self.assertIsNone(three_port.nonreciprocity('in', 'out').port_names)

        # one-based indices. 0 is not a valid port.
        for m, n in [(0, 1), (1, 0), (0, 0), (4, 1), (1, 4), (-1, 1)]:
            with self.assertRaises(ValueError):
                three_port.nonreciprocity(m, n)

        with self.assertRaises(KeyError):
            three_port.nonreciprocity('nope', 'out')
        unnamed = rf.Network(frequency=freq, z0=50, s=self.rng.random((5, 2, 2)))
        with self.assertRaises(ValueError):
            unnamed.nonreciprocity('a', 'b')

    def test_duplicate_port_names(self):
        """Duplicated port names are allowed, but can't be used to address a port.

        Touchstone files may name several ports the same, and connect() creates
        duplicates when it concatenates the names of two networks. Everything
        which works on port indices must keep working, while looking a port up
        by an ambiguous name raises instead of silently returning the first one.
        """
        freq = rf.Frequency(1, 1, 1, unit='GHz')
        ntwk = rf.Network(frequency=freq, name='n', z0=[1, 2, 3],
                          s=self.rng.random((1, 3, 3)))
        ntwk.port_names = ['a', 'b', 'a']

        # index based operations are unaffected
        self.assertEqual(ntwk.subnetwork([2, 1]).port_names, ['a', 'b'])
        self.assertEqual(ntwk.renumbered([0, 2], [2, 0]).port_names, ['a', 'b', 'a'])
        np.testing.assert_allclose(ntwk[1, 3].s[:, 0, 0], ntwk.s[:, 0, 2])

        # an unambiguous name still resolves
        np.testing.assert_allclose(ntwk['b', 'b'].s[:, 0, 0], ntwk.s[:, 1, 1])

        # an ambiguous one used to silently resolve to the first match
        with self.assertRaises(ValueError):
            ntwk['a', 'b']
        with self.assertRaises(ValueError):
            connect(ntwk, 'a', ntwk.copy(), 'b')
        with self.assertRaises(ValueError):
            ntwk.subnetwork(['a'])

        # connect creates duplicates out of networks which have unique names
        def two_port(name):
            n = rf.Network(frequency=freq, name=name, z0=50,
                           s=self.rng.random((1, 2, 2)))
            n.port_names = ['in', 'out']
            return n
        self.assertEqual(connect(two_port('a'), 1, two_port('b'), 1).port_names,
                         ['in', 'in'])

    def test_connect_by_port_name(self):
        """Ports can be given by name instead of by index."""
        freq = rf.Frequency(1, 1, 1, unit='GHz')

        def nport(nports, prefix):
            ntwk = rf.Network(frequency=freq, name=prefix,
                              z0=np.arange(start=1, stop=nports + 1),
                              s=self.rng.random((1, nports, nports)))
            ntwk.port_names = [f'{prefix}{i}' for i in range(nports)]
            return ntwk

        ntwk_a, ntwk_b = nport(4, 'a'), nport(3, 'b')

        # a name is equivalent to the index of that port, for every port and
        # not just the first one. Names and indices can be mixed.
        for k in range(ntwk_a.nports):
            for l in range(ntwk_b.nports):
                by_index = connect(ntwk_a, k, ntwk_b, l)
                for by_name in (connect(ntwk_a, f'a{k}', ntwk_b, f'b{l}'),
                                connect(ntwk_a, f'a{k}', ntwk_b, l),
                                connect(ntwk_a, k, ntwk_b, f'b{l}')):
                    self.assertEqual(by_name, by_index)
                    self.assertEqual(by_name.port_names, by_index.port_names)

        # more than one port at a time, and innerconnect
        self.assertEqual(connect(ntwk_a, 'a1', ntwk_b, 'b0', num=2),
                         connect(ntwk_a, 1, ntwk_b, 0, num=2))
        self.assertEqual(innerconnect(ntwk_a, 'a0', 'a3').port_names, ['a1', 'a2'])

        with self.assertRaises(KeyError):  # unknown name
            connect(ntwk_a, 'nope', ntwk_b, 0)
        with self.assertRaises(ValueError):  # network without port names
            connect(rf.Network(frequency=freq, s=self.rng.random((1, 2, 2))), 'x', ntwk_b, 0)
        ambiguous = nport(3, 'c')
        ambiguous.port_names = ['p', 'p', 'r']
        with self.assertRaises(ValueError):  # the same name twice
            connect(ambiguous, 'p', ntwk_b, 0)

    def test_parallelconnect_by_port_name(self):
        """parallelconnect takes port names too, and keeps the port names."""
        freq = rf.Frequency(1, 1, 1, unit='GHz')

        def nport(nports, prefix, named=True):
            ntwk = rf.Network(frequency=freq, name=prefix, z0=50,
                              s=self.rng.random((1, nports, nports)))
            if named:
                ntwk.port_names = [f'{prefix}{i}' for i in range(nports)]
            return ntwk

        ntwk_a, ntwk_b, ntwk_c = nport(2, 'a'), nport(2, 'b'), nport(4, 'c')

        by_index = parallelconnect([ntwk_a, ntwk_b, ntwk_c], [1, 1, 0])
        by_name = parallelconnect([ntwk_a, ntwk_b, ntwk_c], ['a1', 'b1', 'c0'])
        self.assertEqual(by_name, by_index)
        # the remaining ports keep their names, in the order of the inputs
        self.assertEqual(by_index.port_names, ['a0', 'b0', 'c1', 'c2', 'c3'])
        self.assertEqual(by_name.port_names, by_index.port_names)

        # a sequence of ports of a single network, ie. an innerconnect
        self.assertEqual(parallelconnect(ntwk_c, [['c1', 'c3']]).port_names, ['c0', 'c2'])

        # names are created for networks which don't have any
        self.assertEqual(parallelconnect([ntwk_a, nport(2, 'b', named=False)],
                                         ['a1', 0]).port_names, ['a0', '1'])
        self.assertIsNone(parallelconnect([nport(2, 'a', named=False),
                                           nport(2, 'b', named=False)], [1, 0]).port_names)

        with self.assertRaises(KeyError):
            parallelconnect([ntwk_a, ntwk_b], ['nope', 0])

    def test_subnetwork_renumber_by_port_name(self):
        """subnetwork and renumber take port names too."""
        freq = rf.Frequency(1, 1, 1, unit='GHz')

        base = rf.Network(frequency=freq, name='n', z0=[1, 2, 3, 4],
                          s=self.rng.random((1, 4, 4)))
        base.port_names = ['in', 'out', 'cpl', 'iso']

        def nport():
            return base.copy()

        ntwk = nport()
        self.assertEqual(ntwk.subnetwork(['cpl', 'in']), ntwk.subnetwork([2, 0]))
        self.assertEqual(ntwk.subnetwork(['cpl', 'in']).port_names, ['cpl', 'in'])
        self.assertEqual(ntwk.subnetwork(['cpl', 0]).port_names, ['cpl', 'in'])  # mixed
        np.testing.assert_allclose(ntwk.subnetwork(['cpl', 'in']).z0, [[3, 1]])

        # a name in to_ports refers to the port which currently has that name,
        # so this swaps the two ports
        by_name, by_index = nport(), nport()
        by_name.renumber(['in', 'out'], ['out', 'in'])
        by_index.renumber([0, 1], [1, 0])
        self.assertEqual(by_name, by_index)
        self.assertEqual(by_name.port_names, by_index.port_names)
        self.assertEqual(by_name.port_names, ['out', 'in', 'cpl', 'iso'])
        np.testing.assert_allclose(by_name.z0, [[2, 1, 3, 4]])

        self.assertEqual(nport().renumbered(['iso', 'in'], ['in', 'iso']).port_names,
                         nport().renumbered([3, 0], [0, 3]).port_names)

        with self.assertRaises(KeyError):
            nport().renumber(['in', 'nope'], [1, 0])
        with self.assertRaises(KeyError):
            nport().subnetwork(['nope'])

    def test_connect_no_frequency(self):
        """ Connecting 2 networks defined without frequency returns Error
        """
        # try to connect two networks defined without their frequency properties
        s = self.rng.random((10, 2, 2))
        ntwk1 = rf.Network(s=s)
        ntwk2 = rf.Network(s=s)

        with self.assertRaises(ValueError):
            ntwk1**ntwk2

    def test_connect_complex_ports(self):
        """ Test that connecting two networks gives the same resulting network
        (same Z-parameters) with all s_def when using complex port impedances.
        """

        # Generate random Z-parameters for two networks
        z1 = self.rng.uniform(1, 100, size=(1, 2, 2)) +\
                1j*self.rng.uniform(-100, 100, size=(1, 2, 2))
        z2 = self.rng.uniform(1, 100, size=(1, 2, 2)) +\
                1j*self.rng.uniform(-100, 100, size=(1, 2, 2))

        # Port impedances
        z0_1 = self.rng.uniform(1, 100, size=2) +\
                1j*self.rng.uniform(-100, 100, size=2)
        z0_2 = self.rng.uniform(1, 100, size=2) +\
                1j*self.rng.uniform(-100, 100, size=2)
        z0_3 = self.rng.uniform(1, 100, size=2) +\
                1j*self.rng.uniform(-100, 100, size=2)

        # Cascade Z-parameters calculated with ABCD parameters
        net3_z = a2z(z2a(z1) @ z2a(z2))

        for s_def in S_DEFINITIONS:
            net3_ref = rf.Network(s=[[0,0],[0,0]], f=1, z0=z0_3, s_def=s_def)
            net3_ref.z = net3_z

            net1 = rf.Network(s=[[0,0],[0,0]], f=1, z0=z0_1, s_def=s_def)
            net2 = rf.Network(s=[[0,0],[0,0]], f=1, z0=z0_2, s_def=s_def)
            net1.z = z1
            net2.z = z2

            # Cascade calculated with S-parameters
            net12 = net1 ** net2
            net12.renormalize(z0_3)
            self.assertTrue(net12.s_def == s_def)
            self.assertTrue(net3_ref.s_def == s_def)
            np.testing.assert_almost_equal(net3_ref.z0, net12.z0)
            np.testing.assert_almost_equal(net12.s, net3_ref.s)
            np.testing.assert_almost_equal(net3_z, net3_ref.z)

    def test_connect_different_s_def(self):
        """ Test that connecting two networks gives the same resulting
        network (same Z-parameters) with all s_def when using complex port
        impedances.
        """

        # Generate random Z-parameters for two networks
        z1 = self.rng.uniform(1, 100, size=(1, 2, 2)) +\
                1j*self.rng.uniform(-100, 100, size=(1, 2, 2))
        z2 = self.rng.uniform(1, 100, size=(1, 2, 2)) +\
                1j*self.rng.uniform(-100, 100, size=(1, 2, 2))

        # Port impedances
        z0_1 = self.rng.uniform(1, 100, size=2) +\
                1j*self.rng.uniform(-100, 100, size=2)
        z0_2 = self.rng.uniform(1, 100, size=2) +\
                1j*self.rng.uniform(-100, 100, size=2)
        z0_3 = self.rng.uniform(1, 100, size=2) +\
                1j*self.rng.uniform(-100, 100, size=2)

        # Cascade Z-parameters calculated with ABCD parameters
        net3_z = a2z(z2a(z1) @ z2a(z2))

        for s_def1 in S_DEFINITIONS:
            net3_ref = rf.Network(s=[[0,0],[0,0]], f=1, z0=z0_3, s_def=s_def1)
            net3_ref.z = net3_z
            net1 = rf.Network(s=[[0,0],[0,0]], f=1, z0=z0_1, s_def=s_def1)
            net1.z = z1

            for s_def2 in S_DEFINITIONS:
                net2 = rf.Network(s=[[0,0],[0,0]], f=1, z0=z0_2, s_def=s_def2)
                net2.z = z2

                # Cascade calculated with S-parameters
                with warnings.catch_warnings(record=True) as w:
                    # Trigger all warnings
                    warnings.simplefilter("always")
                    net12 = net1 ** net2
                    # Check that method warns about connecting networks with
                    # different s_def.
                    if net1.s_def != net2.s_def:
                        self.assertTrue(len(w) == 1)
                    else:
                        self.assertTrue(len(w) == 0)
                net12.renormalize(z0_3)
                self.assertTrue(net12.s_def == s_def1)
                self.assertTrue(net3_ref.s_def == s_def1)
                np.testing.assert_almost_equal(net3_ref.z0, net12.z0)
                np.testing.assert_almost_equal(net12.s, net3_ref.s)
                np.testing.assert_almost_equal(net3_z, net3_ref.z)

    def test_connect_drop_ext_attrs(self):
        """Test that connecting a network created using the Circuit's class
        method, which has '_ext_attr' attributes, to another standard network.
        """
        # Create a network with '_ext_attr' attributes
        ntwk_tmp = self.ntwk1.copy()
        ntwk_tmp._ext_attrs['_is_circuit_open'] = True

        # Connect the network to another standard network
        ntwk_connected = connect(ntwk_tmp, 1, self.ntwk2, 0)
        self.assertFalse(ntwk_connected._ext_attrs.get('_is_circuit_open', False))

        # Connect the network to another standard network
        ntwk_connected = connect(self.ntwk2, 0, ntwk_tmp, 1)
        self.assertFalse(ntwk_connected._ext_attrs.get('_is_circuit_open', False))

    def test_connect_port_names(self):
        """Test that connecting a network with port_names to another network
        without port_names in case of mismatch and multiple connections gives
        the propers port_names and port impedances.
        """
        ntwk1 = connect(self.splitter, 1, self.thru, 0, 2)

        # this keeps port_names from splitter and provides port_names for thru
        np.testing.assert_almost_equal(ntwk1.z0[0], [10, 3, 4])
        self.assertTrue(ntwk1.port_names == ["a", "2", "3"])

        # the other way around keeps port_names from splitter as well and
        # provides port_names for thru
        ntwk2 = connect(self.thru, 2, self.splitter, 0, 2)
        np.testing.assert_almost_equal(ntwk2.z0[0], [1, 2, 30])
        self.assertTrue(ntwk2.port_names == ["0", "1", "c"])

    def test_interconnect_complex_ports(self):
        """ Test that connecting two complex ports in a network
        gives the same S-parameters with all s_def when the rest of
        the ports are real
        """
        for p in range(3, 5):
            z = self.rng.uniform(1, 100, size=(1, p, p)) +\
                    1j*self.rng.uniform(-100, 100, size=(1, p, p))
            z0 = self.rng.uniform(1, 100, size=(1, p)) + 1j*0
            z0[:, -2:] += 1j*self.rng.uniform(-100, 100, size=(1, 2))
            nets = []
            for s_def in S_DEFINITIONS:
                net = rf.Network(s=np.zeros((p,p)), f=1, z0=z0, s_def=s_def)
                net.z = z
                # Connect the last two complex ports together
                nets.append(rf.network.innerconnect(net, p - 2, p - 1))
            for net in nets[1:]:
                np.testing.assert_almost_equal(net.s, nets[0].s)
                self.assertTrue((net.z0 == nets[0].z0).all())
                self.assertTrue(net.s_def != nets[0].s_def)

    def test_innerconnect_preserves_s_def(self):
        """ Test that innerconnect() returns a Network with the same s_def as
        the one it was given, and that the returned s-parameters are expressed
        in that definition.

        The network is a 4-port made of two uncoupled 2-port blocks: ports 0
        and 1 carry block P, ports 2 and 3 carry block Q, and there is no
        coupling between the blocks. Connecting ports 0 and 1 together cannot
        change block Q, so the result must be block Q on the same reference
        impedance, in the same s_def. That reference is built independently of
        the connection code.

        Both blocks are passive and reciprocal by construction: Z is symmetric
        and Re(Z) is positive definite.
        """
        zp = np.array([[60.0 + 20.0j, 25.0 - 10.0j],
                       [25.0 - 10.0j, 80.0 + 5.0j]])
        zq = np.array([[45.0 - 15.0j, 30.0 + 12.0j],
                       [30.0 + 12.0j, 70.0 + 25.0j]])
        z0 = 50.0 + 30.0j

        for blk in (zp, zq):
            self.assertTrue(np.all(np.linalg.eigvalsh(blk.real) > 0))

        z4 = np.zeros((1, 4, 4), dtype=complex)
        z4[0, 0:2, 0:2] = zp
        z4[0, 2:4, 2:4] = zq

        ntwk = rf.Network(s=np.zeros((1, 4, 4)), f=1, z0=z0, s_def='power')
        ntwk.z = z4
        ref = rf.Network(s=np.zeros((1, 2, 2)), f=1, z0=z0, s_def='power')
        ref.z = zq.reshape(1, 2, 2)

        # Tolerance, fixed before the run from the data type and the operation
        # count, and not adjusted afterwards. complex128 unit roundoff is
        # u = 2**-53. The reference and the result are separated by k = 14
        # elementary n x n matrix operations: z2s on each side (2 each), the
        # power->pseudo and pseudo->power renormalizations inside innerconnect
        # (4 each), and the connection itself (2). Each carries a relative
        # error of order n*u amplified by the condition number of the operand
        # that is inverted, and a factor 10 covers the LU growth factor:
        #     atol = 10 * k * n * kappa * u
        u = 2.0 ** -53
        kappa = float(np.linalg.cond(z4[0] + z0 * np.eye(4)))
        self.assertLess(kappa, 5.0)
        atol = 10 * 14 * 4 * kappa * u

        result = rf.network.innerconnect(ntwk, 0, 1)

        np.testing.assert_allclose(result.s, ref.s, rtol=0, atol=atol)
        self.assertEqual(result.s_def, 'power')

    def test_parallelconnect(self):
        # Create 2 network with 2 ports
        ntwka = rf.Network(s=self.rng.random((1, 2, 2)), f=1, name='ntwka')
        ntwkb = rf.Network(s=self.rng.random((1, 2, 2)), f=1, name='ntwkb')

        # Connect the 2 networks together by connect
        ntwk_cnt = connect(ntwka, 1, ntwkb, 0)

        # Connect the 2 networks together by parallelconnect
        ntwk_par = parallelconnect([ntwka, ntwkb], [1, 0])

        # Check that the two networks are the same
        self.assertTrue(np.allclose(ntwk_cnt.s, ntwk_par.s))

    def test_parallelconnect_complex_z0(self):
        """Ports in parallel share their voltage and their currents add, whatever the wave definition."""
        freq = rf.Frequency(1, 2, 2, unit='GHz')

        for s_def in rf.constants.S_DEFINITIONS:
            ntwka, ntwkb = (rf.Network(frequency=freq, s=0.2 * rf.mathFunctions.rand_c(2, 2, 2, rng=self.rng),
                                       z0=z0, s_def=s_def, name=name)
                            for name, z0 in [('a', [30 + 10j, 60 - 20j]), ('b', [45 + 25j, 80 - 5j])])

            result = parallelconnect([ntwka, ntwkb], [1, 0])

            with self.subTest(s_def=s_def):
                self.assertEqual(result.s_def, s_def)
                np.testing.assert_allclose(result.z, connect(ntwka, 1, ntwkb, 0).z)

    def test_parallelconnect_open(self):
        # Create a network with 4 ports
        s = self.rng.random((1, 4, 4))
        ntwk = rf.Network(s=s, f=1)
        open_port = rf.Network(s=np.ones((1, 1, 1)), f=1)

        # Connect the first 2 ports together by innerconnect
        ntwk_cnt = connect(ntwk, 3, open_port, 0)

        # Connect the first 2 ports together by parallelconnect
        par_ntwk = parallelconnect(ntwk, [3])

        # Check that the two networks are the same
        self.assertTrue(np.allclose(ntwk_cnt.s, par_ntwk.s))

    def test_parallelconnect_inner(self):
        # Create a network with 4 ports
        s = self.rng.random((1, 4, 4))
        ntwk = rf.Network(s=s, f=1, name='ntwk')

        # Connect the first 2 ports together by innerconnect
        ntwk_inter = rf.network.innerconnect(ntwk, 0, 1)

        # Connect the first 2 ports together by parallelconnect
        par_ntwka = parallelconnect([ntwk], [[0, 1]])
        par_ntwkb = parallelconnect(ntwk, [[0, 1]])

        # Check that the two networks are the same
        self.assertTrue(np.allclose(ntwk_inter.s, par_ntwka.s))
        self.assertTrue(np.allclose(ntwk_inter.s, par_ntwkb.s))

        # Connect the last 3 ports together by circuit
        port = Circuit.Port(frequency=ntwk.frequency, name='port')
        cnx = [
            [(port, 0), (ntwk, 0)],
            [(ntwk, 1), (ntwk, 2), (ntwk, 3)]
        ]
        ckt_ntwk = Circuit(cnx, name='ckt_ntwk').network

        # Connect the last 3 ports together by parallelconnect
        par_ntwk = parallelconnect(ntwk, [[1, 2, 3]])

        # Check that the two networks are the same
        self.assertTrue(np.allclose(ckt_ntwk.s, par_ntwk.s))

    def test_parallelconnect_mismatch(self):
        # Create 2 network with 2 ports
        ntwka = rf.Network(s=self.rng.random((1, 2, 2)), f=1, name='ntwka', z0=25)
        ntwkb = rf.Network(s=self.rng.random((1, 2, 2)), f=1, name='ntwkb', z0=75)

        # Connect the 2 networks together by connect
        ntwk_cnt = connect(ntwka, 1, ntwkb, 0)

        # Connect the 2 networks together by parallelconnect
        ntwk_par = parallelconnect([ntwka, ntwkb], [1, 0])

        # Check that the two networks are the same
        self.assertTrue(np.allclose(ntwk_cnt.s, ntwk_par.s))

        # Create matched network in circuit
        port1 = Circuit.Port(frequency=ntwka.frequency, name='port1', z0=50)
        port2 = Circuit.Port(frequency=ntwka.frequency, name='port2', z0=50)

        cnx = [
            [(port1, 0), (ntwka, 0)],
            [(ntwka, 1), (ntwkb, 0)],
            [(ntwkb, 1), (port2, 0)]
        ]
        ntwk_ckt = Circuit(cnx, name='ckt_ntwk').network

        # Check that the two networks are not equal
        self.assertFalse(np.allclose(ntwk_ckt.s, ntwk_par.s))

        # Renormalize matched network to match circuit
        ntwk_par.renormalize(ntwk_ckt.z0)

        # Check that the two networks are the same
        self.assertTrue(np.allclose(ntwk_ckt.s, ntwk_par.s))


    def test_innerconnect_with_T(self):
        # Create 3 network with 2 ports
        ntwka = rf.Network(s=self.rng.random((1, 2, 2)), f=1, name='ntwka')
        ntwkb = rf.Network(s=self.rng.random((1, 2, 2)), f=1, name='ntwkb')
        ntwkc = rf.Network(s=self.rng.random((1, 2, 2)), f=1, name='ntwkc')

        # Connect the 3 networks together by tee
        media = DefinedGammaZ0(frequency=ntwka.frequency)
        tee_ntwk = media.tee()
        tee_ntwk = connect(tee_ntwk, 0, ntwka, 1)
        tee_ntwk = connect(tee_ntwk, 1, ntwkb, 1)
        tee_ntwk = connect(tee_ntwk, 2, ntwkc, 1)

        # Connect the 3 networks together by circuit
        port1 = Circuit.Port(frequency=ntwka.frequency, name='port1')
        port2 = Circuit.Port(frequency=ntwkb.frequency, name='port2')
        port3 = Circuit.Port(frequency=ntwkc.frequency, name='port3')

        cnxs = [
            [(port1, 0), (ntwka, 0)],
            [(port2, 0), (ntwkb, 0)],
            [(port3, 0), (ntwkc, 0)],
            [(ntwka, 1), (ntwkb, 1), (ntwkc, 1)]
        ]
        ckt_ntwk = Circuit(cnxs, name='ckt_ntwk').network

        # Connect the 3 networks together by parallelconnect
        ntwk_par = parallelconnect([ntwka, ntwkb, ntwkc], [1, 1, 1])

        # Check that the two networks are the same
        self.assertTrue(np.allclose(ntwk_par.s, tee_ntwk.s))
        self.assertTrue(np.allclose(ntwk_par.s, ckt_ntwk.s))

    def test_innerconnect_with_singular_case(self):
        # Schematic of the test circuit:
        #   +------+    +------+          +------------+            +------------+
        #  -|0     |    |     1|-      p1-|T1(0)  T2(1)|-p3      p1-|T1(0)  T2(1)|-p2
        #   |     2|----|0     |   =>     |            |     =>  +--|T1(1)  T2(2)|--+
        #  -|1     |    |     2|-      p2-|T1(1)  T2(2)|-p4      |  +------------+  |
        #   +------+    +------+          +------------+         +------------------+
        #      T1          T2                  Temp                      Thru

        # Create media and Tees
        media = DefinedGammaZ0()
        T1, T2 = media.tee(name='T1'), media.tee(name='T2')

        # Connect the T1 and T2 together
        temp = connect(T1, 2, T2, 0)

        # Check the s-parameters of the temporary Network
        self.assertTrue(np.allclose(temp.s, np.array([ [ [-0.5,  0.5,  0.5,  0.5],
                                                       [ 0.5, -0.5,  0.5,  0.5],
                                                       [ 0.5,  0.5, -0.5,  0.5],
                                                       [ 0.5,  0.5,  0.5, -0.5], ]
                                                    for _ in range(media.frequency.npoints) ]
                                                    ,dtype=complex)))

        # Innerconnect the temp to ntw and compares with the expected result
        with self.assertWarns(RuntimeWarning):
            ntw = rf.network.innerconnect(temp, 1, 3)

        self.assertTrue(np.allclose(ntw.s, media.thru().s))

    def test_max_stable_gain(self):
        # Check whether the maximum stable gain agrees with that derived from Y-parameters
        y12 = self.fet.y[:, 0, 1]
        y21 = self.fet.y[:, 1, 0]
        # Maximum stable gain derived from Y-parameters
        gms_y = np.abs(y21) / np.abs(y12)
        self.assertTrue(
            np.all(
                np.abs(self.fet.max_stable_gain - gms_y) < 1e-6
            )
        )

        # Check whether a runtime warning is raised when zero division occurs
        net = rf.Network(f=[1], s=[[0, 0],[0, 0]], z0=50)
        with pytest.raises(RuntimeWarning):
            net.max_stable_gain

        # Check whether an error is raised when the network is not 2 port.
        net = rf.Network(f=[1], s=np.eye(3), z0=50)
        with pytest.raises(ValueError):
            net.max_stable_gain

    def test_max_gain(self):
        # Check whether the max gain agrees with that calculated with ADS
        maxgain_ads = np.loadtxt(os.path.join(self.test_dir, 'maxgain_ads.csv'), encoding='utf-8', delimiter=',')
        self.assertTrue(
            np.all(
                np.abs(10 * np.log10(self.fet.max_gain) - maxgain_ads[:,1]) < 1e-6
            )
        )

        # Check whether a runtime warning is raised when zero division occurs
        net = rf.Network(f=[1], s=[[0, 0],[0, 0]], z0=50)
        with pytest.raises(RuntimeWarning):
            net.max_gain

        # Check whether an error is raised when the network is not 2 port.
        net = rf.Network(f=[1], s=np.eye(3), z0=50)
        with pytest.raises(ValueError):
            net.max_gain

    def test_unilateral_gain(self):
        # Check whether the unilateral gain agrees with that derived from Y-parameters
        y11 = self.fet.y[:, 0, 0]
        y12 = self.fet.y[:, 0, 1]
        y21 = self.fet.y[:, 1, 0]
        y22 = self.fet.y[:, 1, 1]
        # Unilateral gain derived from Y-parameters
        U_y = (np.abs(y21 - y12) ** 2) \
              / (4 * (np.real(y11) * np.real(y22) - np.real(y12) * np.real(y21)))
        self.assertTrue(
            np.all(
                np.abs(self.fet.unilateral_gain - U_y) < 1e-6
            )
        )

        # Check whether a runtime warning is raised when zero division occurs
        net = rf.Network(f=[1], s=[[0, 0],[0, 0]], z0=50)
        with pytest.raises(RuntimeWarning):
            net.unilateral_gain

        # Check whether an error is raised when the network is not 2 port.
        net = rf.Network(f=[1], s=np.eye(3), z0=50)
        with pytest.raises(ValueError):
            net.unilateral_gain

    def test_gains_of_unilateral_network(self):
        # A network with S12 = 0 has no feedback, so both gains equal the unilateral transducer gain
        s = [[[0.5, 0], [3, 0.4]], [[0.2j, 0], [2j, -0.6]]]
        net = rf.Network(f=[1, 2], s=s, z0=50)
        expected = [9 / ((1 - 0.25) * (1 - 0.16)), 4 / ((1 - 0.04) * (1 - 0.36))]

        # max_stable_gain is infinite here and warns about the division by zero
        with np.errstate(divide="ignore"):
            np.testing.assert_allclose(net.max_gain, expected)
            np.testing.assert_allclose(net.unilateral_gain, expected)

    def test_delay(self):
        ntwk1_delayed = self.ntwk1.delay(1,'ns',port=0)
        self.assertTrue(
            np.all(
                self.ntwk1.group_delay[:,:,:]
                -ntwk1_delayed.group_delay[:,:,:]
                -np.array(
                    [[-1.e-09+0.j, -5.e-10+0.j],
                     [-5.e-10+0.j,  0.e+00+0.j]]
                ) < 1e-9
            )
        )
        ntwk2_delayed = self.ntwk2.delay(1,'ps',port=1)
        self.assertTrue(
            np.all(
                self.ntwk2.group_delay[:,:,:]
                -ntwk2_delayed.group_delay[:,:,:]
                -np.array(
                    [[ 0.e+00+0.j, -5.e-13+0.j],
                     [-5.e-13+0.j, -1.e-12+0.j]]
                ) < 1e-9
            )
        )

    def test_group_delay_nonuniform(self):
        f_ghz = np.array([1., 2., 4., 7., 11.])
        factors = np.array([[1., 1.5], [1.5, 2.]])
        phase = -0.02 * f_ghz[:, None, None] ** 2 * factors
        ntwk = rf.Network(
            frequency=rf.Frequency.from_f(f_ghz, unit="GHz"),
            s=np.exp(1j * phase),
        )
        expected = 0.04 * f_ghz[:, None, None] * factors / (2 * np.pi * 1e9)
        np.testing.assert_allclose(ntwk.group_delay[1:-1], expected[1:-1], rtol=1e-12, atol=1e-24)
        for edge, pair in [(0, [0, 1]), (-1, [-2, -1])]:
            slope = -np.diff(phase[pair], axis=0)[0] / np.diff(ntwk.frequency.w[pair])[0]
            np.testing.assert_allclose(ntwk.group_delay[edge], slope, rtol=1e-12, atol=1e-24)

    def test_group_delay_linear_phase(self):
        for frequencies in [[1., 2.], [1., 2., 3., 4.], [1., 2., 4., 7., 11.]]:
            with self.subTest(frequencies=frequencies):
                freq = rf.Frequency.from_f(frequencies, unit="GHz")
                delay = 20e-12
                ntwk = rf.Network(frequency=freq, s=np.exp(-1j * delay * freq.w))
                np.testing.assert_allclose(ntwk.group_delay, delay, rtol=1e-12, atol=1e-24)

    def test_connect_multiports(self):
        a = rf.Network()
        a.frequency = rf.Frequency(1, 1, 1, unit='GHz')
        a.s = np.arange(16).reshape(4,4)
        a.z0 = np.arange(4) + 1 #  Z0 should never be zero

        b = rf.Network()
        b.frequency = rf.Frequency(1, 1, 1, unit='GHz')
        b.s = np.arange(16).reshape(4,4)
        b.z0 = np.arange(4)+10

        c=connect(a,2,b,0,2)
        self.assertTrue((c.z0==[1,2,12,13]).all())

        d=connect(a,0,b,0,3)
        self.assertTrue((d.z0==[4,13]).all())

    @pytest.mark.skip(reason="not supporting this function currently ")
    def test_connect_fast(self):
        self.assertEqual(rf.network.connect_fast(self.ntwk1, 1, self.ntwk2, 0) , \
            self.ntwk3)

        xformer = rf.Network()
        xformer.frequency = rf.Frequency(1, 1, 1, unit='GHz')
        xformer.s = ((0,1),(1,0))  # connects thru
        xformer.z0 = (50,25)  # transforms 50 ohm to 25 ohm
        c = rf.connect_fast(xformer,0,xformer,1)  # connect 50 ohm port to 25 ohm port
        self.assertTrue(np.all(np.abs(c.s-rf.network.impedance_mismatch(50, 25)) < 1e-6))

    def test_flip(self):
        self.assertEqual(connect(self.ntwk1, 1, self.ntwk2, 0) , \
            self.ntwk3)

        gain = rf.Network()
        gain.frequency = rf.Frequency(1, 1, 1, unit='GHz')
        gain.s = ((0,2),(0.5,0))  # connects thru with gain of 2.0
        gain.z0 = (37,82)
        flipped = gain.copy()
        flipped.flip()
        c = connect(gain,1,flipped,0)
        self.assertTrue(np.all(np.abs(c.s - np.array([[0,1],[1,0]])) < 1e-6))

    def test_renumber(self):
        ntwk = self.ntwk1
        from_ports_num = [0,1]
        to_ports_num = [1,0]
        from_ports_name = ["A", "B"]
        to_ports_name = ["B", "A"]

        ntwk.port_names = from_ports_name
        ntwk_renum = ntwk.renumbered(from_ports_num, to_ports_num)

        assert to_ports_name == ntwk_renum.port_names

    def test_renumber_mixed_modes(self):
        mixed = self.ntwk1.copy()
        mixed.se2gmm(p=1)
        swapped = mixed.flipped()
        np.testing.assert_array_equal(swapped.port_modes, ['C', 'D'])
        np.testing.assert_array_equal(mixed.port_modes, ['D', 'C'])

        # Interleave the ports of the two networks: D1, D2, C1, C2.
        both = rf.network.concat_ports([mixed, mixed], port_order='second')
        np.testing.assert_array_equal(both.port_modes, ['D', 'D', 'C', 'C'])
        sub = both.subnetwork([1, 2])
        sub.renumber([0, 1], [1, 0])
        np.testing.assert_array_equal(sub.port_modes, ['C', 'D'])

    def test_de_embed_by_inv(self):
        self.assertEqual(self.ntwk1.inv ** self.ntwk3, self.ntwk2)
        self.assertEqual(self.ntwk3 ** self.ntwk2.inv, self.ntwk1)
        self.assertEqual(self.Fix.inv ** self.Meas ** self.Fix.flipped().inv,
                         self.DUT)

    def test_de_embed_port_impedance(self):
        ntw = self.ntwk1.copy()
        ntw.renormalize((25, 75))
        ntw_inv = ntw.inv
        self.assertTrue(np.allclose(ntw_inv.z0, (75, 25)))
        rst = ntw_inv ** self.ntwk3
        rst.renormalize(50)
        self.assertEqual(rst, self.ntwk2)

    def test_inv_complex_port_impedance(self):
        rng = np.random.default_rng(1)
        freq = rf.Frequency(1, 3, 3, unit='GHz')

        def random_network(z0, s_def):
            shape = (len(freq), len(z0), len(z0))
            s = 0.3 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
            return rf.Network(frequency=freq, s=s, z0=z0, s_def=s_def)

        two_port = ((50, 75), (30 + 20j, 30 + 20j), (20 + 15j, 70 - 10j))
        four_port = (20 + 15j, 45 - 5j, 70 - 10j, 90 + 30j)
        for s_def in S_DEFINITIONS:
            for z0 in two_port:
                with self.subTest(s_def=s_def, z0=z0):
                    a = random_network(z0, s_def)
                    np.testing.assert_allclose(a.inv.a, np.linalg.inv(a.a))
                    if not np.any(a.z0.imag):
                        # unchanged for real port impedances
                        np.testing.assert_array_equal(a.inv.s, rf.network.inv(a.s))
                    # direct connection of two ports with the same impedance
                    thru = impedance_mismatch(a.z0[:, 0], a.z0[:, 0], s_def)
                    np.testing.assert_allclose((a ** a.inv).s, thru, atol=1e-9)

            for z0, z0_dut in (*((z, (40 - 5j, 60 + 25j)) for z in two_port),
                               (four_port, (40 - 5j, 60 + 25j, 55 + 1j, 45 - 9j))):
                with self.subTest(s_def=s_def, z0=z0, deembed=True):
                    a = random_network(z0, s_def)
                    b = random_network(z0_dut, s_def)
                    dut = a.inv ** (a ** b)
                    dut.renormalize(b.z0)
                    np.testing.assert_allclose(dut.s, b.s, atol=1e-9)

    @pytest.mark.skipif("matplotlib" not in sys.modules, reason="Requires matplotlib in sys.modules.")
    def test_plot_one_port_db(self):
        self.ntwk1.plot_s_db(0,0)

    @pytest.mark.skipif("matplotlib" not in sys.modules, reason="Requires matplotlib in sys.modules.")
    def test_plot_one_port_deg(self):
        self.ntwk1.plot_s_deg(0,0)

    @pytest.mark.skipif("matplotlib" not in sys.modules, reason="Requires matplotlib in sys.modules.")
    def test_plot_one_port_smith(self):
        self.ntwk1.plot_s_smith(0,0)

    @pytest.mark.skipif("matplotlib" not in sys.modules, reason="Requires matplotlib in sys.modules.")
    def test_plot_two_port_db(self):
        self.ntwk1.plot_s_db()

    @pytest.mark.skipif("matplotlib" not in sys.modules, reason="Requires matplotlib in sys.modules.")
    def test_plot_two_port_deg(self):
        self.ntwk1.plot_s_deg()

    @pytest.mark.skipif("matplotlib" not in sys.modules, reason="Requires matplotlib in sys.modules.")
    def test_plot_two_port_smith(self):
        self.ntwk1.plot_s_smith()

    @pytest.mark.skipif("matplotlib" not in sys.modules, reason="Requires matplotlib in sys.modules.")
    def test_plot_z_responses_singularities(self):
        with np.errstate(divide='raise'):
            self.o1.plot_z_time_impulse(window = None)

    def test_zy_singularities(self):
        networks = [
            rf.Network(f=[1], s=[1], z0=[50]),
            rf.Network(f=[1], s=[-1], z0=[50]),
            rf.Network(f=[1], s=[[0, 1], [1, 0]], z0=[50]),
            rf.Network(f=[1], s=[[1, 0], [0, 1]], z0=50),
            rf.Network(f=[1], s=[[-1, 0], [0, -1]], z0=50),
            rf.Network(f=[1], s=[[0.5, 0.5], [0.5, 0.5]], z0=[50]),
            rf.Network(f=[1], s=[[-0.5, -0.5], [-0.5, -0.5]], z0=[50]),
        ]
        # These conversion can be very inaccurate since results are very close
        # to singular.
        # Test that they are close with loose accuracy tolerance.
        for net in networks:
            for s_def in S_DEFINITIONS:
                np.testing.assert_allclose(
                    z2s(s2z(net.s, net.z0, s_def=s_def), net.z0, s_def=s_def), net.s, atol=1e-3
                    )
                np.testing.assert_allclose(
                    y2s(s2y(net.s, net.z0, s_def=s_def), net.z0, s_def=s_def), net.s, atol=1e-3
                    )

    def test_y_independent_of_singular_frequency(self):
        freq = Frequency(1, 2, 101, unit='GHz')
        med = DefinedGammaZ0(frequency=freq, z0=50, gamma=1j * 2 * np.pi * freq.f / 3e8)
        # The stub presents an open at 1 GHz and a short at 2 GHz.
        ntwk = med.shunt_delay_short(0.075, unit='m') ** med.isolator()

        np.testing.assert_allclose(ntwk[:-1].y[0, 1, 0], -0.04)
        np.testing.assert_allclose(ntwk.y[0, 1, 0], -0.04)

    def test_conversions(self):
        #Converting to other format and back to S-parameters should return the original network
        s_random = self.rng.uniform(-10, 10, (self.freq.npoints, 2, 2)) +\
                   1j * self.rng.uniform(-10, 10, (self.freq.npoints, 2, 2))
        ntwk_random = rf.Network(s=s_random, frequency=self.freq)
        for test_z0 in (50, 10, 90+10j, 4-100j):
            for test_ntwk in (self.ntwk1, self.ntwk2, self.ntwk3, ntwk_random):
                ntwk = rf.Network(s=test_ntwk.s, f=test_ntwk.f, z0=test_z0)
                np.testing.assert_allclose(a2s(s2a(ntwk.s, test_z0), test_z0), ntwk.s)
                np.testing.assert_allclose(z2s(s2z(ntwk.s, test_z0), test_z0), ntwk.s)
                np.testing.assert_allclose(y2s(s2y(ntwk.s, test_z0), test_z0), ntwk.s)
                np.testing.assert_allclose(h2s(s2h(ntwk.s, test_z0), test_z0), ntwk.s)
                np.testing.assert_allclose(t2s(s2t(ntwk.s)), ntwk.s)
        np.testing.assert_allclose(t2s(s2t(self.Fix.s)), self.Fix.s)

    def test_s2t_t2s_match_single_points(self):
        s = self.rng.normal(size=(7, 4, 4)) + 1j * self.rng.normal(size=(7, 4, 4))
        for convert in (s2t, t2s):
            expected = np.concatenate([convert(point[None]) for point in s])
            np.testing.assert_allclose(convert(s), expected)

    def test_multiport_conversions(self):
        #Converting to other format and back to S-parameters should return the original network
        for ports in range(3, 6):
            s_random = self.rng.uniform(-10, 10, (self.freq.npoints, ports, ports)) +\
                       1j * self.rng.uniform(-10, 10, (self.freq.npoints, ports, ports))
            test_ntwk = rf.Network(s=s_random, frequency=self.freq)
            random_z0 = self.rng.uniform(1, 100, (self.freq.npoints, ports)) +\
                        1j * self.rng.uniform(-100, 100, (self.freq.npoints, ports))
            for test_z0 in (50, random_z0):
                for s_def in S_DEFINITIONS:
                    ntwk = rf.Network(s=test_ntwk.s, f=test_ntwk.f, z0=test_z0, s_def=s_def)
                    np.testing.assert_allclose(
                        z2s(s2z(ntwk.s, test_z0, s_def=s_def), test_z0, s_def=s_def), ntwk.s
                        )
                    np.testing.assert_allclose(
                        y2s(s2y(ntwk.s, test_z0, s_def=s_def), test_z0, s_def=s_def), ntwk.s
                        )

    def test_y_z_compatability(self):
        # Test that np.linalg.inv(Z) == Y
        fpoints = 3
        for p in range(2, 6):
            s = self.rng.uniform(-1, 1, (fpoints, p, p)) + 1j * self.rng.uniform(-1, 1, (fpoints, p, p))
            random_z0 = self.rng.uniform(1, 100, (fpoints, p)) + 1j * self.rng.uniform(-100, 100, (fpoints, p))
            for test_z0 in (50, random_z0):
                for s_def in S_DEFINITIONS:
                    z = s2z(s, test_z0, s_def=s_def)
                    y = np.linalg.inv(z)
                    np.testing.assert_allclose(y2s(y, test_z0, s_def=s_def), s)

    def test_unknown_s_def(self):
        # Test that Exception is raised when given unknown s_def
        s = np.array([0]).reshape(1, 1, 1)
        z0 = np.array([50])
        # These should work
        # These also test that functions work with dtype=float input
        s2z(s, z0)
        z2s(s, z0)
        s2y(s, z0)
        y2s(s, z0)
        with pytest.raises(Exception) as e:
            s2z(s, z0, s_def='error')
        with pytest.raises(Exception) as e:
            z2s(s, z0, s_def='error')
        with pytest.raises(Exception) as e:
            y2s(s, z0, s_def='error')
        with pytest.raises(Exception) as e:
            s2y(s, z0, s_def='error')

    def test_sparam_renormalize(self):
        #Converting to other format and back to S-parameters should return the original network
        for ports in range(2, 6):
            s_random = self.rng.uniform(-10, 10, (self.freq.npoints, ports, ports)) +\
                       1j * self.rng.uniform(-10, 10, (self.freq.npoints, ports, ports))
            test_ntwk = rf.Network(s=s_random, frequency=self.freq)
            random_z0 = self.rng.uniform(1, 100, size=(self.freq.npoints, ports)) +\
                        1j*self.rng.uniform(-100, 100, size=(self.freq.npoints, ports))
            for test_z0 in (50, 20+60j, random_z0):
                for method in S_DEFINITIONS:
                    ntwk = rf.Network(s=test_ntwk.s, f=test_ntwk.f, z0=50)
                    ntwk_renorm = ntwk.copy()
                    ntwk_renorm.renormalize(test_z0, method)
                    ntwk_renorm.renormalize(50, method)
                    np.testing.assert_allclose(ntwk_renorm.s, ntwk.s)

    def test_sparam_renorm_s2s(self):
        """
        Test changing S-parameter definition with complex ports
        """
        for ports in range(2, 6):
            s_random = self.rng.uniform(-10, 10, (self.freq.npoints, ports, ports)) +\
                       1j * self.rng.uniform(-10, 10, (self.freq.npoints, ports, ports))
            test_ntwk = rf.Network(s=s_random, frequency=self.freq)
            random_z0 = self.rng.uniform(1, 100, size=(self.freq.npoints, ports)) +\
                        1j*self.rng.uniform(-100, 100, size=(self.freq.npoints, ports))
            for def1 in S_DEFINITIONS:
                for def2 in S_DEFINITIONS:
                    ntwk = rf.Network(s=test_ntwk.s, f=test_ntwk.f, z0=random_z0, s_def=def1)
                    ntwk_renorm = ntwk.copy()
                    ntwk_renorm.renormalize(ntwk.z0, s_def=def2)
                    np.testing.assert_allclose(ntwk_renorm.z, ntwk.z)
                    ntwk_renorm.renormalize(ntwk.z0, s_def=def1)
                    np.testing.assert_allclose(ntwk_renorm.s, ntwk.s)
                    np.testing.assert_allclose(ntwk_renorm.z0, ntwk.z0)

    def test_sparam_renorm_different_z0(self):
        """
        Test changing S-parameter definition with complex ports.
        renormalize handles cases with same z0 and different z0 before and
        after conversion with different method.
        """
        for ports in range(2, 6):
            s_random = self.rng.uniform(-10, 10, (self.freq.npoints, ports, ports)) +\
                       1j * self.rng.uniform(-10, 10, (self.freq.npoints, ports, ports))
            test_ntwk = rf.Network(s=s_random, frequency=self.freq)
            random_z0 = self.rng.uniform(1, 100, size=(self.freq.npoints, ports)) +\
                        1j*self.rng.uniform(-100, 100, size=(self.freq.npoints, ports))
            random_z0_2 = self.rng.uniform(1, 100, size=(self.freq.npoints, ports)) +\
                        1j*self.rng.uniform(-100, 100, size=(self.freq.npoints, ports))
            for def1 in S_DEFINITIONS:
                for def2 in S_DEFINITIONS:
                    ntwk = rf.Network(s=test_ntwk.s, f=test_ntwk.f, z0=random_z0, s_def=def1)
                    ntwk_renorm = ntwk.copy()
                    ntwk_renorm.renormalize(random_z0_2, s_def=def2)
                    np.testing.assert_allclose(ntwk_renorm.z, ntwk.z)
                    ntwk_renorm.renormalize(ntwk.z0, s_def=def1)
                    np.testing.assert_allclose(ntwk_renorm.s, ntwk.s)
                    np.testing.assert_allclose(ntwk_renorm.z0, ntwk.z0)

    def test_setters(self):
        s_random = self.rng.uniform(-10, 10, (self.freq.npoints, 2, 2)) +\
                   1j * self.rng.uniform(-10, 10, (self.freq.npoints, 2, 2))
        ntwk = rf.Network(s=s_random, frequency=self.freq)
        ntwk.z0 = self.rng.uniform(1, 100, len(ntwk.z0)) + 1j*self.rng.uniform(-100, 100, len(ntwk.z0))
        ntwk.s = ntwk.s
        np.testing.assert_allclose(ntwk.s, s_random)
        ntwk.a = ntwk.a
        np.testing.assert_allclose(ntwk.s, s_random)
        ntwk.z = ntwk.z
        np.testing.assert_allclose(ntwk.s, s_random)
        ntwk.y = ntwk.y
        np.testing.assert_allclose(ntwk.s, s_random)
        ntwk.t = ntwk.t
        np.testing.assert_allclose(ntwk.s, s_random)
        ntwk.h = ntwk.h
        np.testing.assert_allclose(ntwk.s, s_random)

    def test_s_def_setters(self):
        s_random = self.rng.uniform(-10, 10, (self.freq.npoints, 2, 2)) +\
            1j * self.rng.uniform(-10, 10, (self.freq.npoints, 2, 2))
        z0_scalar = 50
        z0_array_port = self.rng.uniform(1, 100, 2)
        z0_array_freq = self.rng.uniform(1, 100, self.freq.npoints) +\
            1j*self.rng.uniform(-100, 100, self.freq.npoints)
        z0_array_freq_port = self.rng.uniform(1, 100, (self.freq.npoints,2)) +\
            1j*self.rng.uniform(-100, 100, (self.freq.npoints,2))

        for z0 in [z0_scalar, z0_array_port, z0_array_freq, z0_array_freq_port]:
            ntwk = rf.Network(s=s_random, frequency=self.freq, z0=z0)

            s_traveling = s2s(s_random, z0, 'traveling', ntwk.s_def)
            s_power = s2s(s_random, z0, 'power', ntwk.s_def)
            s_pseudo = s2s(s_random, z0, 'pseudo', ntwk.s_def)

            ntwk.s_traveling = s_traveling
            np.testing.assert_allclose(ntwk.s, s_random)
            ntwk.s_power = s_power
            np.testing.assert_allclose(ntwk.s, s_random)
            ntwk.s_pseudo = s_pseudo
            np.testing.assert_allclose(ntwk.s, s_random)

            np.testing.assert_allclose(ntwk.s_traveling, s_traveling)
            np.testing.assert_allclose(ntwk.s_power, s_power)
            np.testing.assert_allclose(ntwk.s_pseudo, s_pseudo)

    def test_abcd_h_g_s_def(self):
        """
        a, h and g must follow the network s_def for complex, unequal z0 and
        a non-reciprocal Z, checked against port voltage/current relations.
        """
        freq = Frequency(1, 1, 1, 'GHz')
        z0 = np.array([[50 + 15j, 75 - 12j]])
        Z = np.array([[[80 + 10j, 12 + 4j], [9 - 3j, 60 + 7j]]])
        z11, z12, z21, z22 = Z[0].ravel()

        # V1 = z11 I1 + z12 I2, V2 = z21 I1 + z22 I2, ABCD uses I_out = -I2
        a_ref = np.array([[[z11 / z21, (z11 * z22 - z12 * z21) / z21], [1 / z21, z22 / z21]]])
        # h: (V1, I2) = h (I1, V2), g: (I1, V2) = g (V1, I2)
        h_ref = np.array([[[(z11 * z22 - z12 * z21) / z22, z12 / z22], [-z21 / z22, 1 / z22]]])
        g_ref = np.linalg.inv(h_ref)

        for s_def in S_DEFINITIONS:
            ntwk = rf.Network(frequency=freq, z=Z, z0=z0, s_def=s_def)
            np.testing.assert_allclose(ntwk.a, a_ref)
            np.testing.assert_allclose(ntwk.h, h_ref)
            np.testing.assert_allclose(ntwk.g, g_ref)
            np.testing.assert_allclose(s2a(ntwk.s, z0, s_def), a_ref)
            np.testing.assert_allclose(s2h(ntwk.s, z0, s_def), h_ref)
            np.testing.assert_allclose(s2g(ntwk.s, z0, s_def), g_ref)
            for ref, to_s in ((a_ref, a2s), (h_ref, h2s), (g_ref, g2s)):
                np.testing.assert_allclose(to_s(ref, z0, s_def), ntwk.s)

            for name, ref in (('a', a_ref), ('h', h_ref), ('g', g_ref)):
                other = rf.Network(frequency=freq, s=np.zeros((1, 2, 2)), z0=z0, s_def=s_def)
                setattr(other, name, ref)
                np.testing.assert_allclose(other.z, Z)

    def test_abcd_s_def_ideal_thru(self):
        """ABCD of an ideal thru has a singular Z but must convert for every s_def."""
        freq = Frequency(1, 1, 1, 'GHz')
        z0 = np.array([[50 + 15j, 75 - 12j]])
        thru = np.eye(2, dtype=complex)[None]
        for s_def in S_DEFINITIONS:
            ntwk = rf.Network(frequency=freq, s=np.zeros((1, 2, 2)), z0=z0, s_def=s_def)
            ntwk.a = thru
            self.assertTrue(np.isfinite(ntwk.s).all())
            np.testing.assert_allclose(ntwk.a, thru, atol=1e-12)

    def test_s2s_mixed_port_impedances(self):
        # Use the same physical network as an independent reference for each definition.
        z = np.array([[[60, 5j], [12, 35]], [[55, 8], [-3j, 70]]])
        z0 = np.array([[50, 30+10j], [40-15j, 75+5j]])
        for old, new in itertools.permutations(S_DEFINITIONS, 2):
            s = z2s(z, z0, s_def=old)
            s.flags.writeable = False
            expected = z2s(z, z0, s_def=new)
            np.testing.assert_allclose(s2s(s, z0, new, old), expected, rtol=1e-13, atol=1e-14)

    def test_s2s_matched_ports(self):
        # Pseudo and traveling waves differ only in normalization.
        s = np.array([[[0., 1.], [1., 0.]]])
        for old, new in [('pseudo', 'traveling'), ('traveling', 'pseudo')]:
            converted = s2s(s, [50+10j, 75-10j], new, old)
            np.testing.assert_array_equal(converted.diagonal(axis1=1, axis2=2), [[0, 0]])

    def test_real_s_def_conversion_with_complex_z0(self):
        """Real-valued through data must retain complex wave coefficients."""
        s = np.array([[[0., 1.], [1., 0.]]])
        z0 = 3 + 4j
        power = np.array([[[4j / z0, 3 / z0], [3 / z0, 4j / z0]]])
        for s_def in ('pseudo', 'traveling'):
            np.testing.assert_allclose(s2s(s, z0, 'power', s_def), power)
            np.testing.assert_allclose(s2a(s, z0, s_def), np.eye(2)[None], atol=1e-12)

    def test_sparam_conversion_with_complex_char_impedance(self):
        """
        Renormalize a 2-port network wrt to complex characteristic impedances
        using power-waves definition of s-param
        Example based on scikit-rf issue #313
        """
        f0 = rf.Frequency(75.8, npoints=1, unit='GHz')
        s0 = np.array([
                [-0.194 - 0.228j, -0.721 + 0.160j],
                [-0.721 + 0.160j, +0.071 - 0.204j]])
        ntw = rf.Network(frequency=f0, s=s0, z0=50, name='dut')

        # complex characteristic impedance to renormalize to
        zdut = 100 + 10j

        # reference solutions obtained from ANSYS Circuit or ADS (same res)
        # case 1: z0=[50, zdut]
        s_ref = np.array([[
            [-0.01629813-0.29764199j, -0.6726785 +0.24747539j],
            [-0.6726785 +0.24747539j, -0.30104687-0.10693578j]]])
        np.testing.assert_allclose(z2s(ntw.z, z0=[50, zdut]), s_ref)
        np.testing.assert_allclose(renormalize_s(ntw.s, [50,50], [50,zdut]), s_ref)

        # case 2: z0=[zdut, zdut]
        s_ref = np.array([[
            [-0.402829859501534 - 0.165007172677339j,-0.586542065592524 + 0.336098534178339j],
            [-0.586542065592524 + 0.336098534178339j,-0.164707376748782 - 0.21617153431756j]]])
        np.testing.assert_allclose(z2s(ntw.z, z0=[zdut, zdut]), s_ref)
        np.testing.assert_allclose(renormalize_s(ntw.s, [50,50], [zdut,zdut]), s_ref)

        # Comparing Z and Y matrices from reference ones (from ADS)
        # Z or Y matrices do not depend of characteristic impedances.
        # Precision is 1e-4 due to rounded results in ADS export files
        z_ref = np.array([[
            [34.1507 -65.6786j, -37.7994 +73.7669j],
            [-37.7994 +73.7669j, 55.2001 -86.8618j]]])
        np.testing.assert_allclose(ntw.z, z_ref, atol=1e-4)

        y_ref = np.array([[
            [0.0926 +0.0368j, 0.0770 +0.0226j],
            [0.0770 +0.0226j, 0.0686 +0.0206j]]])
        np.testing.assert_allclose(ntw.y, y_ref, atol=1e-4)

    def test_sparam_conversion_vs_sdefinition(self):
        """
        Check that power-wave or pseudo-waves scattering parameters definitions
        give same results for real characteristic impedances
        """
        f0 = rf.Frequency(75.8, npoints=1, unit='GHz')
        s_ref = np.array([[  # random values
            [-0.1000 -0.2000j, -0.3000 +0.4000j],
            [-0.3000 +0.4000j, 0.5000 -0.6000j]]])
        ntw = rf.Network(frequency=f0, s=s_ref, z0=50, name='dut')

        # renormalize s parameter according one of the definition.
        # As characteristic impedances are all real, should be all equal
        np.testing.assert_allclose(ntw.s, s_ref)
        np.testing.assert_allclose(renormalize_s(ntw.s, 50, 50, s_def='power'), s_ref)
        np.testing.assert_allclose(renormalize_s(ntw.s, 50, 50, s_def='pseudo'), s_ref)
        np.testing.assert_allclose(renormalize_s(ntw.s, 50, 50, s_def='traveling'), s_ref)

        # also check Z and Y matrices, just in case
        z_ref = np.array([[
            [18.0000 -16.0000j, 20.0000 + 40.0000j],
            [20.0000 +40.0000j, 10.0000 -80.0000j]]])
        np.testing.assert_allclose(ntw.z, z_ref, atol=1e-4)

        y_ref = np.array([[
            [0.0251 +0.0023j, 0.0123 -0.0066j],
            [0.0123 -0.0066j, 0.0052 +0.0055j]]])
        np.testing.assert_allclose(ntw.y, y_ref, atol=1e-4)

        # creating network by specifying s-params definition
        ntw_power = rf.Network(frequency=f0, s=s_ref, z0=50, s_def='power')
        ntw_pseudo = rf.Network(frequency=f0, s=s_ref, z0=50, s_def='pseudo')
        ntw_legacy = rf.Network(frequency=f0, s=s_ref, z0=50, s_def='traveling')
        self.assertTrue(ntw_power == ntw_pseudo)
        self.assertTrue(ntw_power == ntw_legacy)

    def test_sparam_from_hfss_with_power_wave(self):
        """
        Open a Touchstone generated by HFSS with the power-wave definition.
        """
        pwfile = 'hfss_oneport_powerwave.s1p'

        # s_def must be explicitly passed as 'power',
        # otherwise 'traveling' would have been assumed (being default HFSS setting)
        ntwk_orig = rf.Network(os.path.join(self.test_dir, pwfile))
        self.assertEqual(ntwk_orig.s_def, S_DEF_HFSS_DEFAULT)

        ntwk_orig = rf.Network(os.path.join(self.test_dir, pwfile), s_def='power')
        self.assertEqual(ntwk_orig.s_def, 'power')

        # write Touchstone file and read it. Results should be the same
        with tempfile.TemporaryDirectory() as tempdir:
            pwfile_skrf = os.path.join(tempdir, 'skrf_oneport_powerwave.s1p')
            ntwk_orig.write_touchstone(pwfile_skrf, write_z0=True, form='RI')
            ntwk_skrf = rf.Network(pwfile_skrf)

        # check if the s_def could be correctly recovered from scikit-rf's Touchstone file
        self.assertTrue(ntwk_orig.s_def == ntwk_skrf.s_def)
        self.assertTrue(ntwk_orig == ntwk_skrf)

    def test_network_from_z_or_y(self):
        ' Construct a network from its z or y parameters '
        # test for both real and complex char. impedance
        # and for 2 frequencies
        z0 = [self.rng.random(), self.rng.random()+1j*self.rng.random()]
        freqs = np.array([1, 2])
        # generate arbitrary complex z and y
        z_ref = self.rng.random((2,3,3)) + 1j*self.rng.random((2,3,3))
        y_ref = self.rng.random((2,3,3)) + 1j*self.rng.random((2,3,3))
        # create networks from z or y and compare ntw.z to the reference
        # check that the conversions work for all s-param definitions
        for s_def in S_DEFINITIONS:
            ntwk = rf.Network(s_def=s_def)
            ntwk.z0 = fix_z0_shape(z0, 2, 3)
            ntwk.frequency = Frequency.from_f(freqs, unit='GHz')
            # test #1: define the network directly from z
            ntwk.z = z_ref
            np.testing.assert_allclose(ntwk.z, z_ref)
            # test #2: define the network from s, after z -> s (s_def is important)
            ntwk.s = z2s(z_ref, z0, s_def=s_def)
            np.testing.assert_allclose(ntwk.z, z_ref)
            # test #3: define the network directly from y
            ntwk.y = y_ref
            np.testing.assert_allclose(ntwk.y, y_ref)
            # test #4: define the network from s, after y -> s (s_def is important)
            ntwk.s = y2s(y_ref, z0, s_def=s_def)
            np.testing.assert_allclose(ntwk.y, y_ref)

    def test_z0_pure_imaginary(self):
        ' Test cases where z0 is pure imaginary '
        # test that conversion to Z or Y does not give NaN for pure imag z0
        for s_def in S_DEFINITIONS:
            ntwk = rf.Network(s_def=s_def)
            ntwk.z0 = np.array([50j, -50j])
            ntwk.frequency = Frequency.from_f(np.array([1000]), unit='GHz')
            ntwk.s = self.rng.random((1,2,2)) + self.rng.random((1,2,2))*1j
            self.assertFalse(np.any(np.isnan(ntwk.z)))
            self.assertFalse(np.any(np.isnan(ntwk.y)))

    def test_z0_scalar(self):
        'Test a scalar z0'
        ntwk = rf.Network()
        ntwk.z0 = 1
        # Test setting the z0 before and after setting the s shape
        self.assertEqual(ntwk.z0, 1)
        ntwk.s = self.rng.random((1,2,2))
        ntwk.z0 = 10
        self.assertTrue(np.allclose(ntwk.z0, np.full((1,2), 10)))

    def test_z0_vector(self):
        'Test a 1 dimensional z0'
        ntwk = rf.Network()
        z0 = [1,2]
        # Test setting the z0 before and after setting the s shape
        ntwk.z0 = [1,2] # Passing as List
        self.assertTrue(np.allclose(ntwk.z0, np.array(z0, dtype=complex)))
        ntwk.z0 = np.array(z0[::-1]) # Passing as np.array
        self.assertTrue(np.allclose(ntwk.z0, np.array(z0[::-1], dtype=complex)))

        # If the s-array has been set, the z0 value should broadcast to the required shape
        ntwk.s = self.rng.random((3,2,2))
        ntwk.z0 = z0
        self.assertTrue(np.allclose(ntwk.z0, np.array([z0, z0, z0], dtype=complex)))

        # If the s-array has been set and we want to set z0 along the frequency axis,
        # wer require the frequency vector to be set too.
        # Unfortunately the frequency vector and the s shape can distinguish
        z0 = [1,2,3]
        ntwk.s = self.rng.random((3,2,2))
        ntwk.z0 = z0[::-1]

        ntwk.frequency = Frequency.from_f([1,2,3], unit='GHz')
        self.assertTrue(np.allclose(ntwk.z0, np.array([z0[::-1], z0[::-1]], dtype=complex).T))

    def test_z0_matrix(self):
        ntwk = rf.Network()
        z0 = [[1,2]]
        ntwk.z0 = z0
        self.assertTrue(np.allclose(ntwk.z0, np.array(z0, dtype=complex)))
        ntwk.z0 = np.array(z0) + 1 # Passing as np.array
        self.assertTrue(np.allclose(ntwk.z0, np.array(z0, dtype=complex)+1))

        # Setting the frequency is required to be set, as the matrix size is checked against the
        # frequency vector
        ntwk.s = self.rng.random((1,2,2))
        ntwk.frequency = Frequency.from_f([1], unit='GHz')
        ntwk.z0 = z0
        self.assertTrue(np.allclose(ntwk.z0, np.array(z0, dtype=complex)))

    def test_z0_assign(self):
        """ Test that z0 getter returns a reference to _z0 so that it can
        be assigned to with array indexing"""
        ntwk = rf.Network(s=np.zeros((3,2,2)), f=[1,2,3])
        ntwk.z0[0, 0] = 2
        self.assertTrue(ntwk.z0[0, 0] == 2)

        ntwk = rf.Network(s=np.zeros((3,2,2)), f=[1,2,3], z0=np.ones(3))
        ntwk.z0[0, 0] = 2
        self.assertTrue(ntwk.z0[0, 0] == 2)

        ntwk = rf.Network(s=np.zeros((3,2,2)), f=[1,2,3], z0=np.ones((3,2)))
        ntwk.z0[0, 0] = 2
        self.assertTrue(ntwk.z0[0, 0] == 2)

    def test_yz(self):
        tinyfloat = 1e-12
        ntwk = rf.Network()
        ntwk.z0 = np.array([28,75+3j])
        ntwk.frequency = Frequency.from_f(np.array([1000, 2000]), unit='GHz')
        ntwk.s = z2s(np.array([[[1+1j,5,11],[40,5,3],[16,8,9+8j]],
                                   [[1,20,3],[14,10,16],[27,18,-19-2j]]]))
        self.assertTrue((abs(y2z(ntwk.y)-ntwk.z) < tinyfloat).all())
        self.assertTrue((abs(y2s(ntwk.y, ntwk.z0)-ntwk.s) < tinyfloat).all())
        self.assertTrue((abs(z2y(ntwk.z)-ntwk.y) < tinyfloat).all())
        self.assertTrue((abs(z2s(ntwk.z, ntwk.z0)-ntwk.s) < tinyfloat).all())

    def test_mul(self):
        a = rf.Network(f=[1,2],s=[1+2j, 3+4j],z0=1)
        # operating on  networks
        self.assertTrue( ((a*a).s == np.array([[[-3+4j]],[[-7+24j]]])).all())
        # operating on numbers
        self.assertTrue( ((2*a*2).s == np.array([[[4+8j]],[[12+16j]]])).all())
        # operating on list
        self.assertTrue( ((a*[1,2]).s == np.array([[[1+2j]],[[6+8j]]])).all())
        self.assertTrue( (([1,2]*a).s == np.array([[[1+2j]],[[6+8j]]])).all())

    def test_sub(self):
        a = rf.Network(f=[1,2],s=[1+2j, 3+4j],z0=1)
        # operating on  networks
        self.assertTrue( ((a-a).s == np.array([[[0+0j]],[[0+0j]]])).all())
        # operating on numbers
        self.assertTrue( ((a-(2+2j)).s == np.array([[[-1+0j]],[[1+2j]]])).all())
        # operating on list
        self.assertTrue( ((a-[1+1j,2+2j]).s == np.array([[[0+1j]],[[1+2j]]])).all())

    def test_div(self):
        a = rf.Network(f=[1,2],s=[1+2j, 3+4j],z0=1)
        # operating on  networks
        self.assertTrue( ((a/a).s == np.array([[[1+0j]],[[1+0j]]])).all())
        # operating on numbers
        self.assertTrue( ((a/2.).s == np.array([[[.5+1j]],[[3/2.+2j]]])).all())
        # operating on list
        self.assertTrue( ((a/[1,2]).s == np.array([[[1+2j]],[[3/2.+2j]]])).all())

    def test_add(self):
        a = rf.Network(f=[1,2],s=[1+2j, 3+4j],z0=1)
        # operating on  networks
        self.assertTrue( ((a+a).s == np.array([[[2+4j]],[[6+8j]]])).all())
        # operating on numbers
        self.assertTrue( ((a+2+2j).s == np.array([[[3+4j]],[[5+6j]]])).all())
        # operating on list
        self.assertTrue( ((a+[1+1j,2+2j]).s == np.array([[[2+3j]],[[5+6j]]])).all())

    def test_operators_with_number_multiport(self):
        for nports in (2, 3):
            s = np.arange(1, 2 * nports**2 + 1).reshape(2, nports, nports) * (1 + 1j)
            a = rf.Network(f=[1, 2], s=s, z0=1)

            for number in (2, 2 - 1j):
                np.testing.assert_allclose((a * number).s, s * number)
                np.testing.assert_allclose((number * a).s, s * number)
                np.testing.assert_allclose((a + number).s, s + number)
                np.testing.assert_allclose((number + a).s, s + number)
                np.testing.assert_allclose((a - number).s, s - number)
                np.testing.assert_allclose((number - a).s, number - s)
                np.testing.assert_allclose((a / number).s, s / number)

            # one matrix for all frequencies
            np.testing.assert_allclose((a * s[0]).s, s * s[0])

    def test_interpolate_linear(self):
        net = rf.Network(f=[0, 1, 3, 4], s=[0,1,9,16], f_unit="Hz")

        interp = net.interpolate(rf.Frequency(0, 4, 5, unit="Hz"), kind="linear")
        assert np.allclose(interp.s[2], 5.0)

    def test_interpolate_after_default_unit_changes(self):
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "GHz"):
            net = rf.Network(f=[1, 2, 3], f_unit="GHz", s=[0.2, 0.4, 0.6])
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "THz"):
            interpolated = net.interpolate(5)

        np.testing.assert_allclose(interpolated.f, np.linspace(1, 3, 5) * 1e9)
        np.testing.assert_allclose(interpolated.s[:, 0, 0], np.linspace(0.2, 0.6, 5))
        self.assertEqual(net.frequency.unit, "GHz")
        np.testing.assert_array_equal(net.f, [1e9, 2e9, 3e9])

    def test_interpolate_cubic(self):
        net = rf.Network(f=[0, 1, 3, 4], s=[0,1,9,16], f_unit="Hz")

        interp = net.interpolate(rf.Frequency(0, 4, 5, unit="Hz"), kind="cubic")
        assert np.allclose(interp.s[2], 4.0)

    def test_interpolate_rational(self):
        a = rf.Network(f=np.linspace(1,2,5),s=np.linspace(0,1,5)*(1+1j),z0=1, f_unit="ghz")
        freq = rf.Frequency.from_f(np.linspace(1,2,6,endpoint=True), unit='GHz')
        b = a.interpolate(freq, kind='rational')
        self.assertFalse(any(np.isnan(b.s)))
        # Test that the endpoints are the equal
        self.assertTrue(b.s[0] == a.s[0])
        self.assertTrue(b.s[-1] == a.s[-1])
        # Check that abs(S) is increasing
        self.assertTrue(all(np.diff(np.abs(b.s.flatten())) > 0))
        self.assertTrue(b.z0[0] == a.z0[0])

    def test_interpolate_freq_cropped(self):
        a = rf.Network(f=np.arange(20), s=np.arange(20)*(1+1j),z0=1, f_unit="ghz")
        freq = rf.Frequency.from_f(np.linspace(1,2,3,endpoint=True), unit='GHz')
        for method in ('linear', 'cubic', 'quadratic', 'rational'):
            b = a.interpolate(freq, freq_cropped=False, kind=method)
            c = a.interpolate(freq, kind=method)
            self.assertTrue(np.allclose(b.s, c.s))

    def test_crop_out_of_range_message(self):
        a = rf.Network(f=[1, 2, 3], s=[1, 2, 3], z0=50, f_unit="ghz")
        with pytest.raises(ValueError, match=r"largest frequency in this Network object, which was 3\.0$"):
            a.cropped(4, 5)
        with pytest.raises(ValueError, match=r"smallest frequency in this Network object, which was 1\.0$"):
            a.cropped(0.1, 0.5)

    def test_interpolate_self(self):
        """Test resample."""
        a = rf.Network(f=[1,2], s=[1+2j, 3+4j], z0=1)
        a.interpolate_self(4)
        self.assertEqual(len(a), 4)
        # also test the alias name
        a.resample(6)
        self.assertEqual(len(a), 6)
        # TODO: numerically test for correct interpolation

    def test_slicer(self):
        a = rf.Network(f=[1,2,4,5,6],
                       s=[1,1,1,1,1],
                       z0=50,
                       f_unit="ghz")

        b = a['2-5ghz']
        tinyfloat = 1e-12
        self.assertTrue((abs(b.frequency.f - [2e9,4e9,5e9]) < tinyfloat).all())

    def test_slicer_by_index_keeps_attributes(self):
        a = rf.Network(f=[1, 2, 3], s=np.zeros((3, 4, 4)), z0=50 + 20j,
                       s_def='traveling', comments='comment', params={'bias': 1.0})
        a.se2gmm(2)

        for key in (1, slice(1, 3)):
            b = a[key]
            self.assertEqual(b.s_def, 'traveling')
            self.assertEqual(list(b.port_modes), ['D', 'D', 'C', 'C'])
            self.assertEqual(b.comments, 'comment')
            self.assertEqual(b.params, {'bias': 1.0})
            np.testing.assert_allclose(b.z, a.z[key].reshape(-1, 4, 4))

    def test_slicer_by_index_port_modes(self):
        a = rf.Network(f=[1, 2, 3], s=np.zeros((3, 2, 2)), z0=50)
        b = rf.Network()
        b.copy_from(a)  # port_modes is empty
        c = a.subnetwork([0, 1])  # port_modes is a list

        for ntwk in (b, c):
            port_modes = ntwk[0:2].port_modes
            self.assertIsInstance(port_modes, np.ndarray)
            self.assertEqual(list(port_modes), ['S', 'S'])

    def test_slice_network_from_old_pickle(self):
        a = rf.Network(f=[1, 2, 3], s=np.zeros((3, 4, 4)), z0=50)
        a.se2gmm(2)
        state = a.__dict__.copy()
        port_modes = state.pop('_port_modes')
        state['port_names'] = state.pop('_port_names')  # a plain attribute before 2.1
        del state['_ext_attrs']  # since version 1.1
        del state['params']  # since version 0.21

        # port_modes was a plain attribute at first, and did not exist before
        for old_attributes, expected in (({'port_modes': port_modes}, ['D', 'D', 'C', 'C']),
                                         ({}, ['S', 'S', 'S', 'S']),
                                         ({'_port_modes': np.array([])}, ['S', 'S', 'S', 'S'])):
            b = rf.Network.__new__(rf.Network)
            b.__setstate__({**state, **old_attributes})

            for ntwk in (b, b.copy(), b[0:2]):
                self.assertEqual(list(ntwk.port_modes), expected)
            self.assertEqual(b.copy(), a)
            self.assertIsNone(b.port_names)

    def test_port_names_from_old_pickle(self):
        # connect() could make an array of the port names in versions 1.6 to 2.0,
        # and 2.3 saves it as _port_names if it has read such a file
        for key in ('port_names', '_port_names'):
            a = rf.Network(f=[1], s=np.zeros((1, 2, 2)), z0=50)
            a.__setstate__({**a.__dict__, key: np.array(['in', 'out'])})

            self.assertEqual(a.port_names, ['in', 'out'])
            self.assertIn('! Port[2] = out', a.write_touchstone('a', return_string=True))

    def test_write_touchstone_text_not_in_latin1(self):
        for text, encoding in (('width 5 µm', 'latin-1'), ('50 Ω line', 'utf-8')):
            a = rf.Network(f=[1, 2, 3], s=[0.1, 0.2, 0.3], z0=50, comments=text)
            b = rf.Network(f=[1, 2, 3], s=[0.1, 0.2, 0.3], z0=50, port_names=[text])
            for ntwk in (a, a[0:2], b):
                with self.subTest(text, n=len(ntwk)), tempfile.TemporaryDirectory() as tmpdir:
                    path = os.path.join(tmpdir, 'a.s1p')
                    ntwk.write_touchstone(path)
                    with open(path, encoding=encoding) as file:
                        self.assertIn(text, file.read())
                    self.assertEqual(len(rf.Network(path)), len(ntwk))

        # comments that are not a string are left out
        c = rf.Network(f=[1], s=[0.1], z0=50, comments=['a', 'b'])
        self.assertTrue(c.write_touchstone('c', return_string=True, skrf_comment=False).startswith('#'))

    # Network classifiers
    def test_reciprocity_sweep(self):
        s = np.array([[[0, 3j], [4, 0]], [[0, 1j], [1j, 0]]])
        ntwk = rf.Network(f=[1, 2], f_unit='GHz', s=s.copy())
        result = ntwk.reciprocity
        np.testing.assert_array_equal(result, [[[0, 5], [5, 0]], [[0, 0], [0, 0]]])
        np.testing.assert_array_equal(ntwk.s, s)
        self.assertEqual(result.dtype, ntwk.s.dtype)

    def test_reciprocity_empty_sweep(self):
        s = np.empty((0, 2, 2), dtype=complex)
        self.assertEqual(rf.network.reciprocity(s).shape, s.shape)

    def test_reciprocity_one_port(self):
        with self.assertRaises(ValueError):
            rf.network.reciprocity(np.zeros((2, 1, 1), dtype=complex))

    def test_is_reciprocal(self):
        a = rf.Network(f=[1],
                       s=[[0, 1, 0],
                          [0, 0, 1],
                          [1, 0, 0]],
                       z0=50)
        self.assertFalse(a.is_reciprocal(), 'A circulator is not reciprocal.')
        b = rf.Network(f=[1],
                       s=[[0, 0.5, 0.5],
                          [0.5, 0, 0.5],
                          [0.5, 0.5, 0]],
                       z0=50)
        self.assertTrue(b.is_reciprocal(), 'This power divider is reciprocal.')
        return

    def test_is_symmetric(self):
        # 2-port
        a = rf.Network(f=[1, 2, 3],
                       s=[[[-1, 0], [0, -1]],
                          [[-2, 0], [0, -2]],
                          [[1, 0], [0, 1]]],
                       z0=50)
        self.assertTrue(a.is_symmetric(), 'A short is symmetric.')
        self.assertRaises(ValueError, a.is_symmetric, port_order={1: 2})  # error raised by renumber()
        a.s[0, 0, 0] = 1
        self.assertFalse(a.is_symmetric(), 'non-symmetrical')

        # another 2-port (transmission line with 201 frequency samples)
        nw_line = rf.data.line
        self.assertTrue(nw_line.is_symmetric())

        # another 2-port (ring slot with 201 frequency samples)
        nw_ringslot = rf.data.ring_slot
        self.assertFalse(nw_ringslot.is_symmetric())

        # 3-port
        b = rf.Network(f=[1, 3],
                       s=[[[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
                          [[0, 0.2, 0.2], [0.2, 0, 0.2], [0.2, 0.2, 0]]],
                       z0=50)
        with self.assertRaises(ValueError) as context:
            b.is_symmetric()
        self.assertEqual(str(context.exception),
                         'Using is_symmetric() is only valid for a 2N-port network (N=2,4,6,8,...)')

        # 4-port
        c = rf.Network(f=[1, 3, 5, 6],
                       s=[[[0, 1j, 1, 0], [1j, 0, 0, 1], [1, 0, 0, 1j], [0, 1, 1j, 0]],
                          [[0, 0.8j, 0.7, 0], [0.8j, 0, 0, 0.7], [0.7, 0, 0, 0.8j], [0, 0.7, 0.8j, 0]],
                          [[0, 0.3j, 1, 0], [0.3j, 0, 0, 1], [1, 0, 0, 0.3j], [0, 1, 0.3j, 0]],
                          [[0, -1j, -1, 0], [-1j, 0, 0, -1], [-1, 0, 0, -1j], [0, -1, -1j, 0]]],
                       z0=50)
        self.assertTrue(c.is_symmetric(n=2), 'This quadrature hybrid coupler is symmetric.')
        self.assertTrue(c.is_symmetric(n=2, port_order={0: 1, 1: 2, 2: 3, 3: 0}),
                        'This quadrature hybrid coupler is symmetric even after rotation.')
        with self.assertRaises(ValueError) as context:
            c.is_symmetric(n=3)
        self.assertEqual(str(context.exception), 'specified order n = 3 must be between 1 and N = 2, inclusive')

        d = rf.Network(f=[1],
                       s=[[1, 0, 0, 0],
                          [1, 0, 0, 0],
                          [1, 0, 0, 1],
                          [0, 1, 0, 1]],
                       z0=50)
        self.assertTrue(d.is_symmetric(n=1), 'This contrived non-reciprocal device has a line of symmetry.')
        self.assertFalse(d.is_symmetric(n=2), 'This device only has first-order line symmetry.')
        self.assertFalse(d.is_symmetric(port_order={0: 1, 1: 0}),
                         'This device is no longer symmetric after reordering ports 1 and 2.')
        self.assertTrue(d.is_symmetric(port_order={0: 1, 1: 0, 2: 3, 3: 2}),
                        'This device is symmetric after swapping ports 1 with 2 and 3 with 4.')

        # 6-port
        x = rf.Network(f=[1],
                       s=[[0, 0, 0, 0, 0, 0],
                          [0, 1, 9, 0, 0, 0],
                          [0, 0, 2, 0, 0, 0],
                          [0, 0, 0, 2, 0, 0],
                          [0, 0, 0, 9, 1, 0],
                          [0, 0, 0, 0, 0, 0]],
                       z0=50)
        self.assertFalse(x.is_symmetric(n=3))
        self.assertFalse(x.is_symmetric(n=2))
        self.assertTrue(x.is_symmetric(n=1))
        self.assertTrue(x.is_symmetric(n=1, port_order={-3: -1, -1: -3, 0: 2, 2: 0}))

        # 8-port
        s8p_diag = [1j, -1j, -1j, 1j, 1j, -1j, -1j, 1j]
        s8p_mat = np.identity(8, dtype=complex)
        for row in range(8):
            s8p_mat[row, :] *= s8p_diag[row]
        y = rf.Network(f=[1],
                       s=s8p_mat,
                       z0=50)
        self.assertTrue(y.is_symmetric())
        self.assertTrue(y.is_symmetric(n=2))
        self.assertFalse(y.is_symmetric(n=4))
        return

    def test_passivity(self):
        # 1-port with complex reflection coefficients across multiple frequencies
        s = np.array([[[0.3 + 0.4j]], [[-0.6 + 0.8j]], [[0.0]]])
        ntwk = rf.Network(f=[1, 2, 3], s=s, z0=50)
        p = ntwk.passivity

        # returns |S11| with shape (nfreqs, 1, 1)
        self.assertEqual(p.shape, (3, 1, 1))
        np.testing.assert_allclose(p.real, [[[0.5]], [[1.0]], [[0.0]]])
        np.testing.assert_allclose(p.imag, 0.0, atol=np.finfo(p.real.dtype).eps)

        # verify helper function directly
        np.testing.assert_allclose(rf.network.passivity(s), p)

        # multi-port calculation and return shape remain unchanged
        s_2port = np.array([[[0.0, 0.5], [0.5, 0.0]]])
        ntwk_2port = rf.Network(f=[1], s=s_2port, z0=50)
        p_2port = ntwk_2port.passivity
        self.assertEqual(p_2port.shape, (1, 2, 2))
        np.testing.assert_allclose(p_2port.real, [[[0.5, 0.0], [0.0, 0.5]]])
        np.testing.assert_allclose(p_2port.imag, 0.0)
        return

    def test_is_passive(self):
        a = rf.Network(f=[1],
                       s=[[0, 0.5, 0.5],
                          [0.5, 0, 0.5],
                          [0.5, 0.5, 0]],
                       z0=50)
        self.assertTrue(a.is_passive(), 'This power divider is passive.')
        b = rf.Network(f=[1],
                       s=[[0, 0],
                          [10, 0]],
                       z0=50)
        self.assertFalse(b.is_passive(), 'A unilateral amplifier is not passive.')

        # matched load (S11 = 0)
        matched = rf.Network(f=[1], s=[[[0.0]]], z0=50)
        self.assertTrue(matched.is_passive(), 'A matched load is passive.')

        # ideal open and short circuits (|S11| = 1)
        open_c = rf.Network(f=[1], s=[[[1.0]]], z0=50)
        short_c = rf.Network(f=[1], s=[[[-1.0]]], z0=50)
        self.assertTrue(open_c.is_passive(), 'An ideal open circuit is passive.')
        self.assertTrue(short_c.is_passive(), 'An ideal short circuit is passive.')

        # one-port with gain (|S11| > 1)
        gain = rf.Network(f=[1], s=[[[1.1]]], z0=50)
        self.assertFalse(gain.is_passive(), 'A one-port with gain is not passive.')

        # multi-frequency one-port
        multi_freq_pass = rf.Network(f=[1, 2, 3], s=[[[0.5]], [[0.9]], [[1.0]]], z0=50)
        self.assertTrue(multi_freq_pass.is_passive(), 'A multi-frequency passive one-port is passive.')
        multi_freq_fail = rf.Network(f=[1, 2, 3], s=[[[0.5]], [[1.2]], [[0.8]]], z0=50)
        self.assertFalse(multi_freq_fail.is_passive(), 'A multi-frequency one-port with violation is not passive.')

        # boundary violation with explicit tolerance
        s_viol = 1.0 + 1e-4
        ntwk_viol = rf.Network(f=[1], s=[[[s_viol]]], z0=50)
        self.assertTrue(ntwk_viol.is_passive(tol=1e-3), 'Boundary violation within tolerance is accepted.')
        self.assertFalse(ntwk_viol.is_passive(tol=1e-5), 'Boundary violation outside tolerance is rejected.')

        # non-finite values and empty frequency arrays
        ntwk_nan = rf.Network(f=[1, 2], s=[[[0.5]], [[np.nan]]], z0=50)
        self.assertFalse(ntwk_nan.is_passive(), 'NaN S-parameters are not passive.')
        ntwk_empty = rf.Network(f=[], s=np.zeros((0, 2, 2), dtype=complex), z0=50)
        self.assertTrue(ntwk_empty.is_passive(), 'Empty network is vacuously passive.')
        return

    def test_is_lossless(self):
        a = rf.Network(f=[1],
                       s=[[0, 0.5, 0.5],
                          [0.5, 0, 0.5],
                          [0.5, 0.5, 0]],
                       z0=50)
        self.assertFalse(a.is_lossless(), 'A resistive power divider is lossy.')
        b = rf.Network(f=[1],
                       s=[[0, -1j/np.sqrt(2), -1j/np.sqrt(2)],
                          [-1j/np.sqrt(2), 1./2, -1./2],
                          [-1j/np.sqrt(2), -1./2, 1./2]],
                       z0=50)
        self.assertTrue(b.is_lossless(), 'This unmatched power divider is lossless.')
        ntwk_nan = rf.Network(f=[1, 2], s=[[[1.0]], [[np.nan]]], z0=50)
        self.assertFalse(ntwk_nan.is_lossless(), 'NaN S-parameters are not lossless.')
        return

    def test_touchstone_noise_uses_configured_unit(self):
        path = os.path.join(self.test_dir, "ntwk_noise.s2p")
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", None):
            baseline = rf.Network(path)
        for default, f_unit, expected in (("MHz", None, "MHz"), ("MHz", "hz", "Hz"), (None, "hz", "Hz")):
            with self.subTest(default=default, f_unit=f_unit), patch.object(rf.constants, "FREQ_UNIT_DEFAULT", default):
                loaded = rf.Network(path, f_unit=f_unit)
                self.assertEqual(loaded.frequency.unit, expected)
                self.assertEqual(loaded.noise_freq.unit, expected)
                np.testing.assert_array_equal(loaded.f, baseline.f)
                np.testing.assert_array_equal(loaded.noise_freq.f, baseline.noise_freq.f)
                np.testing.assert_allclose(loaded.frequency.f_scaled, baseline.f / loaded.frequency.multiplier)
                np.testing.assert_allclose(
                    loaded.noise_freq.f_scaled, baseline.noise_freq.f / loaded.noise_freq.multiplier
                )
                np.testing.assert_allclose(loaded.s, baseline.s)
                np.testing.assert_allclose(loaded.noise, baseline.noise)
                self.assertEqual(rf.constants.FREQ_UNIT_DEFAULT, default)

    def test_noise(self):
        a = self.ntwk_noise

        nf = 10**(0.05)
        self.assertTrue(a.noisy)
        self.assertTrue(abs(a.nfmin[0] - nf) < 1.e-6, 'noise figure does not match original spec')
        self.assertTrue(abs(a.z_opt[0] - 50.) < 1.e-6, 'optimal resistance does not match original spec')
        self.assertTrue(abs(a.rn[0] - 0.1159*50.) < 1.e-6, 'equivalent resistance does not match original spec')
        self.assertTrue(np.all(abs(a.g_opt) < 1.e-6),
                        'calculated optimal reflection coefficient does not match original coefficients')

        b = rf.Network(f=[1, 2],
                       s=[[[0, 1], [1, 0]], [[0, 1], [1, 0]]],
                       z0=50, f_unit="ghz").interpolate(a.frequency)
        with self.assertRaises(ValueError) as context:
            b.n
        with self.assertRaises(ValueError) as context:
            b.f_noise
        self.assertEqual(str(context.exception), 'network does not have noise')

        c = a ** b
        self.assertTrue(a.noisy)
        self.assertTrue(abs(c.nfmin[0] - nf) < 1.e-6, 'noise figure does not match original spec')
        self.assertTrue(abs(c.z_opt[0] - 50.) < 1.e-6, 'optimal resistance does not match original spec')
        self.assertTrue(abs(c.rn[0] - 0.1159*50.) < 1.e-6, 'equivalent resistance does not match original spec')

        d = b ** a
        self.assertTrue(d.noisy)
        self.assertTrue(abs(d.nfmin[0] - nf) < 1.e-6, 'noise figure does not match original spec')
        self.assertTrue(abs(d.z_opt[0] - 50.) < 1.e-6, 'optimal resistance does not match original spec')
        self.assertTrue(abs(d.rn[0] - 0.1159*50.) < 1.e-6, 'equivalent resistance does not match original spec')

        e = a ** a
        self.assertTrue(abs(e.nfmin[0] - (nf + (nf-1)/(10**2))) < 1.e-6, 'noise figure does not match Friis formula')

        self.assertTrue(a.noisy)
        self.assertTrue(abs(a.nfmin[0] - nf) < 1.e-6, 'noise figure was altered')
        self.assertTrue(abs(a.z_opt[0] - 50.) < 1.e-6, 'optimal resistance was altered')
        self.assertTrue(abs(a.rn[0] - 0.1159*50.) < 1.e-6, 'equivalent resistance was altered')

        tem = DistributedCircuit(z0_port = 50)
        inductor = tem.inductor(1e-9).interpolate(a.frequency)

        f = inductor ** a
        expected_zopt = 50 - 2j*np.pi*1e+9*1e-9
        self.assertTrue(abs(f.z_opt[0] - expected_zopt) < 1.e-6, 'optimal resistance was not 50 ohms - inductor')


        return

    def test_noise_getitem_index(self):
        # the noise frequencies are independent of the s-parameter ones
        ntwk = rf.Network(frequency=Frequency(1, 3, 5, 'GHz'), s=np.full((5, 2, 2), 0.1), z0=50)
        ntwk.set_noise_a(Frequency(1, 3, 3, 'GHz'), nfmin_db=[1, 1.5, 2], gamma_opt=0.1, rn=10)

        for key in (slice(3, 5), slice(0, 2), slice(None, None, 2)):
            sub = ntwk[key]
            self.assertTrue(sub.noisy)
            np.testing.assert_allclose(sub.nfmin_db, ntwk.nfmin_db[key])
            np.testing.assert_allclose(sub.rn, ntwk.rn[key])

        # same result as slicing with a string
        np.testing.assert_allclose(ntwk[3:5].nfmin_db, ntwk['2.5-3GHz'].nfmin_db)

    def test_noise_frequency_dependent_z0(self):
        freq = Frequency(1, 3, 3, 'GHz')
        ntwk = rf.Network(frequency=freq, s=np.full((3, 2, 2), 0.1), z0=[50, 60 + 5j, 70 - 10j])
        gamma_opt = 0.3 + 0.2j

        # the noise frequencies can differ from the s-parameter ones
        for noise_freq, s_def in ((freq, 'power'), (Frequency(1, 3, 5, 'GHz'), 'pseudo')):
            ntwk.s_def = s_def
            ntwk.set_noise_a(noise_freq, nfmin_db=1, gamma_opt=gamma_opt, rn=12)
            np.testing.assert_allclose(ntwk.g_opt, gamma_opt)
            np.testing.assert_allclose(ntwk.nfdb_gs(gamma_opt), 1)
            np.testing.assert_allclose(ntwk.nfdb_gs(np.array([gamma_opt, 0]))[0], 1)

            # every point of the circle has the requested noise figure
            for i, gammas in enumerate(ntwk.nf_circle(nf=2, npoints=6).T):
                np.testing.assert_allclose(ntwk.nfdb_gs(gammas)[:, i], 2)

    def test_noise_dc_extrapolation(self):
        ntwk = self.ntwk_noise
        ntwk = ntwk["0-1.5GHz"] # using only the first samples, as ntwk_noise has duplicate x value
        s11 = ntwk.s11
        s11_dc = s11.extrapolate_to_dc(kind='cubic')

    def test_dc_extrapolation_dc_sparam(self):
        zeros = np.zeros((self.ntwk1.nports, self.ntwk1.nports))
        net_dc = self.ntwk1.extrapolate_to_dc(dc_sparam=zeros)
        net_dc = self.ntwk1.extrapolate_to_dc(dc_sparam=zeros.tolist())

    @pytest.mark.skipif("matplotlib" not in sys.modules, reason="Requires matplotlib in sys.modules.")
    def test_noise_deembed(self):


        f1_ =[75.5, 75.5]
        f2_=[75.5, 75.6]
        npt_ = [1,2]  # single freq and multifreq
        for f1,f2,npt in zip (f1_,f2_,npt_) :
          freq=rf.Frequency(f1,f2,npt,'ghz')
          ntwk4_n = rf.Network(os.path.join(self.test_dir,'ntwk4_n.s2p'), f_unit='GHz').interpolate(freq)
          ntwk4 = rf.Network(os.path.join(self.test_dir,'ntwk4.s2p'),f_unit='GHz').interpolate(freq)
          thru = rf.Network(os.path.join(self.test_dir,'thru.s2p'),f_unit='GHz').interpolate(freq)

          ntwk4_thru = ntwk4 ** thru
          ntwk4_thru.name ='ntwk4_thru'
          retrieve_thru =  ntwk4.inv ** ntwk4_thru
          retrieve_thru.name ='retrieve_thru'
          self.assertEqual(retrieve_thru, thru)
          self.assertTrue(ntwk4_thru.noisy)
          self.assertTrue(retrieve_thru.noisy)
          self.assertTrue((abs(thru.nfmin - retrieve_thru.nfmin)        < 1.e-6).all(),
                          'nf not retrieved by noise deembed')
          self.assertTrue((abs(thru.rn    - retrieve_thru.rn)           < 1.e-6).all(),
                          'rn not retrieved by noise deembed')
          self.assertTrue((abs(thru.z_opt - retrieve_thru.z_opt)        < 1.e-6).all(),
                          'noise figure does not match original spec')

          ntwk4_n_thru = ntwk4_n ** thru
          ntwk4_n_thru.name ='ntwk4_n_thru'
          retrieve_n_thru =  ntwk4_n.inv ** ntwk4_n_thru
          retrieve_n_thru.name ='retrieve_n_thru'
          self.assertTrue(ntwk4_n_thru.noisy)
          self.assertEqual(retrieve_n_thru, thru)
          self.assertTrue(ntwk4_n_thru.noisy)
          self.assertTrue(retrieve_n_thru.noisy)
          self.assertTrue((abs(thru.nfmin - retrieve_n_thru.nfmin) < 1.e-6).all(),
                          'nf not retrieved by noise deembed')
          self.assertTrue((abs(thru.rn    - retrieve_n_thru.rn)    < 1.e-6).all(),
                          'rn not retrieved by noise deembed')
          self.assertTrue((abs(thru.z_opt - retrieve_n_thru.z_opt) < 1.e-6).all(),
                          'noise figure does not match original spec')

          tuner, x,y,g = tuner_constellation()
          newnetw = thru.copy()
          nfmin_set=4.5
          gamma_opt_set=complex(.7,-0.2)
          rn_set=1
          newnetw.set_noise_a(thru.noise_freq, nfmin_db=nfmin_set, gamma_opt=gamma_opt_set, rn=rn_set )
          z = newnetw.nfdb_gs(g)[:,0]
          freq = thru.noise_freq.f[0]

          if "matplotlib" in sys.modules:
            gamma_opt_rb, nfmin_rb = plot_contour(freq,x,y,z, min0max1=0, graph=False)
            self.assertTrue(abs(nfmin_set - nfmin_rb) < 1.e-2, 'nf not retrieved by noise deembed')
            self.assertTrue(abs(gamma_opt_rb.s[0,0,0] - gamma_opt_set) < 1.e-1, 'nf not retrieved by noise deembed')

    def test_connect_deembed_noise(self):
        freq = rf.Frequency(1, 3, 3, unit='GHz')
        rng = np.random.default_rng(3)

        def noisy_network(z0):
            shape = (len(freq), 2, 2)
            s = 0.3 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
            ntwk = rf.Network(frequency=freq, s=s, z0=z0)
            ntwk.set_noise_a(freq, nfmin_db=np.array([0.5, 0.7, 0.9]),
                             gamma_opt=np.array([0.2, 0.1 + 0.1j, 0.3]), rn=np.array([5., 6., 7.]))
            return ntwk

        def inverse(ntwk):
            # invert with pseudo waves, which cascade for complex port impedances
            out = ntwk.copy()
            out.renormalize(out.z0, 'pseudo')
            out = out.inv
            out.renormalize(out.z0, 'power')
            return out

        def deembedded_noise(fixture, measured):
            # ABCD noise correlation matrix: C_dut = A^-1 (C_measured - C_fixture) A^-H
            a_inv = np.linalg.inv(fixture.a)
            return a_inv @ (measured.noise - fixture.noise) @ np.conj(a_inv.transpose(0, 2, 1))

        for z0 in ((30 + 20j, 60 - 10j), (50, 50)):
            fixture, dut = noisy_network(z0), noisy_network(z0)
            measured = fixture ** dut
            expected = deembedded_noise(fixture, measured)
            with self.subTest(z0=z0):
                result = inverse(fixture) ** measured
                np.testing.assert_allclose(result.noise, expected, rtol=1e-9)
            with self.subTest(z0=z0, frequency_subset=True):
                with self.assertWarns(UserWarning):
                    result = inverse(fixture) ** measured[0:2]
                np.testing.assert_allclose(result.noise[:2], expected[:2], rtol=1e-9)

    def test_interpolate_at_single_noise_frequency(self):
        frequency = rf.Frequency.from_f([75, 76], unit="GHz")
        s = np.tile([[[0.1, 0.02], [0.75, 0.1j]]], (2, 1, 1))
        network = rf.Network(frequency=frequency, s=s, z0=50)
        network.set_noise_a(rf.Frequency.from_f([76000], unit="MHz"), 3.3, 0.2 + 0.2j, 250)

        result = network.interpolate(rf.Frequency.from_f([76], unit="GHz"))

        np.testing.assert_array_equal(result.noise, network.noise)
        np.testing.assert_allclose(result.nfmin_db, [3.3])
        self.assertFalse(np.shares_memory(result.noise, network.noise))

    def test_interpolate_beyond_noise_frequencies(self):
        ntwk = rf.Network(frequency=rf.Frequency(1, 6, 6, 'GHz'), s=np.full((6, 2, 2), 0.1))
        ntwk.set_noise_a(rf.Frequency(2, 5, 4, 'GHz'), nfmin_db=np.array([1, 2, 3, 4]), gamma_opt=0.3, rn=10)

        for result in (ntwk['1-6GHz'], ntwk.interpolate(11)):
            # the noise data is kept, Network.n fills the frequencies it does not cover
            np.testing.assert_allclose(result.noise_freq.f, ntwk.noise_freq.f)
            np.testing.assert_allclose(result.noise, ntwk.noise)
            np.testing.assert_array_equal(np.isnan(result.n[:, 0, 0]), (result.f < 2e9) | (result.f > 5e9))

        # as for noise covering all frequencies, a zero noise sample is added at DC
        result = ntwk.extrapolate_to_dc()
        np.testing.assert_allclose(result.noise_freq.f, [0, 2e9, 3e9, 4e9, 5e9])
        np.testing.assert_allclose(result.noise[1:], ntwk.noise)

        # the caller can still ask for the noise data to be extrapolated
        result = ntwk.interpolate(11, fill_value='extrapolate')
        np.testing.assert_allclose(result.noise_freq.f, result.f)
        self.assertFalse(np.isnan(result.noise).any())

        # resample() is the in-place variant
        ntwk.resample(11)
        np.testing.assert_allclose(ntwk.noise_freq.f, [2e9, 3e9, 4e9, 5e9])

    def test_noise_interpolation(self):

        # Get a handle for the test network. Note that the s-parameter frequency range is beyond that of the NF data
        ntwk = rf.Network(os.path.join(self.test_dir,'ntwk_noise_interp.s2p'))

        # Pulling out the noise data should interpolate and fill extrapolated values with the default np.nan
        self.assertIn(True, np.isnan(ntwk.copy().n))

        # Check that a particular fill value is NOT in the noise data
        fill_val = 12345 + 1j * 67890
        new_ntwk = ntwk.copy()
        self.assertNotIn(fill_val, new_ntwk.n)

        # Change the interpolation fill value and check if it filled in properly
        new_ntwk = ntwk.copy()
        new_ntwk.noise_fill_value = fill_val
        self.assertIn(fill_val, new_ntwk.n)

    def test_spar_interpolation(self):

        # Create new frequency vectors beyond the original limits of ntwk1
        new_freqs_low = rf.Frequency.from_f(self.ntwk1.f / 2, unit="Hz")
        new_freqs_high = rf.Frequency.from_f(self.ntwk1.f * 2, unit="Hz")

        # Test that no kwargs results in ValueErrors
        for new_f in (new_freqs_low, new_freqs_high):
            new_ntwk = self.ntwk1.copy()
            with self.assertRaises(ValueError) as context:
                new_ntwk.resample(new_f)

        # Test that kwargs can let the resampling work
        for new_f in (new_freqs_low, new_freqs_high):
            new_ntwk = self.ntwk1.copy()
            new_ntwk.resample(new_f, bounds_error=False)
            self.assertIn(True, np.isnan(new_ntwk.s))

    def test_se2gmm2se(self):
        # Test that se2gmm followed by gmm2se gives back the original network
        for z0 in [None, 45, 75]:
            ntwk4 = rf.Network(os.path.join(self.test_dir, 'cst_example_4ports.s4p'))

            if z0 is not None:
                ntwk4.z0 = z0

            ntwk4t = ntwk4.copy()
            self.assertTrue(np.all(ntwk4t.port_modes == "S"))
            ntwk4t.se2gmm(p=2)
            self.assertTrue(np.all(ntwk4t.port_modes == ["D", "D", "C", "C"]))
            ntwk4t.gmm2se(p=2)
            self.assertTrue(np.all(ntwk4t.port_modes == "S"))

            self.assertTrue(np.allclose(ntwk4.s, ntwk4t.s))
            self.assertTrue(np.allclose(ntwk4.z0, ntwk4t.z0))

    def test_se2gmm2se_pair_z0(self):
        # Regression test for #1513: the default gmm2se z0 keeps the ports of a pair adjacent
        freq = rf.Frequency(1, 2, 2, unit='GHz')
        z0 = np.array([42., 42., 63., 63.])

        # a matched network with unequal pairs must stay matched
        n = rf.Network(frequency=freq, s=np.zeros((2, 4, 4), dtype=complex), z0=z0)
        n.se2gmm(p=2)
        self.assertTrue(np.allclose(n.z0, [[84, 126, 21, 31.5]] * 2))
        n.gmm2se(p=2)
        self.assertTrue(np.allclose(n.z0, [[42, 42, 63, 63]] * 2))
        self.assertTrue(np.allclose(np.diagonal(n.s, axis1=1, axis2=2), 0, atol=1e-12))

        # a port which stays single ended keeps its z0
        z0_5 = np.array([42., 42., 63., 63., 50.])
        n = rf.Network(frequency=freq, s=np.zeros((2, 5, 5), dtype=complex), z0=z0_5)
        n.se2gmm(p=2)
        n.gmm2se(p=2)
        self.assertTrue(np.allclose(n.z0, [z0_5] * 2))
        self.assertTrue(np.allclose(np.diagonal(n.s, axis1=1, axis2=2), 0, atol=1e-12))

        # a random network with unequal pairs is restored
        s = self.rng.uniform(-1, 1, (2, 4, 4)) + 1j * self.rng.uniform(-1, 1, (2, 4, 4))
        n = rf.Network(frequency=freq, s=s, z0=z0)
        n.se2gmm(p=2)
        n.gmm2se(p=2)
        self.assertTrue(np.allclose(n.z0, [z0] * 2))
        self.assertTrue(np.allclose(n.s, s))

    def test_se2gmm2se_port_names(self):
        """The mixed mode ports are named after the pair they are made of.

        The single ended names do not describe the mixed mode ports, so se2gmm
        renames them, keeping them unique, and gmm2se restores the original ones.
        """
        freq = rf.Frequency(1, 1, 1, unit='GHz')

        def ntwk(nports, port_names):
            n = rf.Network(frequency=freq, s=self.rng.random((1, nports, nports)))
            n.port_names = port_names
            return n

        # 2 differential pairs
        n = ntwk(4, ['in_p', 'in_n', 'out_p', 'out_n'])
        n.se2gmm(p=2)
        self.assertEqual(n.port_names, ['d(in_p,in_n)', 'd(out_p,out_n)',
                                        'c(in_p,in_n)', 'c(out_p,out_n)'])
        n['d(in_p,in_n)', 'c(out_p,out_n)']  # names stay unique and usable
        n.gmm2se(p=2)
        self.assertEqual(n.port_names, ['in_p', 'in_n', 'out_p', 'out_n'])

        # ports which stay single ended keep their name
        n = ntwk(5, ['a_p', 'a_n', 'b_p', 'b_n', 'gnd'])
        n.se2gmm(p=2)
        self.assertEqual(n.port_names, ['d(a_p,a_n)', 'd(b_p,b_n)',
                                        'c(a_p,a_n)', 'c(b_p,b_n)', 'gnd'])
        n.gmm2se(p=2)
        self.assertEqual(n.port_names, ['a_p', 'a_n', 'b_p', 'b_n', 'gnd'])

        # a network without names stays without names
        n = rf.Network(frequency=freq, s=self.rng.random((1, 4, 4)))
        n.se2gmm(p=2)
        self.assertIsNone(n.port_names)

        # names which cannot be restored are dropped instead of being wrong
        n = ntwk(4, ['a,b', 'c', 'd', 'e'])
        n.se2gmm(p=2)
        n.gmm2se(p=2)
        self.assertIsNone(n.port_names)

    def test_se2gmm(self):
        # Test mixed mode conversion of two parallel thrus
        se = np.zeros((1,4,4), dtype=complex)
        se[:,2,0] = 1
        se[:,0,2] = 1
        se[:,3,1] = 1
        se[:,1,3] = 1
        net = rf.Network(s=se, f=[1], z0=50)
        gmm = np.zeros((1,4,4), dtype=complex)
        gmm[:,0,1] = 1
        gmm[:,1,0] = 1
        gmm[:,2,3] = 1
        gmm[:,3,2] = 1
        net.se2gmm(p=2)
        self.assertTrue(np.allclose(net.z0, np.array([[100,100,25,25]])))
        self.assertTrue(np.allclose(net.s, gmm))

    def test_se2gmm_3port(self):
        # Test mixed mode conversion of ideal balun
        se = np.zeros((1,3,3), dtype=complex)
        se[:,2,0] =  1/2**0.5
        se[:,0,2] =  1/2**0.5
        se[:,2,1] = -1/2**0.5
        se[:,1,2] = -1/2**0.5
        net = rf.Network(s=se, f=[1], z0=50)
        gmm = np.zeros((1,3,3), dtype=complex)
        gmm[:,0,2] = 1
        gmm[:,2,0] = 1
        self.assertTrue(np.all(net.port_modes == "S"))
        net.se2gmm(p=1)
        self.assertTrue(np.all(net.port_modes == ["D", "C", "S"]))
        self.assertTrue(np.allclose(net.z0, np.array([[100,25,50]])))
        self.assertTrue(np.allclose(net.s, gmm))

    def test_se2gmm_renorm(self):
        # Test that se2gmm renormalization is compatible with network renormalization
        freq = rf.Frequency(1, 1, 1, unit='GHz')
        # Single-ended ports
        for s_def in S_DEFINITIONS:
            for ports in range(2, 10):
                # Number of differential pairs to convert
                for p in range(0, ports//2 + 1):
                    # Create a random network, z0=50
                    s_random = self.rng.uniform(-1, 1, (1, ports, ports)) +\
                                1j * self.rng.uniform(-1, 1, (1, ports, ports))
                    net = rf.Network(s=s_random, frequency=freq, z0=50)
                    net_original = net.copy()
                    net_renorm = net.copy()

                    # Random z0 for mixed mode ports
                    z0 = self.rng.uniform(1, 100, 2*p) +\
                            1j * self.rng.uniform(-100, 100, 2*p)

                    # Convert net to mixed mode with random z0
                    net.se2gmm(p=p, z0_mm=z0, s_def=s_def)

                    # Convert net_renorm to mixed mode with different z0
                    z0_mm = np.zeros(2*p, dtype=complex)
                    z0_mm[:p] = 100
                    z0_mm[p:] = 25
                    net_renorm.se2gmm(p=p, z0_mm=z0_mm, s_def=s_def)

                    if p > 0:
                        # S-parameters should be different
                        self.assertFalse(np.allclose(net.s, net_renorm.s))
                    else:
                        # Same if no differential ports
                        self.assertTrue(np.allclose(net.s, net_renorm.s))

                    # Renormalize net_renorm to the random z0
                    # net and net_renorm should match after this
                    # Single-ended ports stay 50 ohms
                    full_z0 = 50 * np.ones(ports, dtype=complex)
                    full_z0[:2*p] = z0
                    net_renorm.renormalize(z_new=full_z0, s_def=s_def)

                    # Nets should match now
                    self.assertTrue(np.allclose(net.z0, net_renorm.z0))
                    self.assertTrue(np.allclose(net.s, net_renorm.s))

                    # Test that we get the original network back
                    net.gmm2se(p=p, z0_se=50, s_def=s_def)
                    self.assertTrue(np.allclose(net.z0, net_original.z0))
                    self.assertTrue(np.allclose(net.s, net_original.s))


    def test_s_active(self):
        """
        Test the active s-parameters of a 2-ports network
        """
        s_ref = self.ntwk1.s
        # s_act should be equal to s11 if a = [1,0]
        np.testing.assert_array_almost_equal(s2s_active(s_ref, [1, 0])[:,0], s_ref[:,0,0])
        # s_act should be equal to s22 if a = [0,1]
        np.testing.assert_array_almost_equal(s2s_active(s_ref, [0, 1])[:,1], s_ref[:,1,1])
        # s_act should be equal to s11 if a = [1,0]
        np.testing.assert_array_almost_equal(self.ntwk1.s_active([1, 0])[:,0], s_ref[:,0,0])
        # s_act should be equal to s22 if a = [0,1]
        np.testing.assert_array_almost_equal(self.ntwk1.s_active([0, 1])[:,1], s_ref[:,1,1])

    def test_z_y_active_complex_z0(self):
        """
        Compare the active Z and Y-parameters with V/I of a network where
        each port is driven by a voltage source behind its port impedance.
        """
        rng = np.random.default_rng(1576)
        nf, n = 4, 3
        def rand(*shape):
            return rng.random(shape) + 1j * (rng.random(shape) - 0.5)

        z = 100 * (rand(nf, n, n) + n * np.eye(n))
        z0 = 100 * rand(nf, n) + 10
        a = rand(n)
        # open circuit voltage of each source for an incident wave a
        sources = {
            'power': 2 * np.sqrt(z0.real) * a,
            'pseudo': 2 * np.abs(z0) / np.sqrt(z0.real) * a,
            'traveling': 2 * np.sqrt(z0) * a,
        }
        for s_def, v_source in sources.items():
            i = np.linalg.solve(z + z0[:, :, None] * np.eye(n), v_source[..., None])
            v = (z @ i)[..., 0]
            i = i[..., 0]
            ntwk = rf.Network(frequency=rf.Frequency(1, 2, nf, 'GHz'), z0=z0, s_def=s_def,
                              s=rf.network.z2s(z, z0, s_def=s_def))
            np.testing.assert_allclose(ntwk.z_active(a), v / i, rtol=1e-12)
            np.testing.assert_allclose(ntwk.y_active(a), i / v, rtol=1e-12)
            np.testing.assert_allclose(rf.network.s2z_active(ntwk.s, z0, a, s_def=s_def), v / i, rtol=1e-12)
            np.testing.assert_allclose(rf.network.s2y_active(ntwk.s, z0, a, s_def=s_def), i / v, rtol=1e-12)

        for func in (rf.network.s2z_active, rf.network.s2y_active):
            with self.assertRaises(ValueError):
                func(ntwk.s, z0, a, s_def='unknown')

    def test_y_active_integer_z0(self):
        s = np.array([[[0.5 + 0j]]])
        for s_def in ['power', 'pseudo', 'traveling']:
            np.testing.assert_allclose(rf.network.s2y_active(s, 50, [1], s_def=s_def), 1 / 150)

    def test_vswr_active(self):
        """
        Test the active vswr-parameters of a 2-ports network
        """
        s_ref = self.ntwk1.s
        vswr_ref = self.ntwk1.s_vswr
        # vswr_act should be equal to vswr11 if a = [1,0]
        np.testing.assert_array_almost_equal(s2vswr_active(s_ref, [1, 0])[:,0], vswr_ref[:,0,0])
        # vswr_act should be equal to vswr22 if a = [0,1]
        np.testing.assert_array_almost_equal(s2vswr_active(s_ref, [0, 1])[:,1], vswr_ref[:,1,1])
        # vswr_act should be equal to vswr11 if a = [1,0]
        np.testing.assert_array_almost_equal(self.ntwk1.vswr_active([1, 0])[:,0], vswr_ref[:,0,0])
        # vswr_act should be equal to vswr22 if a = [0,1]
        np.testing.assert_array_almost_equal(self.ntwk1.vswr_active([0, 1])[:,1], vswr_ref[:,1,1])

    def test_twport_to_nport(self):
        fpoints = 2
        nports = 4
        s = np.ones((fpoints, 2, 2), dtype=complex)
        f = rf.Frequency(1, 10, fpoints, unit='GHz')
        twoport = rf.Network(s=s, frequency=f)
        nport = twoport_to_nport(twoport, 0, 1, nports)
        zeros = np.zeros(fpoints, dtype=complex)
        for i in range(nports):
            for j in range(nports):
                if i in [0, 1] and j in [0, 1]:
                    np.testing.assert_array_almost_equal(nport.s[:,i,j], twoport.s[:,i,j])
                else:
                    np.testing.assert_array_almost_equal(nport.s[:,i,j], zeros)


    def test_generate_subnetworks_nportsbelow10(self):
        """
        Testing generation of one-port subnetworks for ports below 10
        """
        ntwk = rf.Network(os.path.join(self.test_dir,'ntwk.s32p'))
        np.testing.assert_array_almost_equal(
            ntwk.s[:,4,5],
            ntwk.s5_6.s[:,0,0]
        )

    def test_generate_subnetworks_nportsabove10(self):
        """
        Testing generation of one-port subnetworks for ports above 10
        """
        ntwk = rf.Network(os.path.join(self.test_dir,'ntwk.s32p'))
        np.testing.assert_array_almost_equal(
            ntwk.s[:,1,15],
            ntwk.s2_16.s[:,0,0]
        )


    def test_generate_subnetwork_nounderscore(self):
        """
        Testing no underscore alias of one-port subnetworks for ports below 10.
        This is for backward compatibility with old code.
        """
        ntwk = rf.Network(os.path.join(self.test_dir,'ntwk.s32p'))

        np.testing.assert_array_almost_equal(
            ntwk.s[:, 8, 8],
            ntwk.s99.s[:,0,0]
        )


    def test_generate_subnetworks_invalid_port(self):
        """
        The s{m}_{n} indices are one-based, an out of range index is not an
        attribute. 0 used to wrap around to the last port.
        """
        ntwk = rf.Network(os.path.join(self.test_dir,'ntwk.s32p'))

        for name in ['s0_1', 's1_0', 's0_0', 's00', 's01', 's10',
                     's33_1', 's1_33', 's99_99']:
            with self.assertRaises(AttributeError):
                getattr(ntwk, name)
            self.assertFalse(hasattr(ntwk, name))

        # a two port has no third port, whichever way it is spelled
        two_port = rf.Network(frequency=rf.Frequency(1, 3, 5, unit='GHz'),
                              z0=50, s=self.rng.random((5, 2, 2)))
        with self.assertRaises(AttributeError):
            two_port.s31
        with self.assertRaises(AttributeError):
            two_port.s3_1

    def test_generate_subnetworks_allports(self):
        """
        Testing generation of all one-port subnetworks in case of edge problems.
        """
        ntwk = rf.Network(os.path.join(self.test_dir,'ntwk.s32p'))
        for m in range(ntwk.nports):
            for n in range(ntwk.nports):
                np.testing.assert_array_almost_equal(
                    ntwk.s[:,m,n],
                    getattr(ntwk, f's{m+1}_{n+1}').s[:,0,0]
                )


    def test_subnetwork(self):
        """ Test subnetwork creation and recombination """
        tee = rf.data.tee # 3 port Network

        # modify the z0 to dummy values just to check it works for any z0
        tee.z0 =self.rng.random(3) + 1j*self.rng.random(3)

        # Using rf.subnetwork()
        # 2 port Networks as if one measures the tee with a 2 ports VNA
        tee12 = subnetwork(tee, [0, 1])  # 2 port Network from ports 1 & 2, port 3 matched
        tee23 = subnetwork(tee, [1, 2])  # 2 port Network from ports 2 & 3, port 1 matched
        tee13 = subnetwork(tee, [0, 2])  # 2 port Network from ports 1 & 3, port 2 matched
        # recreate the original 3 ports Network from the thee 2-port sub-Networks
        ntw_list = [tee12, tee23, tee13]
        tee2 = n_twoports_2_nport(ntw_list, nports=3)
        self.assertTrue(tee2 == tee)

        # Same from the subnetwork() method.
        tee12 = tee.subnetwork([0, 1])
        tee23 = tee.subnetwork([1, 2])
        tee13 = tee.subnetwork([0, 2])
        ntw_list = [tee12, tee23, tee13]
        tee2 = n_twoports_2_nport(ntw_list, nports=3)
        self.assertTrue(tee2 == tee)

    def test_n_twoports_2_nport_large_network(self):
        """
        Test that n_twoports_2_nport() can combine large networks with > 10 ports (Issue #1217)
        Import an .s32p, split it into 2 port networks, then recombine
        """
        ntwk = rf.Network(os.path.join(self.test_dir,'ntwk.s32p'))

        subnetwork_ports = list(itertools.combinations(list(range(ntwk.nports)), 2))
        subnetworks = []

        for pair in subnetwork_ports:
            subnetworks.append(ntwk.subnetwork(pair))
            subnetworks[-1].name = f"p{pair[0]+1}_{pair[1]+1}"

        combined_ntwk = n_twoports_2_nport(subnetworks, ntwk.nports, port_sep="_")

        self.assertTrue(np.allclose(ntwk.s, combined_ntwk.s))
        self.assertTrue(np.allclose(ntwk.z0, combined_ntwk.z0))

    def test_subnetwork_mixed_modes(self):
        network = rf.Network(f=[1e9], s=np.zeros((1, 6, 6)), z0=50)
        sub = network.subnetwork([0, 1, 4, 5])
        sub.se2gmm(p=2)
        np.testing.assert_array_equal(sub.port_modes, ['D', 'D', 'C', 'C'])

    def test_subnetwork_port_names(self):
        """ Test that subnetwork keeps port_names property. Issue #429 """
        self.ntwk1.port_names = ['A', 'B']
        extract_ports = ['A']  # list of port names to extract
        extract_ports_idx = [self.ntwk1.port_names.index(p) for p in extract_ports]  # get port indices
        sub_nwk1 = self.ntwk1.subnetwork(extract_ports_idx)
        self.assertEqual(sub_nwk1.port_names, extract_ports)

        tee = rf.data.tee
        tee.port_names = ['A', 'B', 'C']
        extract_ports = ['A', 'C']
        extract_ports_idx = [tee.port_names.index(p) for p in extract_ports]
        sub_nwk = tee.subnetwork(extract_ports_idx)
        self.assertEqual(sub_nwk.port_names, extract_ports)

    def test_invalid_freq(self):

        dat = np.arange(5)
        dat[4] = 3

        with self.assertWarns(InvalidFrequencyWarning):
            freq = rf.Frequency.from_f(dat, unit='Hz')

        s = np.tile(dat,4).reshape(2,2,-1).T

        with self.assertWarns(InvalidFrequencyWarning):
            net = rf.Network(s=s, frequency=freq, z0=dat)

        net.drop_non_monotonic_increasing()

        self.assertTrue(np.allclose(net.f, freq.f[:4]))
        self.assertTrue(np.allclose(net.s, s[:4]))
        self.assertFalse(np.allclose(net.s.shape, s.shape))

    def test_stability(self):
        net = rf.Network(f=[1], s=[[0, 1],[0, 0]], z0=50)
        self.assertTrue(net.stability == [np.inf])

        net = rf.Network(f=[1], s=[[0, 1],[1, 0]], z0=50)
        self.assertTrue(net.stability == [1])

        net = rf.Network(f=[1], s=np.eye(3), z0=50)
        with pytest.raises(ValueError):
            net.stability

    def test_equality(self):
        s = self.rng.standard_normal((10, 2, 2))
        f1 = np.arange(10)
        f2 = np.arange(10)
        n1 = rf.Network(s=s,f=f1)
        n2 = rf.Network(s=s,f=f2)
        self.assertTrue(n1 == n2)

        f2 = np.arange(11)
        n2 = rf.Network(s=s,f=f2)
        self.assertFalse(n1 == n2)

        f2 = np.arange(10)
        n2 = rf.Network(s=s,f=f2)
        n2.s_def = 'pseudo'
        self.assertTrue(n1 == n2)

        n2.z0 = n2.z0 +np.array([0+0.00001j])
        self.assertTrue(n1 == n2)

        n2.z0 = n2.z0 +np.array([1+0j])
        self.assertFalse(n1 == n2)

        f2 = 10 * f1
        n2 = rf.Network(s=s,f=f2)
        self.assertFalse(n1 == n2)

    def test_stability_circle(self):
        # Check whether the load stability circle agrees with that calculated with ADS
        load_stability_circle_ads = np.loadtxt(os.path.join(self.test_dir, 'load_stability_circle_ads.csv'),
                                                encoding='utf-8', delimiter=',')

        assert np.allclose(
            complex_2_magnitude(self.fet['30GHz'].stability_circle(target_port=1, npoints=6)[:,0]),
            load_stability_circle_ads[:,0]
        )

        assert np.allclose(
            complex_2_degree(self.fet['30GHz'].stability_circle(target_port=1, npoints=6)[:,0]),
            load_stability_circle_ads[:,1]
        )

        # Check whether the source stability circle agrees with that calculated with ADS
        source_stability_circle_ads = np.loadtxt(os.path.join(self.test_dir, 'source_stability_circle_ads.csv'),
                                                  encoding='utf-8', delimiter=',')

        assert np.allclose(
            complex_2_magnitude(self.fet['30GHz'].stability_circle(target_port=0, npoints=6)[:,0]),
            source_stability_circle_ads[:,0]
        )

        assert np.allclose(
            complex_2_degree(self.fet['30GHz'].stability_circle(target_port=0, npoints=6)[:,0]),
            source_stability_circle_ads[:,1]
        )

        # Check whether an error is raised when the network is not 2 port.
        net = rf.Network(f=[1], s=np.eye(3), z0=50)
        with pytest.raises(ValueError):
            net.stability_circle(target_port=1)

        # Check whether an error is raised when the number of points is not positive.
        with pytest.raises(ValueError):
            net.stability_circle(target_port=1, npoints=0)

        # Check whether an error is raised when an incorrect target_port is specified.
        with pytest.raises(ValueError):
            net.stability_circle(target_port='foobar')

    def test_gain_circle(self):
        # Check whether the load stability circle agrees with that calculated with ADS
        load_gain_circle_ads = np.loadtxt(os.path.join(self.test_dir, 'load_gain_circle_ads.csv'), encoding='utf-8',
                                           delimiter=',')

        assert np.allclose(
            complex_2_magnitude(self.fet['30GHz'].gain_circle(target_port=1, gain=1.0, npoints=6)[:,0]),
            load_gain_circle_ads[:,0],
        )

        assert np.allclose(
            complex_2_degree(self.fet['30GHz'].gain_circle(target_port=1, gain=1.0, npoints=6)[:,0]),
            load_gain_circle_ads[:,1],
        )

        # Check whether the source stability circle agrees with that calculated with ADS
        source_gain_circle_ads = np.loadtxt(os.path.join(self.test_dir, 'source_gain_circle_ads.csv'),
                                             encoding='utf-8', delimiter=',')


        assert np.allclose(
            complex_2_magnitude(self.fet['30GHz'].gain_circle(target_port=0, gain=1.0, npoints=6)[:,0]),
            source_gain_circle_ads[:,0],
        )

        assert np.allclose(
            complex_2_degree(self.fet['30GHz'].gain_circle(target_port=0, gain=1.0, npoints=6)[:,0]),
            source_gain_circle_ads[:,1],
        )

        # Check whether an error is raised when the network is not 2 port.
        net = rf.Network(f=[1], s=np.eye(3), z0=50)
        with pytest.raises(ValueError):
            net.gain_circle(target_port=1, gain=2.0)

        # Check whether an error is raised when the number of points is not positive.
        with pytest.raises(ValueError):
            net.gain_circle(target_port=1, gain=2.0, npoints=0)

        # Check whether an error is raised when an incorrect target_port is specified.
        with pytest.raises(ValueError):
            net.gain_circle(target_port='foobar', gain=2.0)

        # Check whether the specified gain is too large.
        with pytest.raises(RuntimeWarning):
            self.fet['30GHz'].gain_circle(target_port=1, gain=100)

    def test_nf_circle(self):
        # Check whether the noise figure circle agrees with that calculated with Microwave Office
        nf_circle_mwo = np.loadtxt(os.path.join(self.test_dir, 'nf_circle_mwo.csv'), encoding='utf-8',
                                           delimiter=',')

        assert np.allclose(
            self.ntwk_noise["1GHz"].nf_circle(nf=1.0, npoints=6).flatten().real,
            nf_circle_mwo[:6,0],
        )
        assert np.allclose(
            self.ntwk_noise["1GHz"].nf_circle(nf=1.0, npoints=6).flatten().imag,
            nf_circle_mwo[:6,1],
        )

        assert np.allclose(
            self.ntwk_noise["2GHz"].nf_circle(nf=2.0, npoints=6).flatten().real,
            nf_circle_mwo[6:12,0],
        )
        assert np.allclose(
            self.ntwk_noise["2GHz"].nf_circle(nf=2.0, npoints=6).flatten().imag,
            nf_circle_mwo[6:12,1],
        )

        # Check whether an error is raised when the network is not 2 port.
        net = rf.Network(f=[1], s=np.eye(3), z0=50)
        with pytest.raises(ValueError):
            net.nf_circle(nf=1.0)

        # Check whether an error is raised when the number of points is not positive.
        with pytest.raises(ValueError):
            net.nf_circle(nf=1.0, npoints=0)

        # Check whether an error is raised when the network is missing noise data.
        with pytest.raises(ValueError):
            self.ntwk1.nf_circle(nf=1.0, npoints=0)

        # Check whether the specified noise figure is too small.
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.ntwk_noise['1GHz'].nf_circle(nf=0.1)

            # Check that a warning was raised
            assert len(w) > 0, "Expected a warning to be raised"

            # Check that the warning is a RuntimeWarning
            assert any(item.category is RuntimeWarning for item in w), "Expected RuntimeWarning was not raised"

    def test_de_embed_by_floordiv(self):
        ntwk_result_1 = self.ntwk1 // self.ntwk2
        ntwk_result_2 = self.ntwk1 // (self.ntwk2)
        np.testing.assert_array_almost_equal(ntwk_result_1.s, ntwk_result_2.s)

        # By definition A // B      => B.inv * A
        # By definition A // [B, C] => B.inv * A * C.inv
        # So, A // [B, C] should be equal to (A // B) * C.inv
        ntwk_result_3 = self.ntwk1 // (self.ntwk2, self.ntwk3)
        ntwk_result_4 = (self.ntwk1 // self.ntwk2) ** self.ntwk3.inv
        np.testing.assert_array_almost_equal(ntwk_result_3.s, ntwk_result_4.s)

        # Check weather an error is raised when more than two networks are specified
        with pytest.raises(ValueError):
            ntwk_result_3 = self.ntwk1 // (self.ntwk1, self.ntwk2, self.ntwk3)

    def test_fmt_trace_name(self):
        # Test trace name of differential thru
        s = np.zeros((1,4,4), dtype=complex)
        s[:,2,0] = 1
        s[:,0,2] = 1
        s[:,3,1] = 1
        s[:,1,3] = 1
        # single-ended
        se_thru = rf.Network(s=s, f=[1], z0=50)
        self.assertTrue(np.all(se_thru.port_modes == "S"))
        self.assertTrue(se_thru._fmt_trace_name(0, 0) == "11")
        self.assertTrue(se_thru._fmt_trace_name(1, 0) == "21")
        mm_thru = se_thru.copy()
        mm_thru.se2gmm(p=2)
        self.assertTrue(np.all(mm_thru.port_modes == ["D", "D", "C", "C"]))
        self.assertTrue(mm_thru._fmt_trace_name(0, 0) == "dd11")
        self.assertTrue(mm_thru._fmt_trace_name(1, 0) == "dd21")
        self.assertTrue(mm_thru._fmt_trace_name(2, 2) == "cc33")
        self.assertTrue(mm_thru._fmt_trace_name(3, 2) == "cc43")
        self.assertTrue(mm_thru._fmt_trace_name(2, 0) == "cd31")
        self.assertTrue(mm_thru._fmt_trace_name(1, 3) == "dc24")

    def test_s_error(self):
        """Tests Network.s_error() method against AWR Microwave Office SMODEL measurement.

        The error between s-parameters of Mini-circuits LFCN-2352+ at 25 C and 125 C will be
        computed using the four error functions using AWR Microwave Office's SMODEL measurement and
        Network.s_error().
        """
        TEST_DIR = Path(self.test_dir)

        # load error data exported from AWR Microwave Office SMODEL measurement
        awr_data_file = TEST_DIR / 'smodel export from mwo.txt'
        awr_data = pd.read_csv(awr_data_file,delimiter="\t",index_col=0)

        # load networks for LFCN-2352+ at 25 C and 125 C
        ntwkA = rf.Network(TEST_DIR / 'LFCN-2352+_Plus125degC.s2p')
        ntwkB = rf.Network(TEST_DIR / 'LFCN-2352+_Plus25degC.s2p')

        awr_errorfunctions = [
            'DB(SModel(LFCN_2352__Plus125degC,1)) : LFCN_2352__Plus25degC',
            'DB(SModel(LFCN_2352__Plus125degC,2)) : LFCN_2352__Plus25degC',
            'DB(SModel(LFCN_2352__Plus125degC,3)) : LFCN_2352__Plus25degC',
            'DB(SModel(LFCN_2352__Plus125degC,4)) : LFCN_2352__Plus25degC']

        skrf_errorfunctions = [
            "average_l1_norm",
            "average_l2_norm",
            "maximum_l1_norm",
            "average_normalized_l1_norm"]

        # test the four error functions
        for awr_error_fcn,skrf_error_fcn in zip(awr_errorfunctions,skrf_errorfunctions):
            error_awr_dB = awr_data[awr_error_fcn].values
            error_skrf_dB = 20*np.log10(ntwkA.s_error(ntwkB,error_function=skrf_error_fcn))
            np.testing.assert_almost_equal(error_awr_dB,error_skrf_dB,decimal=3)

    def test_network_from_string_blank_lines(self):
        data = "\n! comment\n\n# GHz S RI R 50\n1 1 0 2 0 3 0 4 0\n\n2 1 0 2 0 3 0 4 0\n"
        ntwk = rf.Network.from_string(data)
        np.testing.assert_allclose(ntwk.f, [1e9, 2e9])
        # two-port Touchstone data is ordered S11, S21, S12, S22
        np.testing.assert_allclose(ntwk.s, [[[1, 3], [2, 4]]] * 2)

        ntwk = rf.Network.from_string("\n# GHz S RI R 50\n1 0.1 0\n2 0.2 0\n3 0.3 0\n")
        np.testing.assert_allclose(ntwk.f, [1e9, 2e9, 3e9])
        np.testing.assert_allclose(ntwk.s, [[[0.1]], [[0.2]], [[0.3]]])

    def test_network_from_string(self):

        # Test every touchstone filetype
        for file_type in ["*.s*p", "*.ts", "*.sp"]:

            # Flag to check that the file type is actually a touchstone file
            check_extension = True if file_type == "*.s*p" else False

            # Test every touchstone file found in the test directory.
            for fp in Path(self.test_dir).rglob(file_type):

                # Check that the file extension is actually a touchstone file
                if check_extension:
                    try:
                        # Ensure that the middle of the suffix is a number
                        int(fp.suffix.strip('.sp'))
                    except ValueError:
                        # Not a touchstone file
                        continue

                with open(fp) as f:
                    content = f.read()

                # Read one in from the string directly
                n1 = rf.Network.from_string(content)

                # Read one in from the file
                n2 = rf.Network(fp)

                # Ensure that the resulting networks are equal
                self.assertEqual(n1, n2)

    def test_cascade_2port_s(self):
        """Test the two-port fast path cascade_2port_s."""
        from skrf.network import cascade_2port_s, connect_s

        # 3D arrays (multiple frequencies)
        s1 = (self.rng.random((10, 2, 2)) + 1j * self.rng.random((10, 2, 2))) * 0.1
        s2 = (self.rng.random((10, 2, 2)) + 1j * self.rng.random((10, 2, 2))) * 0.1

        res_fast = cascade_2port_s(s1, s2)
        res_conn = connect_s(s1, 1, s2, 0)
        np.testing.assert_allclose(res_fast, res_conn)

        # 2D arrays (single frequency point)
        s1_2d = s1[0]
        s2_2d = s2[0]
        res_fast_2d = cascade_2port_s(s1_2d, s2_2d)
        np.testing.assert_allclose(res_fast_2d, res_conn[0])

    def test_cascade_singular_frequency(self):
        # Two thrus except at the middle frequency, where the internal
        # ports reflect fully and the external ports are isolated.
        freq = rf.Frequency(1, 3, 3, 'GHz')
        thru = np.array([[0, 1], [1, 0]], dtype=complex)
        expected = np.stack([thru, np.diag([0.25, -0.5]), thru])
        a = rf.Network(frequency=freq, s=np.stack([thru, np.diag([0.25, 1]), thru]))
        b = rf.Network(frequency=freq, s=np.stack([thru, np.diag([1, -0.5]), thru]))

        with self.assertWarnsRegex(RuntimeWarning, 'Singular matrix'):
            connected = connect(a, 1, b, 0)
        np.testing.assert_allclose(connected.s, expected)
        with self.assertWarnsRegex(RuntimeWarning, 'Singular matrix'):
            cascaded = rf.network.cascade_list([a, b])
        np.testing.assert_allclose(cascaded.s, expected)

    def test_cascade_list_2port(self):
        """Test cascade_list fast path for 2-port networks."""
        freq = rf.Frequency(1, 10, 21, unit='GHz')
        nets = [
            rf.Network(
                frequency=freq,
                s=(self.rng.random((21, 2, 2)) + 1j * self.rng.random((21, 2, 2))) * 0.1,
                z0=50,
                name=f"net{i}",
            )
            for i in range(5)
        ]

        # Test against sequential ** cascading
        res_seq = nets[0] ** nets[1] ** nets[2] ** nets[3] ** nets[4]
        res_list = rf.network.cascade_list(nets)

        self.assertEqual(res_list, res_seq)
        np.testing.assert_allclose(res_list.s, res_seq.s)
        np.testing.assert_allclose(res_list.z0, res_seq.z0)

        # Test port names preservation
        nets[0].port_names = ['input', 'mid0']
        nets[-1].port_names = ['mid3', 'output']
        res_named = rf.network.cascade_list(nets)
        self.assertEqual(res_named.port_names, ['input', 'output'])

        # Test non-trivial matching z0 across cascade
        z_stages = [50, 75, 100, 75, 50, 25]
        z_nets = [
            rf.Network(
                frequency=freq,
                s=(self.rng.random((21, 2, 2)) + 1j * self.rng.random((21, 2, 2))) * 0.1,
                z0=[z_stages[i], z_stages[i + 1]],
            )
            for i in range(5)
        ]
        res_z_seq = z_nets[0] ** z_nets[1] ** z_nets[2] ** z_nets[3] ** z_nets[4]
        res_z_list = rf.network.cascade_list(z_nets)
        np.testing.assert_allclose(res_z_list.s, res_z_seq.s)
        np.testing.assert_allclose(res_z_list.z0, res_z_seq.z0)
        self.assertEqual(res_z_list.z0[0, 0], 50)
        self.assertEqual(res_z_list.z0[0, 1], 25)

        # Test fallback when internal z0 does not match
        z_mismatch = [
            rf.Network(frequency=freq, s=self.rng.random((21, 2, 2)) * 0.1, z0=50),
            rf.Network(frequency=freq, s=self.rng.random((21, 2, 2)) * 0.1, z0=75),
        ]
        res_mismatch_seq = z_mismatch[0] ** z_mismatch[1]
        res_mismatch_list = rf.network.cascade_list(z_mismatch)
        np.testing.assert_allclose(res_mismatch_list.s, res_mismatch_seq.s)

        # Test singular case fallback
        sing_A = np.array([[[0, 1], [1, 1]]], dtype=complex)
        sing_B = np.array([[[1, 1], [1, 0]]], dtype=complex)
        sing_netA = rf.Network(frequency=rf.Frequency(1, 1, 1, 'GHz'), s=sing_A, z0=50)
        sing_netB = rf.Network(frequency=rf.Frequency(1, 1, 1, 'GHz'), s=sing_B, z0=50)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sing_res = rf.network.cascade_list([sing_netA, sing_netB])
            self.assertTrue(any(item.category is RuntimeWarning for item in w))
            sing_seq = sing_netA ** sing_netB
            np.testing.assert_allclose(sing_res.s, sing_seq.s)



    def test_deembed_port_impedances(self):
        """ De-embedding also removes the outer port impedances of the fixtures. """
        freq = rf.Frequency(1, 2, 3, 'GHz')
        rng = np.random.default_rng(0)
        def network(z0, s_def):
            s = 0.3 * (rng.normal(size=(3, 2, 2)) + 1j * rng.normal(size=(3, 2, 2)))
            return rf.Network(frequency=freq, s=s, z0=z0, s_def=s_def)

        for z_in, z_out in [(60, 80), (60 - 10j, 80 + 5j)]:
            for s_def in rf.network.S_DEFINITIONS:
                left = network([25, z_in], s_def)
                dut = network([z_in, z_out], s_def)
                right = network([z_out, 100], s_def)
                for result in ((left ** dut) // left, (left ** dut ** right) // (left, right)):
                    np.testing.assert_allclose(result.z0, dut.z0)
                    np.testing.assert_allclose(result.s, dut.s)
                    self.assertEqual(result.s_def, dut.s_def)


suite = unittest.TestLoader().loadTestsFromTestCase(NetworkTestCase)
unittest.TextTestRunner(verbosity=2).run(suite)


class TestComputedParametersReadOnly:
    """Computed parameters are recomputed from s on every read (#1485)."""

    @pytest.mark.parametrize("param", ["z", "y", "a", "g", "h", "t"])
    def test_in_place_write_raises(self, param):
        ntwk = rf.data.ring_slot.copy()
        arr = getattr(ntwk, param)
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            arr[:, 0, 0] = 0

    @pytest.mark.parametrize("param", ["z", "y", "a", "g", "h", "t"])
    def test_whole_matrix_assignment_still_works(self, param):
        ntwk = rf.data.ring_slot.copy()
        new = getattr(ntwk, param).copy()
        new[:, 0, 0] *= 2
        setattr(ntwk, param, new)
        np.testing.assert_allclose(getattr(ntwk, param), new)

    @pytest.mark.parametrize("param", ["z", "y", "a", "g", "h", "t"])
    def test_augmented_assignment_raises(self, param):
        ntwk = rf.data.ring_slot.copy()
        s = ntwk.s.copy()
        with pytest.raises(ValueError, match="read-only"):
            exec(f"ntwk.{param} *= 2", {"ntwk": ntwk})
        np.testing.assert_array_equal(ntwk.s, s)

    def test_s_stays_writable(self):
        ntwk = rf.data.ring_slot.copy()
        for param in ["z", "y", "a", "g", "h", "t"]:
            getattr(ntwk, param)
        assert ntwk.s.flags.writeable
        ntwk.s[:, 0, 0] = 0
        np.testing.assert_allclose(ntwk.s[:, 0, 0], 0)

    @pytest.mark.parametrize("param", ["s_traveling", "s_power", "s_pseudo"])
    @pytest.mark.parametrize("z0", [50, 50 + 10j])
    def test_s_definitions_read_only(self, param, z0):
        # s2s returns the stored s itself when no conversion is needed (real
        # z0, or the same s_def): the result must be read-only either way,
        # without making s itself read-only
        ntwk = rf.data.ring_slot.copy()
        ntwk.renormalize(z0)
        arr = getattr(ntwk, param)
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            arr[:, 0, 0] = 0
        assert ntwk.s.flags.writeable
        ntwk.s[:, 0, 0] = 0
        np.testing.assert_allclose(ntwk.s[:, 0, 0], 0)

    @pytest.mark.parametrize("param", ["s_traveling", "s_power", "s_pseudo"])
    def test_s_definitions_whole_matrix_assignment(self, param):
        ntwk = rf.data.ring_slot.copy()
        ntwk.renormalize(50 + 10j)
        new = getattr(ntwk, param).copy()
        new[:, 0, 0] *= 0.5
        setattr(ntwk, param, new)
        np.testing.assert_allclose(getattr(ntwk, param), new)

    @pytest.mark.parametrize("attr", ["s_invert", "s_re", "s_im", "s_db", "z_re", "z_mag", "y_deg"])
    def test_other_computed_arrays_read_only(self, attr):
        ntwk = rf.data.ring_slot.copy()
        arr = getattr(ntwk, attr)
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            arr[:, 0, 0] = 0
        # np.real/np.imag return views of s: s must stay writable
        assert ntwk.s.flags.writeable

    @pytest.mark.parametrize("param", ["s", "z", "y", "a", "g", "h", "t"])
    @pytest.mark.parametrize("component", [
        name for name, func in rf.Network.COMPONENT_FUNC_DICT.items() if func is not None])
    def test_projections_read_only(self, param, component):
        ntwk = rf.data.ring_slot.copy()
        s = ntwk.s.copy()
        arr = getattr(getattr(ntwk, param), component)
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            arr[:, 0, 0] = 0
        np.testing.assert_array_equal(ntwk.s, s)
        # re and im are views of s in numpy: s itself must stay writable
        assert ntwk.s.flags.writeable
        # a copy can be modified, and does not touch the network
        new = arr.copy()
        new[:, 0, 0] = 0
        np.testing.assert_array_equal(ntwk.s, s)
