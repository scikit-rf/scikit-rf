import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

import skrf as rf
from skrf.io.mdif import Mdif
from skrf.networkSet import NetworkSet


class MdifTestCase(unittest.TestCase):
    """
    Test the IO of GMDIF files
    """
    def setUp(self):
        """
        Sets up the test directory
        """
        self.test_dir = os.path.dirname(os.path.abspath(__file__))+'/MDIF_CITI_MDL/'

        # constructor from filename
        self.oneport_example1 = Mdif(self.test_dir + 'test_1p_gmdif.mdf')
        self.oneport_example2 = Mdif(self.test_dir + 'test_1p_gmdif_2.mdf')
        self.twoport_example1 = Mdif(self.test_dir + 'test_2p_gmdif.mdf')
        self.twoport_example2 = Mdif(self.test_dir + 'test_2p_gmdif_2.mdf')
        self.twoport_example3 = Mdif(self.test_dir + 'test_2p_gmdif_3.mdf')
        self.twoport_example_z = Mdif(self.test_dir + 'test_2p_gmdif_z.mdf')
        self.twoport_example_yz = Mdif(self.test_dir + 'test_2p_gmdif_yz.mdf')

        self.fourport_example1 = Mdif(self.test_dir + 'test_4p_gmdif.mdf')

        self.examples = [self.oneport_example1, self.oneport_example2,
                         self.twoport_example1, self.twoport_example2,
                         self.twoport_example3,
                         self.fourport_example1]

        # constructor from file-object
        file = open(self.test_dir + 'test_1p_gmdif.mdf')
        self.oneport_example1_from_fo = Mdif(file)

    def test_filename_of_path(self):
        """ Test that filename is a str if the file is given as Path """
        path = Path(self.test_dir) / 'test_1p_gmdif.mdf'
        self.assertEqual(Mdif(path).filename, str(path))

    def test_file_of_context_manager(self):
        """ Test an object that returns the file in a with statement, e.g. of fsspec """
        @contextmanager
        def open_file():
            with open(self.test_dir + 'test_1p_gmdif.mdf') as file:
                yield file

        self.assertEqual(Mdif(open_file()).params, ['Cm'])

    def test_equal(self):
        """ Test the comparison between two Mdif objects """
        self.assertTrue(self.oneport_example1, self.oneport_example1)
        self.assertTrue(self.oneport_example1, self.oneport_example1_from_fo)
        self.assertTrue(self.twoport_example_z, self.twoport_example_yz)

    def test_to_networkset(self):
        """ Test if MDIF are correctly converted into NetworkSet """
        for example in self.examples:
            self.assertIsInstance(example.to_networkset(), NetworkSet)

    def test_params(self):
        """ Test if the params are correctly parsed from the MDIF files """
        self.assertEqual(self.oneport_example1.params, ['Cm'])
        self.assertEqual(self.oneport_example2.params, ['mag', 'Phase'])
        self.assertEqual(self.twoport_example1.params, ['Cm'])
        self.assertEqual(self.twoport_example2.params, ['L1'])
        self.assertEqual(self.fourport_example1.params, ['Cm'])

    def test_to_to_networkset_params(self):
        """ Test if the params are correctly passed to the NetworkSet """
        self.assertEqual(self.oneport_example1.to_networkset().params, ['Cm'])
        self.assertEqual(self.oneport_example2.to_networkset().params, ['mag', 'Phase'])
        self.assertEqual(self.twoport_example1.to_networkset().params, ['Cm'])
        self.assertEqual(self.twoport_example2.to_networkset().params, ['L1'])
        self.assertEqual(self.fourport_example1.to_networkset().params, ['Cm'])

    def test_to_networkset_values(self):
        """ Test if we extract correctly the numerical values """
        # values described in real/imag
        ntwk = self.oneport_example1.to_networkset().sel({'Cm': 7e-16})[0]
        np.testing.assert_equal(ntwk.s[0,0], 0.999999951-0.000312274302j)
        np.testing.assert_equal(ntwk.f[0], 710000000)
        # values described in mag/deg
        ntwk = self.oneport_example2.to_networkset().sel({'mag': 0.25, 'Phase': 180})[0]
        np.testing.assert_equal(ntwk.s_mag[0,0], 0.1)
        np.testing.assert_equal(ntwk.s_deg[0,0], 180)
        np.testing.assert_equal(ntwk.f[0], 1e9)
        # values described in db/deg
        ntwk = self.twoport_example2.to_networkset().sel({'L1': 10})[0]
        np.testing.assert_almost_equal(ntwk.s_db[0,0,0], -0.099191746)
        np.testing.assert_almost_equal(ntwk.s_deg[0,0,0], 64.474118)
        np.testing.assert_almost_equal(ntwk.s_db[0,0,1], -40.635912)
        np.testing.assert_almost_equal(ntwk.s_deg[0,0,1], 154.35237)
        np.testing.assert_almost_equal(ntwk.s_db[0,1,0], -42.635912)
        np.testing.assert_almost_equal(ntwk.s_deg[0,1,0], 150.35237)
        np.testing.assert_equal(ntwk.f[0], 1e9)

    def test_comment_after_BEGIN(self):
        """Test reading a MDIF file which has comments after BEGIN ACDATA. """
        file = self.test_dir + 'test_comment_after_BEGIN.mdf'
        # Mdif Object Init
        mdif = Mdif(file)
        # to Networkset Init
        ns = NetworkSet.from_mdif(file)

    def test_awr_tab_continuation_lines(self):
        """
        Regression test for #1249: MDIF files exported by AWR Microwave Office
        wrap long %-header and data rows onto continuation lines that start
        with a tab. These must be folded back into their previous line before
        the parser sees them, or parsing fails with ValueError on the wrapped
        header tokens (e.g. 'N22X').
        """
        content = (
            "! AWR Design Environment (17603) Fri Mar  7 16:50:01 2025\n"
            "! nPorts: 3, nXvals: 6\n"
            "\n"
            "VAR x1 = 20\n"
            "VAR x2 = 30\n"
            "BEGIN ACDATA\n"
            "# GHz S DB R 50\n"
            "% F N11X N11Y N12X N12Y N13X N13Y N21X N21Y \n"
            "\tN22X N22Y N23X N23Y N31X N31Y N32X N32Y \n"
            "\tN33X N33Y \n"
            "0.1 -9.5574863 179.87028 -3.5265759 -0.08911217 -3.524635 -0.042428161 -3.5265759 -0.08911217 \n"
            "\t-9.5573313 179.84258 -3.5245584 -0.05627355 -3.524635 -0.042428161 -3.5245584 -0.05627355 \n"
            "\t-9.5534535 179.93604 \n"
            "1.1 -9.5640098 178.64805 -3.5296304 -0.95062039 -3.5257785 -0.45939033 -3.5296304 -0.95062039 \n"
            "\t-9.5651793 178.36214 -3.5264164 -0.60217335 -3.5257785 -0.45939033 -3.5264164 -0.60217335 \n"
            "\t-9.5582923 179.34614 \n"
            "END\n"
        )
        with tempfile.NamedTemporaryFile(mode='w', suffix='.mdf', delete=False) as tf:
            tf.write(content)
            path = tf.name
        try:
            ns = NetworkSet.from_mdif(path)
            self.assertEqual(len(ns), 1)
            self.assertEqual(ns[0].nports, 3)
            self.assertEqual(len(ns[0].frequency), 2)
            self.assertEqual(ns[0].params, {'x1': 20.0, 'x2': 30.0})
        finally:
            os.unlink(path)

    def test_write_and_read_back_multiport(self):
        """The header of networks with more than two ports is written over several lines."""
        rng = np.random.default_rng(0)
        freq = rf.Frequency(1, 2, 3, "GHz")
        with tempfile.TemporaryDirectory() as tempdir:
            path = os.path.join(tempdir, "multiport.mdf")
            for nports in (1, 2, 3, 4, 5, 8, 9, 10):
                for form in ("ri", "ma", "db"):
                    with self.subTest(nports=nports, form=form):
                        s = rng.uniform(-1, 1, (2, 3, nports, nports, 2)) @ [1, 1j]
                        ns = NetworkSet([rf.Network(frequency=freq, s=s[i], z0=75, name=f"n{i}") for i in range(2)])
                        ns.write_mdif(path, form=form)
                        restored = NetworkSet.from_mdif(path)
                        self.assertEqual(len(restored), 2)
                        for original, actual in zip(ns, restored):
                            np.testing.assert_allclose(actual.f, original.f)
                            np.testing.assert_allclose(actual.s, original.s)
                            np.testing.assert_allclose(actual.z0, original.z0)

    def test_read_y_parameters(self):
        """A GMDIF block holding only Y-parameters reads back as the same network."""
        ntwk = rf.data.ring_slot[:3]
        lines = ["BEGIN ACDATA",
                 "% freq(real) Y[1,1](complex) Y[1,2](complex) Y[2,1](complex) Y[2,2](complex)"]
        for f, y in zip(ntwk.f, ntwk.y):
            lines.append(" ".join([repr(float(f))] + [f"{v.real!r} {v.imag!r}" for v in y.flatten().tolist()]))
        lines.append("END")
        with tempfile.TemporaryDirectory() as tempdir:
            path = os.path.join(tempdir, "y.mdf")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            restored = Mdif(path).networks[0]
        np.testing.assert_allclose(restored.s, ntwk.s)

    def test_read_and_write_back_noise(self):
        net = rf.Network("skrf/io/tests/ts/ex_18.s2p")
        nset1 = NetworkSet([net.copy() for _i in range(4)])

        #nset1 = NetworkSet.from_mdif("amplifier.mdf")
        with tempfile.TemporaryDirectory() as tempdir:
            nset1.write_mdif(os.path.join(tempdir, "out1.mdf"))
            nset2 = NetworkSet.from_mdif(os.path.join(tempdir, "out1.mdf"))
            nset2.write_mdif(os.path.join(tempdir, "out2.mdf"))
            nset3 = NetworkSet.from_mdif(os.path.join(tempdir, "out2.mdf"))
            nset3.write_mdif(os.path.join(tempdir, "out3.mdf"))
            nset4 = NetworkSet.from_mdif(os.path.join(tempdir, "out3.mdf"))
            assert nset1 == nset4

            for n1, n2 in zip(nset1, nset4):
                np.testing.assert_allclose(n1.noise, n2.noise)

    def test_write_non_ascii(self):
        freq = rf.Frequency(1, 2, 2, "GHz")
        ns = NetworkSet([rf.Network(frequency=freq, s=[0, 0], name=name) for name in ("5 µm", "測定")])
        with tempfile.TemporaryDirectory() as tempdir:
            path = os.path.join(tempdir, "utf8.mdf")
            ns.write_mdif(path, comments=["Länge in µm"])
            with open(path, encoding="utf-8") as file:
                self.assertIn("! Länge in µm\n", file.read())
            mdif = Mdif(path)
            self.assertEqual(mdif.comments[0], "Länge in µm")
            self.assertEqual([n.params["name"] for n in mdif.networks], ["5 µm", "測定"])

    def test_read_encodings(self):
        content = "! Länge in µm\nVAR x = 1\nBEGIN ACDATA\n# GHz S RI R 50\n% F n11x n11y\n1 0 0\n2 0 0\nEND\n"
        with tempfile.TemporaryDirectory() as tempdir:
            for encoding in ("utf-8", "utf-8-sig", "ISO-8859-1"):
                with self.subTest(encoding=encoding):
                    path = os.path.join(tempdir, f"{encoding}.mdf")
                    with open(path, "w", encoding=encoding) as file:
                        file.write(content)
                    mdif = Mdif(path)
                    self.assertEqual(mdif.comments, ["Länge in µm"])
                    self.assertEqual(mdif.params, ["x"])

    def test_write_noise_reference_impedance(self):
        freq = rf.Frequency(1, 1, 1, "GHz")
        network = rf.Network(frequency=freq, s=[[[0.1, 0.02], [0.8, -0.05]]], z0=88, name="sample")
        network.set_noise_a(freq, nfmin_db=2, gamma_opt=0.2, rn=15)
        with tempfile.TemporaryDirectory() as tempdir:
            path = os.path.join(tempdir, "noise.mdf")
            NetworkSet([network]).write_mdif(path, r_ref=50)
            with open(path, encoding="utf-8") as file:
                references = [float(line.split()[-1]) for line in file if line.startswith("#")]
            restored = NetworkSet.from_mdif(path)[0]

        np.testing.assert_allclose(restored.z0, 50)
        np.testing.assert_allclose(restored.z_opt, 132)
        np.testing.assert_allclose(restored.rn, 15)
        np.testing.assert_allclose(network.z0, 88)
        self.assertEqual(references, [50, 50])

    def test_write_mixed_noise(self):
        noisy = rf.Network(os.path.join(os.path.dirname(__file__), "ts", "ex_18.s2p"))
        quiet = rf.Network(frequency=noisy.frequency, s=noisy.s, name="quiet")
        with tempfile.TemporaryDirectory() as tempdir:
            path = os.path.join(tempdir, "mixed.mdf")
            for networks in ([quiet, noisy], [noisy, quiet]):
                with self.subTest(noisy_first=networks[0].noisy):
                    NetworkSet(networks).write_mdif(path)
                    restored = NetworkSet.from_mdif(path)
                    self.assertEqual([n.noisy for n in restored], [n.noisy for n in networks])
                    for original, actual in zip(networks, restored):
                        if original.noisy:
                            np.testing.assert_allclose(actual.noise_freq.f, original.noise_freq.f)
                            np.testing.assert_allclose(actual.noise, original.noise)

    def test_noise_input_units_are_independent_of_configured_unit(self):
        path = os.path.join(os.path.dirname(__file__), "ts", "ex_18.s2p")
        with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", None):
            baseline = rf.Network(path)
        # Export in a different unit from the configured display unit.
        baseline.frequency.unit = "MHz"
        baseline.noise_freq.unit = "MHz"
        with tempfile.TemporaryDirectory() as tempdir:
            path = os.path.join(tempdir, "noise.mdf")
            NetworkSet([baseline]).write_mdif(path)
            with patch.object(rf.constants, "FREQ_UNIT_DEFAULT", "GHz"):
                restored = NetworkSet.from_mdif(path)[0]

        self.assertEqual(restored.frequency.unit, "GHz")
        self.assertEqual(restored.noise_freq.unit, "GHz")
        np.testing.assert_allclose(restored.f, baseline.f)
        np.testing.assert_allclose(restored.noise_freq.f, baseline.noise_freq.f)
        np.testing.assert_allclose(restored.noise, baseline.noise)

    def test_names_containing_delimiters(self):
        names = ["amp_Vg=-0.5V", "amp: cold"]
        frequency = rf.Frequency(1, 2, 2, unit="GHz")
        networks = [rf.Network(frequency=frequency, s=np.full((2, 2, 2), 0.1), name=n) for n in names]
        with tempfile.TemporaryDirectory() as tempdir:
            path = os.path.join(tempdir, "names.mdf")
            NetworkSet(networks).write_mdif(path)
            restored = NetworkSet.from_mdif(path)

        self.assertEqual([n.name for n in restored], names)
        self.assertEqual([n.params["name"] for n in restored], names)


suite = unittest.TestLoader().loadTestsFromTestCase(MdifTestCase)
unittest.TextTestRunner(verbosity=2).run(suite)
