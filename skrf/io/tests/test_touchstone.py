import io
import os
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from skrf import Frequency, Network
from skrf.constants import S_DEFINITIONS
from skrf.io.touchstone import Touchstone, hfss_touchstone_2_media, read_zipped_touchstones


@pytest.mark.parametrize("matrix_format", ["Lower", "Upper"])
def test_two_port_triangular_matrix(matrix_format):
    stream = io.StringIO(
        "[Version] 2.0\n"
        "# GHz S RI R 50\n"
        "[Number of Ports] 2\n"
        "[Two-Port Data Order] 21_12\n"
        "[Number of Frequencies] 2\n"
        f"[Matrix Format] {matrix_format}\n"
        "[Network Data]\n"
        "1 0.1 0 0.7 -0.2 0.3 0\n"
        "2 0.2 0 0.4 0.5 0.1 0\n"
        "[End]\n"
    )
    stream.name = "reciprocal.ts"

    np.testing.assert_allclose(Touchstone(stream).s, [
        [[0.1, 0.7-0.2j], [0.7-0.2j, 0.3]],
        [[0.2, 0.4+0.5j], [0.4+0.5j, 0.1]],
    ])


@pytest.mark.parametrize("noise_frequencies", [[76], [76, 77]])
def test_legacy_noise_at_last_network_frequency(noise_frequencies):
    stream = io.StringIO(
        "# GHz S RI R 50\n"
        "76 0.1 0 0.7 0 0.02 0 0.1 0\n"
        + "".join(f"{freq} 3.3 0.2 45 0.5\n" for freq in noise_frequencies)
    )
    stream.name = "sample.s2p"

    ts = Touchstone(stream)

    np.testing.assert_array_equal(ts.f, [76e9])
    np.testing.assert_allclose(ts.s, [[[0.1, 0.02], [0.7, 0.1]]])
    np.testing.assert_allclose(ts.noise, [[freq * 1e9, 3.3, 0.2, 45, 0.5] for freq in noise_frequencies])


@pytest.mark.parametrize("second_row", ["76 1 0 2 0 3 0 4 0", "76 1 0 2 0\n3 0 4 0"])
def test_duplicate_network_frequency_is_not_noise(second_row):
    stream = io.StringIO("# GHz S RI R 50\n76 0 0 1 0 1 0 0 0\n" + second_row + "\n")
    stream.name = "sample.s2p"

    ts = Touchstone(stream)

    assert ts.noise is None
    np.testing.assert_array_equal(ts.f, [76e9, 76e9])
    np.testing.assert_array_equal(ts.s[1], [[1, 3], [2, 4]])


class TouchstoneTestCase(unittest.TestCase):
    """
    TouchstoneTestCase tests the IO of Touchstone files
    """
    def setUp(self):
        """
        Sets up the test directory
        """
        self.test_dir = os.path.dirname(os.path.abspath(__file__))+'/'

    def test_read_data(self):
        """
        This test reads data from simple_touchstone.s2p and compares with known
        true values.
        """
        filename = os.path.join(self.test_dir, 'simple_touchstone.s2p')
        touch = Touchstone(filename)
        f, s = touch.get_sparameter_arrays()
        z0 = complex(touch.resistance)
        f_true = np.array([1.00000000e+09, 1.10000000e+09])
        s_true = np.array([[[1.+2.j, 5.+6.j], [3.+4.j, 7.+8.j]],
                            [[9.+10.j, 13.+14.j], [11.+12.j, 15.+16.j]]])
        z0_true = 50+50j

        comments_after_option_line = "freq	ReS11	ImS11	ReS21	ImS21	ReS12	ImS12	ReS22	ImS22"

        self.assertTrue((f == f_true).all())
        self.assertTrue((s == s_true).all())
        self.assertTrue(z0 == z0_true)
        self.assertTrue(touch.comments_after_option_line == comments_after_option_line)

    def test_double_option_line(self):
        filename = os.path.join(self.test_dir, 'double_option_line.s2p')
        touch = Touchstone(filename)

        self.assertTrue(touch.resistance == 10+10j)

    def test_read_with_special_encoding(self):
        """
        Read Touchstone files with various file encoding
        """
        filename_utf8_sig = os.path.join(self.test_dir, 'test_encoding_UTF-8-SIG.s2p')
        filename_latin1 = os.path.join(self.test_dir, 'test_encoding_ISO-8859-1.s2p')
        filename_unknown = os.path.join(self.test_dir, 'test_encoding_unknown.s2p')

        # most common situation: try and error guessing the encoding
        Touchstone(filename_utf8_sig)
        Touchstone(filename_latin1)
        Touchstone(filename_unknown)

        # specify the encoding
        Touchstone(filename_latin1, encoding='ISO-8859-1')
        Touchstone(filename_utf8_sig, encoding='utf_8_sig')

    def test_read_from_fid(self):
        """
        This tests reading touch stone data from a file object as compared with
        a string path and name of the file.
        """
        with open(os.path.join(self.test_dir, 'simple_touchstone.s2p')) as fid:
            touch = Touchstone(fid)
        f, s = touch.get_sparameter_arrays()
        z0 = complex(touch.resistance)
        f_true = np.array([1.00000000e+09, 1.10000000e+09])
        s_true = np.array([[[1.+2.j, 5.+6.j], [3.+4.j, 7.+8.j]],
                            [[9.+10.j, 13.+14.j], [11.+12.j, 15.+16.j]]])
        z0_true = 50+50j

        self.assertTrue((f == f_true).all())
        self.assertTrue((s == s_true).all())
        self.assertTrue(z0 == z0_true)

    def test_get_sparameter_data(self):
        """
        This tests the get_sparameter_data function.

        """
        with open(os.path.join(self.test_dir, 'simple_touchstone.s2p')) as fid:
            touch = Touchstone(fid)

        expected_keys = ["frequency", "S11R", "S11I", "S12R", "S12I",
                "S21R", "S21I", "S22R", "S22I", ]

        unexpected_keys = ['S11DB', 'S11M', ]


        with pytest.warns(DeprecationWarning):
            # get dict data structure
            sp_ri = touch.get_sparameter_data(format="ri")
            # Get dict data in db to check ri -> db/angle conversion
            sp_db = touch.get_sparameter_data(format="db")

        # test data structure
        for ek in expected_keys:
            self.assertTrue(ek in sp_ri)

        for uk in unexpected_keys:
            self.assertFalse(uk in sp_ri)

        # test data contents
        expected_sp_ri = {
            'frequency': np.array([1.0e+09, 1.1e+09]),
            'S11R': np.array([1., 9.]),
            'S11I': np.array([ 2., 10.]),
            'S21R': np.array([ 3., 11.]),
            'S21I': np.array([ 4., 12.]),
            'S12R': np.array([ 5., 13.]),
            'S12I': np.array([ 6., 14.]),
            'S22R': np.array([ 7., 15.]),
            'S22I': np.array([ 8., 16.]),
        }

        S11 = np.array([1., 9.]) + 1j*np.array([ 2., 10.])
        S21 = np.array([ 3., 11.]) + 1j*np.array([ 4., 12.])
        S12 = np.array([ 5., 13.]) + 1j*np.array([ 6., 14.])
        S22 = np.array([ 7., 15.]) + 1j*np.array([ 8., 16.])
        expected_sp_db = {
            'frequency': np.array([1.0e+09, 1.1e+09]),
            'S11DB': 20*np.log10(np.abs(S11)),
            'S11A': np.angle(S11, deg=True),
            'S21DB': 20*np.log10(np.abs(S21)),
            'S21A': np.angle(S21, deg=True),
            'S12DB': 20*np.log10(np.abs(S12)),
            'S12A': np.angle(S12, deg=True),
            'S22DB': 20*np.log10(np.abs(S22)),
            'S22A': np.angle(S22, deg=True),
        }

        for k in sp_ri:
            self.assertTrue(k in expected_sp_ri)

            self.assertTrue( (expected_sp_ri[k] == sp_ri[k]).all(),
                    msg=f'Field {k} does not match. Expected "{expected_sp_ri[k]}", got "{sp_ri[k]}"')

        for k in sp_db:
            self.assertTrue(k in expected_sp_db)

            self.assertTrue( (expected_sp_db[k] == sp_db[k]).all(),
                    msg=f'Field {k} does not match. Expected "{expected_sp_db[k]}", got "{sp_db[k]}"')


        with pytest.warns(DeprecationWarning):
            for k, v in zip(touch.get_sparameter_names(), touch.sparameters.T):
                if k[0] != 'S':
                    # frequency doesn't match because of Hz vs GHz.
                    continue
                self.assertTrue(np.all(expected_sp_ri[k] == v))


    def test_HFSS_touchstone_files(self):
        """
        HFSS can export additional information in the Touchstone file
        such as gamma and z0 for each port. However, the way there are stored
        depend of the HFSS version...

        In versions before 2020 R2, data were stored as following:

        ! Gamma ! re1 im2 re2 im2 re3 im3 re4 im4
        !       re5 im5 re6 im6 re7 im7 re8 im8
        !       re9 im9  [etc]
        ! Port Impedancere1 im2 re2 im2 re3 im3 re4 im4
        !       re5 im5 re6 im6 re7 im7 re8 im8
        !       re9 im9  [etc]
            [NB: there is an extra ! before re1 for Gamma]
            [NB: re1 value is stuck to the 'e' of Impedance]

        Since version 2020 R2n the data are stored in a single line:

        ! Gamma re1 im2 re2 im2 re3 im3 re4 im4 re5 im5 re6 im6 re7 im7 re8 im8 [etc]
        ! Port Impedance re1 im2 re2 im2 re3 im3 re4 im4 re5 im5 re6 im6 re7 im7 re8 im8 [etc]
            [NB: re1 value is no more stuck to the 'e' of Impedance]

        This test checks that the shape of gamma and z0 matche the rank of the Network
        for Touchstone files of various port obtained from different HFSS version
        """
        HFSS_RELEASES= ['HFSS_2019R2', 'HFSS_2020R2']

        p = Path(self.test_dir)
        for hfss_release in HFSS_RELEASES:
            for sNp_file in p.glob(hfss_release+'/*.s*'):
                touchst = Touchstone(sNp_file.as_posix())
                gamma, z0 = touchst.get_gamma_z0()
                print(z0)

                assert(gamma.shape[-1] == touchst.rank)
                assert(z0.shape[-1] == touchst.rank)
                # a partly read block leaves trailing ports at zero, which shape cannot catch
                assert np.all(gamma != 0)
                assert np.all(z0 != 0)


    def test_touchstone_2(self):
        net = Touchstone(os.path.join(self.test_dir, "ts/ansys.ts"))

        assert net.port_names[0] == "U29_B6_1024G_EAS3QB_A_DBI.37.FD_0-1"
        assert net.port_names[1] == "U29_B6_1024G_EAS3QB_A_DBI.38.GND"
        assert net.port_names[2] == "U40_178BGA.E10.FD_0-1"

    def test_ansys_modal_data(self):
        net = Touchstone(os.path.join(self.test_dir, "ansys_modal_data.s2p"))
        z0 = np.array([
            [51. +1.j, 52. +2.j],
            [61.+11.j, 62.+12.j]
        ])
        assert np.allclose(net.z0, z0)

    def test_ansys_terminal_data(self):
        net = Touchstone(os.path.join(self.test_dir, "ansys_terminal_data.s4p"))

        z0 = np.array([
            [51. +1.j, 52. +2.j, 53. +3.j, 54. +4.j],
            [61.+11.j, 62.+12.j, 63.+13.j, 64.+14.j]
        ])
        assert np.allclose(net.z0, z0)

    def test_ansys_terminal_data_two_port(self):
        """Driven Terminal export of HFSS 3D Layout 2020.1, from issue #354.

        Gamma and the port impedances are both 2x2 matrices here, so reading only their first
        row still gives an array of the expected shape.
        """
        path = os.path.join(self.test_dir, "ansys_terminal_data.s2p")
        net = Touchstone(path)

        assert np.allclose(net.z0, [[50. + 0.j, 50. + 0.j]])
        assert np.allclose(net.gamma, [[-0. + 51.3987323033759j, -0. + 51.4044656498624j]])

        # the per port media built from these columns is what issue #354 reported as broken
        for medium, gamma in zip(hfss_touchstone_2_media(path),
                                 [51.3987323033759j, 51.4044656498624j]):
            assert np.allclose(medium.gamma, gamma)
            assert np.allclose(medium.z0, 50.0)

    def test_ansys_terminal_marker_without_matrix(self):
        """Most "Terminal data exported" files hold one value per port, not a matrix (#354)."""
        net = Touchstone(os.path.join(self.test_dir, "HFSS_2020R2/test_multiport.s4p"))

        assert "! Terminal data exported" in Path(net.filename).read_text()
        assert np.allclose(net.gamma[0],
                           [59.9337480052838, 76.2425892174664, 59.9338199102431, 103.00705352512])
        assert np.allclose(net.z0[0],
                           [29.2484484956908j, 57.3494977406045j, 58.4318474711903j, 28.3610139898588j])

    def test_hfss_comment_block_of_unexpected_length(self):
        """A block that is neither one value per port nor a matrix is reported, not guessed."""
        stream = io.StringIO(
            "# GHZ S RI R 50\n"
            "1 0 0 0 0 0 0 0 0\n"
            "! Port Impedance 50 0 50 0 50 0\n"
        )
        stream.name = "unexpected.s2p"

        with pytest.warns(UserWarning, match="Expected 2 or 4 values"):
            Touchstone(stream)

    def test_v1_normalized_parameters(self):
        """Touchstone 1.x Z/Y/H/G data are normalized to R: Y = y / R, H11 = h11 * R, ..."""
        # 2-port: series 25 ohm resistor followed by a shunt 100 ohm resistor
        # Z = [[125, 100], [100, 100]] ohm
        z = np.array([[125., 100.], [100., 100.]])
        y = np.linalg.inv(z)
        h = np.array([[25., 1.], [-1., 1 / 100]])
        g = np.linalg.inv(h)
        r = 50.
        normalized = {"Z": z / r, "Y": y * r,
                      "H": h * [[1 / r, 1], [1, r]], "G": g * [[r, 1], [1, 1 / r]]}
        for param, data in normalized.items():
            values = " ".join(f"{v:.15g} 0" for v in data.T.ravel())  # 2-port v1 order: 11 21 12 22
            ntwk = Network.from_string(f"# GHz {param} RI R {r}\n1 {values}\n", name="x.s2p")
            np.testing.assert_allclose(ntwk.z[0], z, err_msg=param)

    def test_v1_parameters_with_port_impedances(self):
        """Z/Y/H/G data written with `write_z0` are normalized to the impedance of each port."""
        freq = Frequency(1, 2, 2, "GHz")
        s = np.array([[0.1, 0.2j], [0.3, 0.4]]) * np.ones((2, 1, 1))
        for z0 in ([[50, 75], [50, 75]], 40 + 10j, [[50, 60 - 5j], [70 + 5j, 80]]):
            for s_def in S_DEFINITIONS:
                ntwk = Network(frequency=freq, s=s, z0=z0, s_def=s_def, name="x")
                for param in "SZYHG":
                    text = ntwk.write_touchstone(return_string=True, parameter=param, write_z0=True)
                    back = Network.from_string(text, name="x.s2p")
                    msg = f"{param} {s_def} {z0}"
                    np.testing.assert_allclose(back.z0, ntwk.z0, err_msg=msg)
                    np.testing.assert_allclose(back.s, ntwk.s, err_msg=msg)

    def test_read_zipped_touchstones(self):
        file = ZipFile(os.path.join(self.test_dir, "ntwk_zip.zip"))
        ntwk1 = Network(os.path.join(self.test_dir, "ntwk1.s2p"))
        ntwk2 = Network(os.path.join(self.test_dir, "ntwk2.s2p"))
        ntwk3 = Network(os.path.join(self.test_dir, "ntwk3.s2p"))

        read1 = read_zipped_touchstones(file, "Folder1")
        read2 = read_zipped_touchstones(file, "Folder2")
        read3 = read_zipped_touchstones(file)

        assert read1 == {"ntwk1": ntwk1}
        assert read2 == {"ntwk1": ntwk1, "ntwk2": ntwk2}
        assert read3 == {"ntwk3": ntwk3}


suite = unittest.TestLoader().loadTestsFromTestCase(TouchstoneTestCase)
unittest.TextTestRunner(verbosity=2).run(suite)
