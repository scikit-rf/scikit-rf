import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

import skrf as rf
from skrf.io import Touchstone
from skrf.io.general import network_2_dataframe


class IOTestCase(unittest.TestCase):
    """
    """
    def setUp(self):
        """
        """
        self.test_dir = os.path.dirname(os.path.abspath(__file__))+'/'
        self.hfss_oneport_file = os.path.join(self.test_dir, 'hfss_oneport.s1p')
        self.hfss_twoport_file = os.path.join(self.test_dir, 'hfss_twoport.s2p')
        self.ntwk1 = rf.Network(os.path.join(self.test_dir, 'ntwk1.s2p'))
        self.ntwk2 = rf.Network(os.path.join(self.test_dir, 'ntwk2.s2p'))
        self.ntwk3 = rf.Network(os.path.join(self.test_dir, 'ntwk3.s2p'))
        self.short = rf.Network(os.path.join(self.test_dir, 'short.s1p'))
        self.match = rf.Network(os.path.join(self.test_dir, 'match.s1p'))
        self.open = rf.Network(os.path.join(self.test_dir, 'open.s1p'))
        self.ntwk_comments_file = os.path.join(self.test_dir, 'comments.s3p')
        self.test_files = [os.path.join(self.test_dir, test_file) for test_file in ['ntwk1.s2p', 'ntwk2.s2p']]
        self.embeding_network= rf.Network(os.path.join(self.test_dir, 'embedingNetwork.s2p'))
        self.freq = rf.Frequency(75, 110, 101, unit='GHz')

    def read_write(self,obj):
        """
        function to test write/read equivalence for an obj which has
        __eq__ defined
        """
        with tempfile.TemporaryDirectory() as tempdir:
             rf.io.write(os.path.join(tempdir, 'pickle.p'), obj)
             self.assertEqual(rf.io.read(os.path.join(tempdir, 'pickle.p')), obj)


    def test_read_all(self):
        rf.io.read_all(self.test_dir)

    def test_read_all_files(self):
        rf.io.read_all(files=self.test_files)

    def test_save_sesh(self):
        a=self.ntwk1
        b=self.ntwk2
        c=self.ntwk3
        with tempfile.TemporaryDirectory() as tempdir:
            rf.io.general.save_sesh(locals(), os.path.join(tempdir, 'pickle.p'))

    def test_write_all_dict(self):
        d = dict(a=self.ntwk1, b=self.ntwk2,   c=self.ntwk3)
        with tempfile.TemporaryDirectory() as tempdir:
            rf.io.write_all(d, dir=tempdir)


    def test_readwrite_network(self):
        self.read_write(self.ntwk1)

    def test_readwrite_list_of_network(self):
        self.read_write([self.ntwk1, self.ntwk2])

    def test_readwrite_networkSet(self):
        """
        test_readwrite_networkSet
        TODO: need __eq__ method for NetworkSet
        This doesn't test equality between  read/write, because there is no
        __eq__ test for NetworkSet. it only tests for other errors
        """
        with tempfile.TemporaryDirectory() as tempdir:
            rf.io.write(os.path.join(tempdir, 'pickle.p'), rf.networkSet.NetworkSet([self.ntwk1, self.ntwk2]))
            rf.io.read(os.path.join(tempdir, 'pickle.p'))
        #self.assertEqual(rf.io.read(self.pickle_file), rf.networkSet.NetworkSet([self.ntwk1, self.ntwk2])

    def test_readwrite_path(self):
        with tempfile.TemporaryDirectory() as tempdir:
            path = Path(tempdir) / 'ntwk'
            self.ntwk1.write(path)
            self.assertEqual(rf.io.read(path.with_suffix('.ntwk')), self.ntwk1)

    def test_readwrite_frequency(self):
        freq = rf.Frequency(1,10,10,'ghz')
        self.read_write(freq)

    def test_readwrite_calibration(self):
        ideals, measured = [], []
        std_list = [self.short, self.match,self.open]

        for ntwk in std_list:
            ideals.append(ntwk)
            measured.append(self.embeding_network ** ntwk)

        cal = rf.calibration.Calibration(\
                ideals = ideals,\
                measured = measured,\
                type = 'one port',\
                is_reciprocal = True,\
                )

        original = cal
        with tempfile.TemporaryDirectory() as tempdir:
            rf.io.write(os.path.join(tempdir, 'pickle.p'), original)
            unpickled = rf.io.read(os.path.join(tempdir, 'pickle.p'))
        # TODO: this test should be more extensive
        self.assertEqual(original.ideals, unpickled.ideals)
        self.assertEqual(original.measured, unpickled.measured)

    def test_readwrite_media(self):
        a_media = rf.media.DefinedGammaZ0(
            frequency = self.freq,
            gamma = 1j*np.ones(101) ,
            z0 =  50*np.ones(101),
            )
        self.read_write(a_media)
    @unittest.skip
    def test_readwrite_media_func_propgamma(self):
        a_media = rf.media.Media(
            frequency = self.freq,
            propagation_constant = lambda :1j ,
            characteristic_impedance =  lambda :50,
            )
        self.read_write(a_media)
    @unittest.skip
    def test_readwrite_RectangularWaveguide(self):
        a_media = rf.media.RectangularWaveguide(
            frequency = self.freq,
            a=100*rf.constants.mil,
            z0=50,
            )
        self.read_write(a_media)
    @unittest.skip
    def test_readwrite_DistributedCircuit(self):
        one = np.ones(self.freq.npoints)
        a_media = rf.media.DistributedCircuit(
            frequency = self.freq,
            R=1e5*one, G=1*one, I=1e-6*one, C=8e-12*one
            )
        self.read_write(a_media)
    @unittest.skip
    def test_readwrite_Freespace(self):
        a_media = rf.media.Freespace(
            frequency = self.freq,
            )
        self.read_write(a_media)

    def test_snp_json_roundtrip(self):
        """
        Tests if snp object saved to json and reloaded is still the same.
        """
        given = self.ntwk1
        actual = rf.io.general.from_json_string(rf.io.general.to_json_string(given))
        self.assertEqual(actual, given)
        self.assertEqual(actual.frequency, given.frequency)
        self.assertEqual(actual.name, given.name)
        self.assertEqual(actual.comments, given.comments)
        self.assertEqual(actual.z0.tolist(), given.z0.tolist())
        self.assertEqual(actual.port_names, given.port_names)
        self.assertEqual(actual.variables, given.variables)

    def test_json_roundtrip_network_built_in_code(self):
        given = rf.media.DefinedGammaZ0(self.freq).line(30, 'deg', name='line')
        actual = rf.io.general.from_json_string(rf.io.general.to_json_string(given))
        self.assertEqual(actual, given)
        self.assertEqual(actual.name, given.name)

    def test_json_roundtrip_s_def(self):
        given = rf.Network(frequency=self.freq, s=np.full((len(self.freq), 2, 2), 0.2 + 0.1j),
                           z0=[20 + 10j, 50], s_def='pseudo')
        actual = rf.io.general.from_json_string(rf.io.general.to_json_string(given))
        self.assertEqual(actual.s_def, 'pseudo')
        np.testing.assert_allclose(actual.z, given.z)

    def test_json_roundtrip_noise(self):
        given = rf.Network(frequency=rf.Frequency(1, 4, 4, unit='GHz'), s=np.zeros((4, 2, 2)),
                           noise_interp_kind='nearest', noise_fill_value=1+2j)
        given.set_noise_a(rf.Frequency(1500, 3500, 2, unit='MHz'), nfmin_db=[1, 2], gamma_opt=0.2j, rn=5)

        actual = rf.io.general.from_json_string(rf.io.general.to_json_string(given))

        self.assertTrue(actual.noisy)
        self.assertEqual(actual.noise_freq, given.noise_freq)
        self.assertEqual(actual.noise_freq.unit, given.noise_freq.unit)
        np.testing.assert_array_equal(actual.noise, given.noise)
        np.testing.assert_array_equal(actual.n, given.n)

    def test_json_roundtrip_real_noise(self):
        given = rf.Network(frequency=self.freq, s=np.zeros((len(self.freq), 2, 2)))
        given.noise_freq = rf.Frequency.from_f([90], unit='GHz')
        given.noise = np.eye(2)[None, :, :]

        actual = rf.io.general.from_json_string(rf.io.general.to_json_string(given))

        np.testing.assert_array_equal(actual.noise, given.noise)

    def test_touchstone_get_comment_variables(self):
        """
        Tests if comments are parsed correctly with get_comment_variables() method.
        """

        given = {'p1': ('.03', ''), 'p2': ('0.03', ''), 'p3': ('100', ''), 'p4': ('2.5', 'um')}
        actual = Touchstone(self.ntwk_comments_file).get_comment_variables()
        self.assertEqual(given, actual)

    def test_network_2_dataframe_equal(self):
        df_method = self.ntwk1.to_dataframe()
        df_function = network_2_dataframe(self.ntwk1)

        assert df_method.equals(df_function)

    def test_network_2_dataframe_columns(self):
        s = np.random.default_rng().standard_normal((1, 11, 11))
        f = [1]
        netw = rf.Network(s=s, f=f)

        df = netw.to_dataframe()
        assert s.size == df.values.size
        assert "s_db 1_11" in df.columns
        assert "s_db 11_1" in df.columns

    def test_network_2_dataframe_port_sep(self):
        for port_sep in ["", "_", ","]:
            df = self.ntwk1.to_dataframe(port_sep=port_sep)

            assert len(df.columns == self.ntwk1.nports ** 2)
            assert f"s_db 2{port_sep}1" in df.columns

    def test_network_2_dataframe_port_sep_auto(self):
        f = [1]
        for ports in [1, 2, 4, 8, 10, 11, 16]:
            s = np.random.default_rng().standard_normal((1, ports, ports))
            netw = rf.Network(s=s, f=f)

            df = netw.to_dataframe()

            if ports <= 10:
                assert "s_db 11" in df.columns
            else:
                assert "s_db 1_1" in df.columns


@pytest.mark.parametrize("file_type, extension", [("csv", "csv"), ("html", "html"), ("excel", "xlsx")])
def test_network_2_spreadsheet_file_types(tmp_path, monkeypatch, file_type, extension):
    """Each documented file type can be written, by default to a file named after the network."""
    if file_type == "excel":
        pytest.importorskip("openpyxl")
    ntwk = rf.Network(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ntwk1.s2p"))
    monkeypatch.chdir(tmp_path)

    ntwk.write_spreadsheet(file_type=file_type)

    assert [p.name for p in tmp_path.iterdir()] == [f"ntwk1.{extension}"]


def test_network_2_spreadsheet_frequency_label(tmp_path):
    """The frequency column is labelled with its unit."""
    ntwk = rf.Network(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ntwk1.s2p"))

    ntwk.write_spreadsheet(file_name=tmp_path / "ntwk1.csv", file_type="csv", form="ri")
    header = (tmp_path / "ntwk1.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    data = np.loadtxt(tmp_path / "ntwk1.csv", delimiter=",", skiprows=1)
    assert header[0] == "Freq(GHz)"
    np.testing.assert_allclose(data[:, 0], ntwk.frequency.f_scaled)
    np.testing.assert_allclose(data[:, header.index("S21 Real")], ntwk.s_re[:, 1, 0])
    np.testing.assert_allclose(data[:, header.index("S21 Imag")], ntwk.s_im[:, 1, 0])

    ntwk.write_spreadsheet(file_name=tmp_path / "ntwk1.html", file_type="html")
    assert "Freq(GHz)" in (tmp_path / "ntwk1.html").read_text(encoding="utf-8")
