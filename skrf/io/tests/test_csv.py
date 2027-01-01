import os
import unittest
import warnings

import numpy as np
import pytest

import skrf as rf


class AgilentCSVTestCase(unittest.TestCase):
    """
    AgilentCSVTestCase tests the IO of agilent style CSV files
    """
    def setUp(self):
        """
        Sets up the test directory and the initializes the members.
        This method gets the current file path to this file, then gets the file
        name for pna_csv_reim.csv file, then reads it in.
        """
        self.test_dir = os.path.dirname(os.path.abspath(__file__))+'/'
        self.filename = os.path.join(self.test_dir, 'pna_csv_reim.csv')
        self.acsv = rf.io.csv.AgilentCSV(self.filename)

    def test_columns(self):
        """
        This tests reading of columns from the test file.
        """
        self.assertEqual(self.acsv.columns, ['Freq(Hz)', '"A,1"(REAL)',
                                             '"A,1"(IMAG)', '"R1,1"(REAL)',
                                             '"R1,1"(IMAG)'])

    @pytest.mark.skip(reason='unicode error with carriage returns for p3 vs p2')
    def test_comments(self):
        """
        This tests reading of comment lines in the test file.
        """
        self.assertEqual(self.acsv.comments.strip('\r'), 'this is a comment\nline\n')

    def test_data(self):
        """
        This tests reading in of the data of the test file.
        """
        self.assertTrue((self.acsv.data ==
                         np.array([[750000000000, 1, 2, 3, 4],
                                    [1100000000000, 5, 6, 7,8],
                                   ])).all())

    def test_frequency(self):
        """
        This tests the reading of frequency from the test file
        """
        self.assertEqual(self.acsv.frequency, rf.Frequency(750e9, 1100e9, 2, 'hz'))

    def test_networks(self):
        """
        This tests the networks of real/imaginary data
        """
        a, r1 = self.acsv.networks
        self.assertEqual([a.name, r1.name], ['"A,1"(REAL)', '"R1,1"(REAL)'])
        np.testing.assert_allclose(a.s[:, 0, 0], [1 + 2j, 5 + 6j])
        np.testing.assert_allclose(r1.s[:, 0, 0], [3 + 4j, 7 + 8j])

    def test_scalar_networks(self):
        """
        This only tests for execution, not accuracy
        """
        a = self.acsv.scalar_networks

    def test_read_pna_csv(self):
        """
        This tests reading of a csv file written by an Agilient PNA.
        """
        with warnings.catch_warnings(record=True) as w:
            with self.assertWarns(DeprecationWarning):
                header, comment, data = rf.io.csv.read_pna_csv(self.filename)

        self.assertEqual(header, 'Freq(Hz),"A,1"(REAL),"A,1"(IMAG),"R1,1"(REAL),"R1,1"(IMAG)')
        self.assertEqual(comment, 'this is a comment\nline\n')
        self.assertTrue((data == np.array([[750000000000, 1, 2, 3, 4],
                                    [1100000000000, 5, 6, 7,8],
                                ])).all())


# three points of the PNA-X file in #1424
DB_DEG_CSV = """!CSV A.01.01
!Keysight Technologies,N5247B

BEGIN CH2_DATA
Freq(Hz),"a4/b4,3"(DB),"a4/b4,3"(DEG),"a3/b3,4"(DB),"a3/b3,4"(DEG)
63010000000,5.0816154,177.84384,-4.2256889,-170.21295
66833750000,-8.8268862,84.436195,-2.764823,-38.647018
67000000000,-10.269262,-47.705898,9.0219364,-48.406044
END
"""


@pytest.mark.parametrize("blank_lines", range(4))
def test_lines_after_end(tmp_path, blank_lines):
    """The number of lines after END does not change the data."""
    file = tmp_path / "switch_terms.csv"
    file.write_text(DB_DEG_CSV + "\n" * blank_lines)

    f = [63.01e9, 66.83375e9, 67e9]
    np.testing.assert_allclose(rf.io.csv.AgilentCSV(file).data[:, 0], f)
    with pytest.warns(DeprecationWarning):
        np.testing.assert_allclose(rf.io.csv.read_pna_csv(file)[2][:, 0], f)


@pytest.mark.filterwarnings("ignore:deprecated:DeprecationWarning")
@pytest.mark.parametrize("read", [lambda file: rf.io.csv.AgilentCSV(file).networks, rf.io.csv.pna_csv_2_ntwks])
def test_db_deg_networks(tmp_path, read):
    """Data in dB and degrees are converted to complex numbers."""
    file = tmp_path / "switch_terms.csv"
    file.write_text(DB_DEG_CSV + "\n")

    forward, reverse = read(file)
    assert forward.name == '"a4/b4,3"(DB)'
    assert reverse.name == '"a3/b3,4"(DB)'
    np.testing.assert_allclose(forward.s_db[:, 0, 0], [5.0816154, -8.8268862, -10.269262])
    np.testing.assert_allclose(forward.s_deg[:, 0, 0], [177.84384, 84.436195, -47.705898])
    np.testing.assert_allclose(reverse.s_db[:, 0, 0], [-4.2256889, -2.764823, 9.0219364])
    np.testing.assert_allclose(reverse.s_deg[:, 0, 0], [-170.21295, -38.647018, -48.406044])
