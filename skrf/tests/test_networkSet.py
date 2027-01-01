import glob
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

import skrf as rf
from skrf.networkSet import NetworkSet


class NetworkSetTestCase(unittest.TestCase):
    """
    NetworkSet class operation test case.
    """

    def setUp(self):
        """
        Initialize tests.
        """
        # Touchstone files

        rng = np.random.default_rng()
        self.test_dir = os.path.dirname(os.path.abspath(__file__)) + "/"
        self.ntwk1 = rf.Network(os.path.join(self.test_dir, "ntwk1.s2p"))
        self.ntwk2 = rf.Network(os.path.join(self.test_dir, "ntwk2.s2p"))
        self.ntwk3 = rf.Network(os.path.join(self.test_dir, "ntwk3.s2p"))
        self.ntwk4 = rf.Network(os.path.join(self.test_dir, "ntwk4.s2p"))

        # dummy networks of various frequency and port shapes
        self.freq1 = rf.Frequency(75, 110, 101, "ghz")
        self.freq2 = rf.Frequency(75, 110, 201, "ghz")
        self.ntwk_freq1_1p = rf.Network(frequency=self.freq1)
        self.ntwk_freq1_1p.s = rng.random((len(self.freq1), 1, 1))
        self.ntwk_freq1_2p = rf.Network(frequency=self.freq1)
        self.ntwk_freq1_2p.s = rng.random((len(self.freq1), 2, 2))
        self.ntwk_freq2_1p = rf.Network(frequency=self.freq2)
        self.ntwk_freq2_1p.s = rng.random((len(self.freq2), 1, 1))
        self.ntwk_freq2_2p = rf.Network(frequency=self.freq2)
        self.ntwk_freq2_2p.s = rng.random((len(self.freq2), 2, 2))

        # dummy networks with associated parameters
        # total number of different networks
        self.params = [
            {"a": 0, "X": 10, "c": "A"},
            {"a": 1, "X": 10, "c": "A"},
            {"a": 2, "X": 10, "c": "A"},
            {"a": 1, "X": 20, "c": "A"},
            {"a": 0, "X": 20, "c": "A"},
        ]
        # for write_mdif
        self.params_datatypes = {"a": "int", "X": "double", "c": "string"}

        # create M dummy networks
        self.ntwks_params = [
            rf.Network(
                frequency=self.freq1,
                s=rng.random((len(self.freq1), 2, 2)),
                name=f"ntwk_{m}",
                comment=f"ntwk_{m}",
                params=params,
            )
            for (m, params) in enumerate(self.params)
        ]

        # Test nominal
        self.ns = NetworkSet([self.ntwk1, self.ntwk2, self.ntwk3])

        # Create NetworkSet from a list of Network containing a .params dict parameters
        self.ns_params = NetworkSet(self.ntwks_params)

    def test_constructor(self):
        """
        Test the `NetworkSet()` constructor.
        """
        # NetworkSet without input parameter is an empty NetworkSet
        self.assertEqual(NetworkSet(), NetworkSet([]))

        # the required parameter must be a list
        self.assertRaises(ValueError, NetworkSet, 0)
        self.assertRaises(ValueError, NetworkSet, "wrong")
        self.assertRaises(ValueError, NetworkSet, False)

        # all elements should be of Network type
        self.assertRaises(TypeError, NetworkSet, [self.ntwk1, 0])
        self.assertRaises(TypeError, NetworkSet, [self.ntwk1, "wrong"])

        # all Networks should share the same Frequency
        self.assertRaises(ValueError, NetworkSet, [self.ntwk_freq1_1p, self.ntwk_freq2_1p])

        # all Networks should share the same number of ports
        self.assertRaises(ValueError, NetworkSet, [self.ntwk_freq1_1p, self.ntwk_freq1_2p])

        # expected situations: same number of ports and frequencies
        ntwk_set1 = NetworkSet([self.ntwk_freq1_1p, self.ntwk_freq1_1p])
        ntwk_set2 = NetworkSet([self.ntwk_freq2_1p, self.ntwk_freq2_1p])

    def test_params_with_different_keys(self):
        ntwks = [rf.Network(f=[1, 2, 3], s=[s, s, s], z0=50, params={key: 1})
                 for s, key in ((0.1, 'x'), (0.3, 'y'))]

        for ns in (NetworkSet(ntwks), NetworkSet([n[0:2] for n in ntwks])):
            self.assertIsNone(ns.coords)
            np.testing.assert_allclose(ns.mean_s.s, 0.2)

    def test_from_zip(self):
        """
        Test the `NetworkSet.from_zip()` constructor class method.
        """
        # reading a zip of touchstone
        zip_filename = os.path.join(self.test_dir, "ntwks.zip")
        ntwk_set = NetworkSet.from_zip(zip_filename)
        # reading a zip of pickled networks
        zip_filename2 = os.path.join(self.test_dir, "ntwk_pickle.zip")
        ntwk_set = NetworkSet.from_zip(zip_filename2)

    def test_from_zip_name(self):
        zip_filename = os.path.join(self.test_dir, 'ntwks.zip')
        self.assertEqual(NetworkSet.from_zip(zip_filename, name='set').name, 'set')
        self.assertEqual(NetworkSet.from_zip(zip_filename, True, 'set').name, 'set')

    def test_from_dir(self):
        """
        Test the `NetworkSet.from_dir()` constructor class method.
        """
        dir_path = os.path.join(self.test_dir, "./ntwks")
        ntwk_set = NetworkSet.from_dir(dir_path)

    def test_from_s_dict(self):
        """
        Test the `NetworkSet.from_s_dict()` constructor class method.
        """
        d = {"ntwk1": self.ntwk1.s, "ntwk2": self.ntwk2.s, "ntwk3": self.ntwk3.s}
        ntwk_set = NetworkSet.from_s_dict(d, frequency=self.ntwk1.frequency)

    def test_to_dict(self):
        """
        Test the `to_dict()` method.
        """
        d = self.ns.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(len(d), len(self.ns))
        for key, ntwk in zip(d.keys(), self.ns):
            self.assertEqual(d[key], ntwk)

    def test_to_s_dict(self):
        """
        Test the `to_s_dict()` method.
        """
        s_d = self.ns.to_s_dict()
        self.assertIsInstance(s_d, dict)
        self.assertEqual(len(s_d), len(self.ns))
        for key, ntwk in zip(s_d.keys(), self.ns):
            np.testing.assert_equal(s_d[key], ntwk.s)

    def test_copy(self):
        """
        Test the `copy()`method and the equality of two NetworkSets
        """
        copy = self.ns.copy()
        self.assertEqual(copy, self.ns)

        copy_inversed = NetworkSet([self.ntwk3, self.ntwk2, self.ntwk1])
        self.assertNotEqual(copy_inversed, self.ns)

    def test_sort(self):
        """
        Test the `sort` method.
        """
        ns_unsorted = NetworkSet([self.ntwk2, self.ntwk1, self.ntwk3])
        # not inplace sorting
        ns_sorted = ns_unsorted.sort(inplace=False)
        for idx, ntwk in enumerate(ns_sorted):
            self.assertEqual(ntwk.name, f"ntwk{idx + 1}")

        # inplace sorting
        ns_unsorted.sort()
        for idx, ntwk in enumerate(ns_unsorted):
            self.assertEqual(ntwk.name, f"ntwk{idx + 1}")

        # sorting with respect to a property
        self.ntwk1.dummy = 100
        self.ntwk2.dummy = 10
        self.ntwk3.dummy = 40
        ns_unsorted = NetworkSet([self.ntwk2, self.ntwk1, self.ntwk3])
        ns_unsorted.sort(key=lambda x: x.dummy)  # dummy -> 10, 40, 100
        self.assertEqual(ns_unsorted, NetworkSet([self.ntwk2, self.ntwk3, self.ntwk1]))

    def test_rand(self):
        members = [self.ntwk1, self.ntwk2, self.ntwk3]
        ns = NetworkSet(members)
        self.assertIn(ns.rand(), members)
        sample = ns.rand(50, rng=np.random.default_rng(0))
        self.assertEqual(len(sample), 50)
        self.assertEqual({n.name for n in sample}, {n.name for n in members})

    def test_filter(self):
        """
        Test the `filter` method.
        """
        ns_unfiltered = NetworkSet([self.ntwk2, self.ntwk1, self.ntwk3])
        ns_filtered = ns_unfiltered.filter("ntwk2")
        self.assertEqual(len(ns_filtered), 1)
        self.assertEqual(ns_filtered[0], self.ntwk2)

    def test_scalar_mat(self):
        """
        Test the `scalar_mat` method.
        """
        mat = self.ns.scalar_mat()
        # check the resulting shape
        self.assertEqual(mat.shape, (len(self.ns[0].f), len(self.ns), 2 * self.ns[0].nports ** 2))

    def test_inv(self):
        """
        Test the `inv` method.
        """
        ns_inverted = self.ns.inv
        for ntwk, ntwk_inv in zip(self.ns, ns_inverted):
            self.assertEqual(ntwk.inv, ntwk_inv)

    def test_write(self):
        """
        Test the `write` method.
        """
        ns = self.ns.copy()
        # should fail if no name is given to the NetworkSet or not filename
        self.assertRaises(ValueError, ns.write)
        with tempfile.TemporaryDirectory() as tempdir:
            ns.write(file=os.path.join(tempdir, "testing.ns"))

            # Networks with params, and slices of them
            for ns in (self.ns_params, NetworkSet([ntwk[0:2] for ntwk in self.ns_params])):
                file = os.path.join(tempdir, "params.ns")
                ns.write(file=file)
                ns_read = rf.io.read(file)
                self.assertEqual(ns_read, ns)
                self.assertEqual(ns_read.params_values, ns.params_values)

    def test_read_in_new_session(self):
        """
        Test that a set has the generated methods if it is the first one of a session.
        """
        code = ("import sys, skrf as rf; ns = rf.io.read(sys.argv[1]); "
                "ns.mean_s, ns.std_s, ns.plot_s_db, ns ** ns[0]")
        with tempfile.TemporaryDirectory() as tempdir:
            file = os.path.join(tempdir, "testing.ns")
            self.ns.write(file=file)
            subprocess.run([sys.executable, "-c", code, file], check=True)

    def test_write_spreadsheet(self):
        """
        Test the `write_spreadsheet` method.
        """
        pytest.importorskip("openpyxl")
        ns = self.ns.copy()
        # should fail if not NetworkSet.name attribute exist
        self.assertRaises(ValueError, ns.write_spreadsheet)
        # passing a name
        ns.name = "testing"

        with tempfile.TemporaryDirectory() as tempdir:
            #ns.write_spreadsheet()  # write 'testing.xlsx'
            # passing a filename
            ns.write_spreadsheet(file_name=os.path.join(tempdir, "testing2.xlsx"))
            # Using pathlib
            ns.write_spreadsheet(file_name=Path(tempdir) / "testing3.xlsx")
            self.assertEqual(sorted(os.listdir(tempdir)), ["testing2.xlsx", "testing3.xlsx"])

    def test_ntwk_attr_2_df(self):
        """
        Test the `ntwk_attr_2_df` method.
        """
        df = self.ns.ntwk_attr_2_df("s_db", m=1, n=0)

    def test_2_df(self):
        """
        Test the `to_dataframe` method.
        """

        # Raises a ValueError since the networks have no parameters
        self.assertRaises(ValueError, self.ns.to_dataframe)

        df = self.ns_params.to_dataframe()

    def test_interpolate_from_network(self):
        """
        Test the `interpolate_from_network` method.

        """
        param = [1, 2, 3]
        x0 = 1.5
        interp_ntwk = self.ns.interpolate_from_network(param, x0)

    def test_has_params(self):
        """Test the .has_params() method"""
        # all params have been set
        self.assertTrue(self.ns_params.has_params())

        # at least one params property is None (>=v0.21.0)
        self.assertFalse(self.ns.has_params())

        # at least one params property does not exist (<v0.21.0)
        ns_wo_params = self.ns.copy()
        for ntwk in ns_wo_params:
            delattr(ntwk, "params")
        self.assertFalse(ns_wo_params.has_params())

        # some params do not have the same length
        ns_wo_all_same_params_length = self.ns_params.copy()
        ns_wo_all_same_params_length[0].params = {"a": 0, "c": "A"}
        self.assertFalse(ns_wo_params.has_params())
        ns_wo_all_same_params_length[0].params = {"a": 0, "b": 10, "c": "A", "d": "hu ho"}
        self.assertFalse(ns_wo_params.has_params())

        # not all keys of the params are the same
        ns_params_diff_keys = self.ns_params.copy()
        ns_params_diff_keys[0].params = {"X": 0, "Y": 10, "Z": "A"}
        self.assertFalse(ns_params_diff_keys.has_params())

    def test_dims_param(self):
        """Tests associated to the .dims parameter"""
        from collections import Counter

        # unassigned params NetworkSet
        self.assertEqual(Counter(self.ns.dims), Counter(None))
        # assigned params
        expected_dims = self.params[0].keys()
        self.assertEqual(Counter(self.ns_params.dims), Counter(expected_dims))

    def test_coords_param(self):
        """Tests associated to the .coords parameter"""
        from collections import Counter

        # unassigned params NetworkSet
        self.assertEqual(Counter(self.ns.coords), Counter(None))

        # assigned params
        # get a dict of unique values for each param
        expected_coords = {p: [] for p in self.params[0]}
        for params in self.params:
            for p in expected_coords.keys():
                expected_coords[p].append(params[p])
        for p in expected_coords.keys():
            expected_coords[p] = list(set(expected_coords[p]))

        self.assertEqual(Counter(self.ns_params.coords), Counter(expected_coords))

    def test_params_param(self):
        """Test the params property"""
        self.assertEqual(self.ns_params.params, list(self.ns_params.dims))
        self.assertEqual(self.ns.params, [])

    def test_sel(self):
        """Tests associated to the .sel method"""
        # passing nothing or empty dict returns the complete NetworkSet
        self.assertEqual(self.ns_params.sel(), self.ns_params)
        self.assertEqual(self.ns_params.sel({}), self.ns_params)

        # should pass a dictionary
        self.assertRaises(TypeError, self.ns_params.sel, "wrong")
        self.assertRaises(TypeError, self.ns_params.sel, 1)

        # searching for a parameter which do not exist returns empty networkset
        self.assertEqual(self.ns.sel({"a": 1}), NetworkSet())
        self.assertEqual(self.ns_params.sel({"ho ho": 1}), NetworkSet())
        self.assertEqual(self.ns_params.sel({"a": 10}), NetworkSet())

        # there is two times the param key/value 'a':1
        self.assertEqual(len(self.ns_params.sel({"a": 1})), 2)
        # Iterable values
        self.assertEqual(len(self.ns_params.sel({"a": [0, 1]})), 4)
        self.assertEqual(len(self.ns_params.sel({"a": range(0, 2)})), 4)
        # Multiple parameters
        self.assertEqual(len(self.ns_params.sel({"a": 0, "X": [10, 20]})), 2)
        self.assertEqual(len(self.ns_params.sel({"a": [0, 1], "X": [10, 20]})), 4)

    def test_sel_string_value(self):
        """A string value matches whole parameter values, not substrings."""
        ns = NetworkSet([rf.Network(f=[1], s=[0], z0=50, name=lot, params={"lot": lot})
                         for lot in ["A1", "A", "A10"]])
        self.assertEqual([n.name for n in ns.sel({"lot": "A10"})], ["A10"])
        self.assertEqual([n.name for n in ns.sel({"lot": ["A", "A1"]})], ["A1", "A"])

    def test_interpolate_from_params(self):
        """Tests associated to the .interpolate_from_params method"""
        ## error handling
        # param does not exist
        self.assertRaises(ValueError, self.ns_params.interpolate_from_params, "duh!", 0)
        # param values should be bounded by bounded by existing param values
        self.assertRaises(ValueError, self.ns_params.interpolate_from_params, "a", -1, {"X": 10})
        self.assertRaises(ValueError, self.ns_params.interpolate_from_params, "a", 100, {"X": 10})
        # cannot interpolate string-valued param
        self.assertRaises(ValueError, self.ns_params.interpolate_from_params, "c", "duh!", {"X": 10})
        # ambiguity: could interpolate a for X=10 or X=20...
        self.assertRaises(ValueError, self.ns_params.interpolate_from_params, "a", 0.5)

        ## working cases
        # returns a Network ?
        self.assertIsInstance(self.ns_params.interpolate_from_params("a", 0.5, {"X": 10}), rf.Network)

        # test interpolated values
        f1 = rf.Frequency(1, 1, 1, unit="GHz")
        ntwk0 = rf.Network(frequency=f1, s=[[0]], params={"s": 0})
        ntwk1 = rf.Network(frequency=f1, s=[[1]], params={"s": 1})
        ns2 = NetworkSet([ntwk0, ntwk1])
        self.assertTrue(np.all(ns2.interpolate_from_params("s", 0.3).s == 0.3))
        # the lowest and highest parameter values are not out of bounds
        self.assertTrue(np.all(ns2.interpolate_from_params("s", 0).s == 0))
        self.assertTrue(np.all(ns2.interpolate_from_params("s", 1).s == 1))
        # one Network is not enough to interpolate from
        with self.assertRaises(ValueError):
            NetworkSet([ntwk0]).interpolate_from_params("s", 0)

    def test_interpolate_from_params_duplicated_values(self):
        """Duplicated parameter values in interpolate_from_params (#999)"""
        f1 = rf.Frequency(1, 1, 1, unit="GHz")

        def ntwk(s_val, param_val):
            return rf.Network(frequency=f1, s=[[s_val]], params={"s": param_val})

        # duplicated value 1: two Networks share it, so there is no
        # unique Network to interpolate from at that value: a ValueError
        # is raised for every interpolation kind, asking the user to
        # aggregate the Networks sharing a value first
        ns = NetworkSet([ntwk(0.0, 0), ntwk(0.6, 1), ntwk(1.4, 1), ntwk(2.0, 2)])
        for kind in ("linear", "quadratic", "cubic"):
            with self.assertRaises(ValueError) as cm:
                ns.interpolate_from_params("s", 0.5, interp_kind=kind)
            self.assertIn("Duplicated values", str(cm.exception))

        # example of issue #999: duplicated values in a larger NetworkSet.
        # This used to raise "ValueError: x and y arrays must be equal in
        # length along interpolation axis" from deep inside the
        # interpolation; it now raises an explicit error naming the
        # duplicated values
        vals = [1, 2, 2, 3, 4, 20, 50, 100]
        ns_issue = NetworkSet([ntwk(float(v), v) for v in vals])
        with self.assertRaises(ValueError) as cm:
            ns_issue.interpolate_from_params("s", 5.0)
        self.assertIn("[2]", str(cm.exception))

        # unordered (but unique) parameter values must stay paired with
        # their own Network
        ns_unordered = NetworkSet([ntwk(v, v) for v in (3.0, 1.0, 4.0, 2.0)])
        interp = ns_unordered.interpolate_from_params("s", 1.5)
        np.testing.assert_allclose(interp.s, 1.5)

    def test_interpolate_from_params_ambiguity_and_selection(self):
        """Ambiguity check, empty selection and sel-path pairing (#999)"""
        f1 = rf.Frequency(1, 1, 1, unit="GHz")

        def ntwk(s_val, **params):
            return rf.Network(frequency=f1, s=[[s_val]], params=params)

        # another parameter taking several values in the selection makes
        # the interpolation ambiguous, even if it co-varies one-to-one
        # with the interpolated parameter (b = 2*a here)
        ns_covary = NetworkSet([ntwk(float(v), a=v, b=2 * v) for v in (0, 1, 2, 3)])
        with self.assertRaises(ValueError) as cm:
            ns_covary.interpolate_from_params("a", 1.5)
        self.assertIn("Ambiguous interpolation", str(cm.exception))

        # a sub_params combination matching no Network (each value exists
        # on its own, but never together) raises an explicit ValueError
        ns_empty = NetworkSet([ntwk(0.0, a=0, X=10), ntwk(1.0, a=1, X=20),
                               ntwk(2.0, a=2, X=10)])
        with self.assertRaises(ValueError) as cm:
            ns_empty.interpolate_from_params("a", 0.5, {"a": 0, "X": 20})
        self.assertEqual(str(cm.exception),
                         'No Network matches the passed sub-parameters.')

        # the number of values must satisfy the point requirement of the
        # interpolation kind: two values are not enough for
        # quadratic/cubic (the error is raised by scipy's interp1d),
        # while linear interpolation works
        ns_few = NetworkSet([ntwk(1.0, s=1), ntwk(2.0, s=2)])
        for kind in ("quadratic", "cubic"):
            with self.assertRaises(ValueError):
                ns_few.interpolate_from_params("s", 1.5, interp_kind=kind)
        interp = ns_few.interpolate_from_params("s", 1.5)
        np.testing.assert_allclose(interp.s, 1.5)

        # filtering with sub_params first: the remaining parameter values,
        # stored unordered, must stay paired with their own Network
        ns_sel_unord = NetworkSet([
            ntwk(3.0, a=3.0, X=10),
            ntwk(99.0, a=4.0, X=20),  # removed by the filter
            ntwk(1.0, a=1.0, X=10),
            ntwk(2.0, a=2.0, X=10),
            ntwk(0.0, a=0.0, X=10),
        ])
        interp = ns_sel_unord.interpolate_from_params("a", 1.5, {"X": 10})
        np.testing.assert_allclose(interp.s, 1.5)

        # filtering first, with duplicated values left after the filter:
        # the duplicated check applies to the selected Networks, so this
        # raises (the Network filtered out, with a=1 and X=20, does not
        # make the selection any less duplicated)
        ns_sel_dup = NetworkSet([
            ntwk(0.0, a=0.0, X=10),
            ntwk(100.0, a=1.0, X=20),  # same a, filtered out
            ntwk(0.6, a=1.0, X=10),
            ntwk(1.4, a=1.0, X=10),
            ntwk(2.0, a=2.0, X=10),
        ])
        with self.assertRaises(ValueError) as cm:
            ns_sel_dup.interpolate_from_params("a", 0.5, {"X": 10})
        self.assertIn("Duplicated values", str(cm.exception))

    def test_params_values(self):
        """Test the dictionary containing all parameters names and values"""
        # returns None when no parameters are defined in a NetworkSet
        self.assertEqual(self.ns.params_values, None)
        # return a dict when parameters have been defined
        self.assertIsInstance(self.ns_params.params_values, dict)

        values = self.ns_params.params_values
        for idx, ntwk in enumerate(self.ns_params):
            for key in ntwk.params:
                self.assertEqual(values[key][idx], ntwk.params[key])

    def test_from_mdif(self):
        """Create NetworkSets from MDIF files"""
        mdif_files = glob.glob(self.test_dir + "../io/tests/MDIF_CITI_MDL/test_*.mdf")
        for mdif_file in mdif_files:
            print(mdif_file)
            self.assertIsInstance(NetworkSet.from_mdif(mdif_file), NetworkSet)

            # With Path objects
            self.assertIsInstance(NetworkSet.from_mdif(Path(mdif_file)), NetworkSet)

    def test_to_mdif(self):
        """Test is NetworkSet are equal after writing and reading to MDIF"""
        with tempfile.TemporaryDirectory() as tempdir:
            test_file = Path(tempdir) / "networkset.mdif"

            # With and without Path objects
            for func in (str, Path):
                # without parameters
                self.ns.write_mdif(func(test_file))
                ns = NetworkSet.from_mdif(func(test_file))
                self.assertEqual(ns, self.ns)

                # with parameters but without passing explicitly the values
                self.ns_params.write_mdif(func(test_file))
                ns_params = NetworkSet.from_mdif(func(test_file))
                self.assertEqual(ns_params, self.ns_params)

                # with parameters and passing explicitly values but not types
                self.ns_params.write_mdif(func(test_file), values=self.ns_params.params_values)
                ns_params = NetworkSet.from_mdif(func(test_file))
                self.assertEqual(ns_params, self.ns_params)

                # with parameters and passing explicitly types but not values
                self.ns_params.write_mdif(func(test_file), data_types=self.ns_params.params_types)
                ns_params = NetworkSet.from_mdif(func(test_file))
                self.assertEqual(ns_params, self.ns_params)

                # with parameters and passing explicitly values and types
                self.ns_params.write_mdif(
                    func(test_file), values=self.ns_params.params_values, data_types=self.ns_params.params_types
                )
                ns_params = NetworkSet.from_mdif(func(test_file))
                self.assertEqual(ns_params, self.ns_params)

                # with parameters and passing explicitly values but not types and ads_compatible
                self.ns_params.write_mdif(func(test_file), values=self.ns_params.params_values, ads_compatible=True)
                ns_params = NetworkSet.from_mdif(func(test_file))
                self.assertEqual(ns_params, self.ns_params)

                # with parameters and passing explicitly types but not values and ads_compatible
                self.ns_params.write_mdif(func(test_file), data_types=self.ns_params.params_types, ads_compatible=True)
                ns_params = NetworkSet.from_mdif(func(test_file))
                self.assertEqual(ns_params, self.ns_params)

                # with parameters and passing explicitly values and types and ads_compatible
                self.ns_params.write_mdif(
                    func(test_file),
                    values=self.ns_params.params_values,
                    data_types=self.ns_params.params_types,
                    ads_compatible=True,
                )
                ns_params = NetworkSet.from_mdif(func(test_file))
                self.assertEqual(ns_params, self.ns_params)

    def test_from_citi(self):
        """Create NetworkSets from CITI files"""
        citi_files = glob.glob(self.test_dir + "../io/tests/MDIF_CITI_MDL/test_*.cti")
        for citi_file in citi_files:
            print(citi_file)
            self.assertIsInstance(NetworkSet.from_citi(citi_file), NetworkSet)

            # With Path object
            self.assertIsInstance(NetworkSet.from_citi(Path(citi_file)), NetworkSet)


@pytest.mark.parametrize(
    ("values", "data_type", "code"),
    [
        ((1, 2), "int", 0),
        ((1.5, 2.5), "double", 1),
        ((1.0, 2.0), "double", 1),
        ((1, 2.5), "double", 1),
        ((1, "text"), "string", 2),
        ((True, False), "string", 2),
        ((np.int64(1), np.float32(1.1)), "double", 1),
        (("1", "2"), "int", 0),
        (("1", "2.5"), "double", 1),
    ],
)
def test_mdif_stored_param_types(tmp_path, values, data_type, code):
    ns = NetworkSet([
        rf.Network(f=[1], s=[0], name=str(i), params={"R": value})
        for i, value in enumerate(values)
    ])
    assert ns.params_types == {"R": data_type}

    path = tmp_path / "params.mdf"
    ns.write_mdif(path, ads_compatible=False)
    lines = path.read_text(encoding="utf-8").splitlines()
    written_values = [f'"{value}"' if data_type == "string" else f"{value}" for value in values]
    assert [line for line in lines if line.startswith("VAR ")] == [
        f"VAR R({code}) = {value}" for value in written_values
    ]


@pytest.mark.parametrize(
    ("stored", "values", "code"),
    [
        ((1, 2), (1.5, 2.5), 1),
        ((1.5, 2.5), (1, 2), 0),
    ],
)
def test_mdif_explicit_value_types(tmp_path, stored, values, code):
    ns = NetworkSet([
        rf.Network(f=[1], s=[0], name=str(i), params={"R": value})
        for i, value in enumerate(stored)
    ])
    path = tmp_path / "params.mdf"
    ns.write_mdif(path, values={"R": [*values, "unused"]}, ads_compatible=False)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if line.startswith("VAR ")] == [f"VAR R({code}) = {value}" for value in values]


@pytest.mark.parametrize("values", [None, {"name": ["1", "2.5"]}, {"name": ["1", "2.5", 3]}])
def test_mdif_numeric_network_names(tmp_path, values):
    ns = NetworkSet([rf.Network(f=[1], s=[0], name=name) for name in ("1", "2.5")])
    path = tmp_path / "names.mdf"
    ns.write_mdif(path, values=values, ads_compatible=False)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if line.startswith("VAR ")] == ['VAR name(2) = "1"', 'VAR name(2) = "2.5"']
    assert [ntwk.params["name"] for ntwk in NetworkSet.from_mdif(path)] == ["1", "2.5"]


@pytest.mark.parametrize("params", [None, {"R": 1}])
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"values": {"name": [1.5, 2.5]}}, ["VAR name = 1.5", "VAR name = 2.5"]),
        ({"values": {"name": [1.5, 2.5]}, "ads_compatible": False}, ["VAR name(1) = 1.5", "VAR name(1) = 2.5"]),
        ({"values": {"label": ["low", "high"]}}, ['VAR label = "low"', 'VAR label = "high"']),
        ({"values": {"label": ['"low"', '"high"']}}, ['VAR label = "low"', 'VAR label = "high"']),
        ({"values": {"label": ["low", "high"]}, "data_types": {"label": "double"}},
         ["VAR label = low", "VAR label = high"]),
    ],
)
def test_mdif_explicit_values_do_not_depend_on_stored_params(tmp_path, params, kwargs, expected):
    ns = NetworkSet([rf.Network(f=[1], s=[0], name=name, params=params) for name in "ab"])
    path = tmp_path / "values.mdf"
    ns.write_mdif(path, **kwargs)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if line.startswith("VAR ")] == expected


@pytest.mark.parametrize("file_type", ["csv", "html"])
def test_write_spreadsheet_file_type(tmp_path, monkeypatch, file_type):
    """For csv and html, each network is written to its own file, named after the network."""
    test_dir = Path(__file__).parent
    ns = NetworkSet([rf.Network(test_dir / f"ntwk{k}.s2p") for k in (1, 2, 3)], name="testing")
    monkeypatch.chdir(tmp_path)

    ns.write_spreadsheet(file_type=file_type)

    assert sorted(p.name for p in tmp_path.iterdir()) == [f"ntwk{k}.{file_type}" for k in (1, 2, 3)]


suite = unittest.TestLoader().loadTestsFromTestCase(NetworkSetTestCase)
unittest.TextTestRunner(verbosity=2).run(suite)
