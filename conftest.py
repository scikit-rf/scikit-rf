"""Configuration of the docstring examples, which scipy-doctest runs as a part of the test suite."""
from __future__ import annotations

import shutil
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy_doctest.conftest import dt_config
from scipy_doctest.impl import DTChecker

import skrf as rf

PACKAGE_DIR = Path(rf.__file__).parent

# It needs bokeh, which is not among the dependencies
collect_ignore = ["skrf/notebook"]

# Files that the examples can read, and the files in the repository that they are copies of.
COPIED_FILES = {
    **dict.fromkeys(
        ["DUT.s2p", "my_file.s2p", "my_ntwk.s2p", "myfile.s2p", "network.s2p", "ntwk1.s2p", "ntwkA.s2p", "ntwkB.s2p"],
        "data/ntwk1.s2p",
    ),
    "2xthru.s2p": "calibration/tests/deembed/s2xthru.s2p",
    "f-dut-f.s2p": "calibration/tests/deembed/fdf.s2p",
    "full_ckt.s2p": "calibration/tests/deembed/deemb_ind.s2p",
    "open_ckt.s2p": "calibration/tests/deembed/deemb_open.s2p",
    "short_ckt.s2p": "calibration/tests/deembed/deemb_short.s2p",
    "thru_ckt.s2p": "calibration/tests/deembed/deemb_thru3.s2p",
    "network.cti": "io/tests/MDIF_CITI_MDL/test_2p_citi.cti",
    "network.mdf": "io/tests/MDIF_CITI_MDL/test_2p_gmdif.mdf",
    "ntwks.zip": "tests/ntwks.zip",
    "fet.s2p": "tests/fet.s2p",
    "ntwk_noise.s2p": "tests/ntwk_noise.s2p",
    "hfss_twoport.s2p": "tests/hfss_twoport.s2p",
}

# Files needed by examples that read a whole directory and do not mention the file names.
DIRECTORY_FILES = {
    "skrf.io.general.load_all_touchstones": ["bias 10v.s1p", "bias 20v.s1p"],
    "skrf.networkSet.NetworkSet.from_dir": ["bias 5v.s1p", "bias 10v.s1p"],
    "skrf.networkSet.getset": ["bias 5v.s1p", "bias 10v.s1p"],
}


def lossy_star(media: rf.media.Media, nports: int, length: float) -> rf.Network:
    """Return a Network with an attenuator and a mismatched line between each port and a common node."""
    branch = media.attenuator(-3) ** media.line(length, "mm", z0=90)
    ntwk = media.splitter(nports)
    for port in range(nports):
        ntwk = rf.network.connect(ntwk, port, branch, 1)  # connecting a 2-port keeps the port order
    return ntwk


def generated_files() -> dict[str, rf.Network]:
    """Return the simulated Networks that the examples can read, by file name."""
    media = rf.media.Freespace(rf.Frequency(1, 40, 79, "GHz"), ep_r=4, z0_port=50, z0_override=50)
    short, open_, load = media.short(), media.open(), media.match()
    offset_short = media.delay_short(1, "mm")
    error_box = media.line(3, "mm") ** media.shunt_capacitor(20e-15)
    line, delay = media.line(1, "mm"), media.line(5, "mm")
    ntwk1 = rf.Network(PACKAGE_DIR / COPIED_FILES["ntwk1.s2p"])
    four_port = rf.network.concat_ports([ntwk1, ntwk1])
    thru = rf.Network(PACKAGE_DIR / COPIED_FILES["2xthru.s2p"])
    fixture_dut = rf.Network(PACKAGE_DIR / COPIED_FILES["f-dut-f.s2p"])
    # The modes have to differ in the modal de-embedding
    fixture_media = rf.media.DefinedGammaZ0(thru.frequency, z0=50)
    extensions = [fixture_media.line(length, "mm") for length in (0, 1, 2)]

    files = {
        "dut.s2p": delay, "line.s2p": line, "line1.s2p": media.thru(), "line2.s2p": line, "line3.s2p": delay,
        "thru.s2p": media.thru(), "reflect.s2p": rf.network.two_port_reflect(short),
        "short.s2p": rf.network.two_port_reflect(short), "short.s1p": short, "open.s1p": open_,
        "myntwk.s1p": short, "myntwk2.s1p": offset_short, "measured_dut.s1p": error_box ** media.load(0.5),
        "bias 5v.s1p": short, "bias 10v.s1p": open_, "bias 20v.s1p": load,
        "ntwkC.s4p": four_port, "ntwkA.s3p": four_port.subnetwork([0, 1, 2]),
        "2xthru.s4p": rf.network.concat_ports([thru] * 2, port_order="second"),
        "f-dut-f.s4p": rf.network.concat_ports([fixture_dut] * 2, port_order="second"),
        "2xthru.s6p": rf.network.concat_ports([ext ** thru ** ext for ext in extensions], port_order="second"),
        "f-dut-f.s6p": rf.network.concat_ports([ext ** fixture_dut ** ext for ext in extensions], port_order="second"),
    }
    for name, ideal in {"short": short, "open": open_, "load": load, "offset_short": offset_short}.items():
        files[f"ideal_{name}.s1p"] = ideal
        files[f"measured_{name}.s1p"] = error_box ** ideal
    # Vector fitting needs lossy networks to get a passive model
    files["my3port.s3p"] = lossy_star(media, 3, 1)
    # The parametric fit takes its model order from the first network, so that
    # one gets the longest lines, this should be fixed in the code.
    for value in (2, 4, 6):
        files[f"file1_{value}.s4p"] = lossy_star(media, 4, 0.2 * (8 - value))
    return files


def write_example_files(directory: Path) -> None:
    """Write all the files that the examples can read to `directory`."""
    for name, source in COPIED_FILES.items():
        shutil.copy(PACKAGE_DIR / source, directory / name)
    for name, ntwk in generated_files().items():
        ntwk.write_touchstone(name, dir=directory)

    ntwk1 = rf.Network(directory / "ntwk1.s2p")
    for name in ("ntwk1.ntwk", "myfile.ntwk", "myfile.p"):
        rf.io.write(str(directory / name), ntwk1)

    # The second frequency is lower than the first one
    (directory / "corrupted_network.s1p").write_text("# GHz S RI R 50\n2 0 0\n1 0 0\n3 0 0\n")

    vf = rf.vectorFitting.VectorFitting(rf.Network(directory / "my3port.s3p"))
    vf.vector_fit(n_poles_real=1, n_poles_cmplx=4)
    vf.write_npz(directory)

    ntwks = [rf.Network(directory / f"file1_{value}.s4p", params={"a": value}) for value in (2, 4, 6)]
    vf_param = rf.vectorFitting.VectorFittingParametric(rf.networkSet.NetworkSet(ntwks))
    vf_param.auto_fit()
    vf_param.write_npz(directory, "parametric_model")


class ExampleChecker(DTChecker):
    """Accept any output from the examples that do not show one. They still have to run."""

    def check_output(self, want, got, optionflags):
        return not want or super().check_output(want, got, optionflags)


@contextmanager
def example_context(test):
    """
    Ignore the warnings about the data and restore the global random number generator of skrf.

    Other warnings, such as the ones about deprecated features, are still errors.
    """
    rng = rf.mathFunctions.rand_rng()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            yield
    finally:
        rf.mathFunctions.set_rand_rng(rng)


dt_config.CheckerKlass = ExampleChecker
dt_config.default_namespace = {"np": np, "rf": rf, "skrf": rf}
dt_config.user_context_mgr = example_context
dt_config.pytest_extra_skip = dict.fromkeys(
    ["skrf.io.csv.read_pna_csv", "skrf.util.HomoDict", "skrf.util.HomoDict.filter", "skrf.util.HomoList",
     "skrf.util.ProgressBar", "skrf.util.dict_2_recarray", "skrf.util.findReplace", "skrf.util.has_duplicate_value"],
    "deprecated",
)


def pytest_collection_modifyitems(config, items):
    """Give the examples copies of the files that they mention. Each example runs in its own temporary directory."""
    tests = [item.dtest for item in items if getattr(item, "dtest", None) is not None]
    if not tests:
        return
    directory = Path(tempfile.mkdtemp(prefix="skrf-doctest-"))
    config.add_cleanup(lambda: shutil.rmtree(directory, ignore_errors=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_example_files(directory)
    names = [path.name for path in directory.iterdir()]
    for test in tests:
        files = [name for name in names if name in test.docstring] + DIRECTORY_FILES.get(test.name, [])
        dt_config.local_resources[test.name] = [str(directory / name) for name in files]
