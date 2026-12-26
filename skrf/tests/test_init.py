"""
Tests that importing skrf does not eagerly load heavy optional modules
that are not required for core functionality.
"""
import importlib
import inspect
import subprocess
import sys

import pytest

import skrf as rf


def _modules_loaded_by(import_statement: str) -> set[str]:
    """Return the set of module names present in sys.modules after running *import_statement*."""
    code = f"import sys; {import_statement}; print('\\n'.join(sys.modules.keys()))"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return set(result.stdout.splitlines())


# Explicitly named modules that must never be loaded as a side effect of
# `import skrf` (optional / heavy dependencies not required for core use).
# scipy is not included here because it loads submodules lazily. So we need
# to check for any new scipy submodules dynamically instead of maintaining a static list.
UNWANTED_MODULE_PREFIXES = [
    # Required dependency — should not be eagerly imported
    "pandas",
    # Optional dependencies (declared in [project.optional-dependencies])
    "matplotlib",   # plot extra — plotting features
    "networkx",     # netw extra — circuit graph drawing (circuit.py)
    "openpyxl",     # xlsx extra — Excel I/O
    "pyvisa",       # visa extra — instrument control (vi/)
    # Dev/docs-only dependencies
    "IPython",
    "bokeh",        # notebook interactive plotting (notebook/bokeh_.py)
    "pyspice",      # testspice dev dep — must not leak into core
    # Not yet used, but plausible additions in future PRs — guard proactively
    "numba",        # JIT acceleration
    "plotly",       # interactive plotting
    "sympy",        # symbolic math
    "h5py",         # HDF5 file I/O
    "xarray",       # N-D labeled arrays
    "PIL",          # Pillow — image processing / plot export
    "cv2",          # OpenCV — image/signal processing
    "torch",        # PyTorch — ML-based modelling/calibration
    "tensorflow",   # TensorFlow — ML-based modelling/calibration
]


def test_no_heavy_modules_on_import():
    """Importing skrf must not load heavy optional modules.

    For explicitly listed third-party libraries the check is a simple prefix
    match.  For scipy the check is dynamic: any submodule loaded by
    ``import skrf`` that is *not* already loaded by a bare ``import scipy``
    is considered a violation, so the list does not need to be maintained
    manually as new scipy submodules are added.
    """
    scipy_baseline = _modules_loaded_by("import scipy")
    skrf_modules = _modules_loaded_by("import skrf")

    # Scipy submodules present after `import skrf` but not after `import scipy`.
    # Collapse to first-level submodule name only (e.g. scipy.fft._basic -> scipy.fft).
    extra_scipy = {
        ".".join(m.split(".")[:2])
        for m in skrf_modules
        if m.startswith("scipy.") and m not in scipy_baseline
    }

    # Explicitly unwanted third-party modules — collapse to the matched prefix.
    explicit_violations = {
        next(p for p in UNWANTED_MODULE_PREFIXES if m == p or m.startswith(p + "."))
        for m in skrf_modules
        for p in UNWANTED_MODULE_PREFIXES
        if m == p or m.startswith(p + ".")
    }

    violations = sorted(extra_scipy | explicit_violations)

    assert violations == [], (
        "The following heavy/optional modules were unexpectedly loaded by "
        "'import skrf'. Please use lazy-loading techniques to load them only when needed:\n"
        + "\n".join(f"  {m}" for m in violations)
    )


# Public names that must stay available in the root namespace, by the module that defines them.
ROOT_NAMES = {
    "calibration": [
        "Calibration", "EightTerm", "LRM", "LRRM", "MultilineTRL", "MultiportCal", "MultiportSOLT",
        "NISTMultilineTRL", "OnePort", "SOLT", "SixteenTerm", "TRL", "TUGMultilineTRL", "TwelveTerm",
        "UnknownThru", "terminate", "unterminate",
    ],
    "circuit": ["Circuit"],
    "constants": ["c", "inch", "mil"],
    "frequency": ["Frequency"],
    "io.general": ["load_all_touchstones", "read_all", "read_all_networks"],
    "network": [
        "Network", "a2s", "cascade", "cascade_list", "concat_ports", "connect", "connect_s", "de_embed",
        "four_oneports_2_twoport", "g2s", "h2s", "innerconnect", "innerconnect_s", "n_oneports_2_nport",
        "n_twoports_2_nport", "one_port_2_two_port", "overlap", "overlap_multi", "parallelconnect",
        "renormalize_s", "s2a", "s2g", "s2h", "s2s", "s2t", "s2y", "s2z", "stitch", "subnetwork", "t2s",
        "two_port_reflect", "y2s", "z2s",
    ],
    "networkSet": ["NetworkSet"],
    "qfactor": ["Qfactor"],
    "vectorFitting": ["VectorFitting"],
}


@pytest.mark.parametrize("module, name", [(m, n) for m, names in ROOT_NAMES.items() for n in names])
def test_root_names(module, name):
    assert getattr(rf, name) is getattr(importlib.import_module(f"skrf.{module}"), name)


def test_root_shorthand():
    assert rf.F is rf.Frequency


def test_unknown_root_name():
    with pytest.raises(AttributeError, match="module 'skrf' has no attribute 'not_a_name'"):
        _ = rf.not_a_name


@pytest.mark.parametrize("name", ["calibration", "circuit", "frequency", "io", "media", "network", "networkSet"])
def test_submodules_not_overwritten(name):
    assert getattr(rf, name) is sys.modules[f"skrf.{name}"]


@pytest.mark.parametrize("module", ["calibrationSet", "deembedding"])
def test_calibration_namespace(module):
    """Every public class of the calibration submodules is available in skrf.calibration."""
    submodule = getattr(rf.calibration, module)
    names = [n for n, obj in vars(submodule).items()
             if inspect.isclass(obj) and obj.__module__ == submodule.__name__ and not n.startswith("_")]
    assert names
    for name in names:
        assert getattr(rf.calibration, name) is getattr(submodule, name)
