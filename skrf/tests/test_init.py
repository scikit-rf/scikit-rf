"""
Tests that importing skrf does not eagerly load heavy optional modules
that are not required for core functionality.
"""
import subprocess
import sys

import pytest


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
# `from skrf import *` (optional / heavy dependencies not required for core use).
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
    """Importing skrf and all its public names must not load heavy optional modules.

    For explicitly listed third-party libraries the check is a simple prefix
    match.  For scipy the check is dynamic: any submodule loaded by
    ``from skrf import *`` that is *not* already loaded by a bare ``import scipy``
    is considered a violation, so the list does not need to be maintained
    manually as new scipy submodules are added.
    """
    scipy_baseline = _modules_loaded_by("import scipy")
    skrf_modules = _modules_loaded_by("from skrf import *")

    # Scipy submodules present after `from skrf import *` but not after `import scipy`.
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
        "'from skrf import *'. Please use lazy-loading techniques to load them only when needed:\n"
        + "\n".join(f"  {m}" for m in violations)
    )


@pytest.mark.skipif(sys.version_info < (3, 15), reason="needs lazy imports of PEP 810")
def test_import_is_lazy():
    """A bare ``import skrf`` loads neither the submodules nor the numerical dependencies."""
    modules = _modules_loaded_by("import skrf")
    assert {m for m in modules if m.startswith("skrf.")} == set()
    assert modules.isdisjoint({"numpy", "scipy"})


@pytest.mark.skipif(sys.version_info < (3, 15), reason="needs lazy imports of PEP 810")
def test_scipy_is_lazy():
    """Creating a Network does not need scipy."""
    assert "scipy" not in _modules_loaded_by("import skrf; skrf.Network(s=[0], f=[1], z0=50)")
