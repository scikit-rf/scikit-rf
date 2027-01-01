"""
skrf is an object-oriented approach to microwave engineering,
implemented in Python.
"""

__version__ = '2.3.0'
# Import the modules below on first access (PEP 810), no effect before Python 3.15.
# `__name__` stands for the submodules in `from . import ...`.
__lazy_modules__ = [
    __name__,
    f"{__name__}.calibration",
    f"{__name__}.frequency",
    f"{__name__}.network",
    f"{__name__}.parameters",
    f"{__name__}.plotting",
]

# Import all  module names for coherent reference of name-space
import os as _os

from . import (
    calibration,
    circuit,
    constants,
    data,
    frequency,
    instances,
    io,
    mathFunctions,
    media,
    network,
    networkSet,
    parameters,
    plotting,
    qfactor,
    taper,
    time,
    tlineFunctions,
    util,
    vectorFitting,
    vi,
)
from .calibration import calibrationSet, deembedding
from .frequency import Frequency
from .network import Network
from .parameters import NetworkParameter, Projection
from .plotting import stylely


def setup_plotting():
    plotting_environment = _os.environ.get('SKRF_PLOT_ENV', "pylab").lower()
    if plotting_environment == "pylab-skrf-style":
        stylely()
    # elif some different plotting environment
        # set that up


setup_plotting()
