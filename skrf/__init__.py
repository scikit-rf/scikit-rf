"""
skrf is an object-oriented approach to microwave engineering,
implemented in Python.
"""

__version__ = '2.3.0'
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
    tlineFunctions,
    util,
    vectorFitting,
    vi,
)

# Commonly used names are available directly in the skrf namespace. Star imports
# would leak third-party names and overwrite submodules such
# as skrf.io and skrf.media, so list imports explicitly.
from .calibration import (
    LRM,
    LRRM,
    SOLT,
    TRL,
    Calibration,
    EightTerm,
    MultilineTRL,
    MultiportCal,
    MultiportSOLT,
    NISTMultilineTRL,
    OnePort,
    SixteenTerm,
    TUGMultilineTRL,
    TwelveTerm,
    UnknownThru,
    calibrationSet,
    deembedding,
    terminate,
    unterminate,
)
from .circuit import Circuit
from .frequency import Frequency
from .io import load_all_touchstones, read_all
from .io.general import read_all_networks
from .network import (
    Network,
    a2s,
    cascade,
    cascade_list,
    concat_ports,
    connect,
    connect_s,
    de_embed,
    four_oneports_2_twoport,
    g2s,
    h2s,
    innerconnect,
    innerconnect_s,
    n_oneports_2_nport,
    n_twoports_2_nport,
    one_port_2_two_port,
    overlap,
    overlap_multi,
    parallelconnect,
    renormalize_s,
    s2a,
    s2g,
    s2h,
    s2s,
    s2t,
    s2y,
    s2z,
    stitch,
    subnetwork,
    t2s,
    two_port_reflect,
    y2s,
    z2s,
)
from .networkSet import NetworkSet
from .parameters import NetworkParameter, Projection
from .plotting import stylely
from .qfactor import Qfactor
from .vectorFitting import VectorFitting

# Shorthand name
F = Frequency


def setup_plotting():
    plotting_environment = _os.environ.get('SKRF_PLOT_ENV', "pylab").lower()
    if plotting_environment == "pylab-skrf-style":
        stylely()
    # elif some different plotting environment
        # set that up


setup_plotting()


def __getattr__(name: str):
    # Constants are resolved on access, because they load scipy.constants
    if name in ('c', 'inch', 'mil'):
        return getattr(constants, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
