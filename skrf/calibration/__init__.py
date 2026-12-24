"""
.. module:: skrf.calibration
========================================
calibration (:mod:`skrf.calibration`)
========================================


This Package provides functionality for performing and testing
calibration algorithms. Most functionality is in the :mod:`calibration`
module.

.. automodule:: skrf.calibration.calibration

"""
from . import calibration, calibrationSet, deembedding
from .calibration import *
from .calibrationSet import CalibrationSet, Dot, cartesian_product, dot_product
from .deembedding import (
    IEEEP370,
    IEEEP370_FD_QM,
    IEEEP370_FER,
    IEEEP370_TD_QM,
    AdmittanceCancel,
    Deembedding,
    IEEEP370_MM_NZC_2xThru,
    IEEEP370_MM_ZC_2xThru,
    IEEEP370_SE_NZC_2xThru,
    IEEEP370_SE_ZC_2xThru,
    ImpedanceCancel,
    Modal_NZC_2xThru,
    Open,
    OpenShort,
    Short,
    ShortOpen,
    SplitPi,
    SplitTee,
)
