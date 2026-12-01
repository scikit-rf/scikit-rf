import numpy as np
import pytest

import skrf.mathFunctions as mFuncs


@pytest.mark.parametrize("delta, expected", [(0.0, True), (5e-9, True), (5e-7, False)])
def test_is_symmetric_absolute_tolerance(delta, expected):
    mat = np.array([[2.0, 1.0], [1.0 + delta, 2.0]])
    assert bool(mFuncs.is_symmetric(mat, tol=1e-8)) is expected


@pytest.mark.parametrize("delta, expected", [(0.0, True), (5e-9, True), (5e-7, False)])
def test_is_hermitian_absolute_tolerance(delta, expected):
    mat = np.array([[2.0, 1.0j], [-1.0j * (1.0 + delta), 2.0]])
    assert bool(mFuncs.is_Hermitian(mat, tol=1e-8)) is expected


@pytest.mark.parametrize("delta, expected", [(0.0, True), (5e-9, True), (5e-7, False)])
def test_is_unitary_absolute_tolerance(delta, expected):
    mat = np.diag([np.sqrt(1.0 + delta), 1.0])
    assert bool(mFuncs.is_unitary(mat, tol=1e-8)) is expected
