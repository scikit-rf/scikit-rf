import numpy as np
import pytest

from skrf.time import find_n_peaks


def test_find_n_peaks_lowers_threshold():
    x = np.zeros(50)
    x[10], x[20], x[30] = 0.2, 1, 0.05

    assert find_n_peaks(x, n=1) == [20]
    # the second and third peak are below the default threshold of `indexes`
    assert find_n_peaks(x, n=2) == [20, 10]
    assert find_n_peaks(x, n=3) == [20, 10, 30]
    with pytest.raises(ValueError, match="4 peaks"):
        find_n_peaks(x, n=4)


def test_find_n_peaks_with_equal_heights():
    x = np.zeros(50)
    x[10] = x[30] = 1

    assert find_n_peaks(x, n=2) == [10, 30]
