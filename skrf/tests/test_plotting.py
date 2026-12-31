import sys

try:
    import matplotlib as mpl
except ImportError:
    pass

import numpy as np
import pytest

import skrf as rf
from skrf.networkSet import NetworkSet

if "matplotlib" not in sys.modules:
    pytest.skip(allow_module_level=True)


@pytest.fixture(autouse=True)
def close_figures():
    """Close all matplotlib figures after each test in test_plotting.py."""
    if "matplotlib" not in sys.modules:
        yield
        return
    yield
    mpl.pyplot.close('all')


@pytest.fixture(params=rf.Network.PRIMARY_PROPERTIES)
def primary_properties(request):
    return request.param

@pytest.fixture(params=["polar", "complex"])
def primary_methods(request):
    return request.param

@pytest.fixture(params=rf.Network._generated_functions().keys())
def generated_functions(request):
    return request.param

def test_primary_plotting(ntwk1_dc: rf.Network, primary_properties: str, primary_methods: str):
    method = f"plot_{primary_properties}_{primary_methods}"
    fig = getattr(ntwk1_dc, method)()

def test_generated_function_plots(ntwk1_dc: rf.Network, generated_functions: str):
    method = f"plot_{generated_functions}"
    fig = getattr(ntwk1_dc, method)()

def test_plot_passivity(ntwk1_dc: rf.Network):
    ntwk1_dc.plot_passivity()

def test_plot_reciprocity(ntwk1_dc: rf.Network, ):
    ntwk1_dc.plot_reciprocity()

def test_plot_reciprocity2(ntwk1_dc: rf.Network, ):
    ntwk1_dc.plot_reciprocity2()

def test_plot_s_db_time(ntwk1_dc: rf.Network, ):
    ntwk1_dc.plot_s_db_time()
    ntwk1_dc.plot_s_db_time(m=0, n=0)

def test_plot_s_error(ntwk1_dc: rf.Network):
    ntwk1_dc.plot_s_error(ntwk1_dc)
    ntwk1_dc.plot_s_error(ntwk1_dc, error_function='average_l1_norm')
    ntwk1_dc.plot_s_error(ntwk1_dc, db=True)
    rf.plotting.plot_s_error(ntwk1_dc, ntwk1_dc, error_function='maximum_l1_norm')

def test_plot_s_smith(ntwk1_dc: rf.Network, ):
    ntwk1_dc.plot_s_smith()

@pytest.mark.parametrize("method", ["plot_s_time_impulse", "plot_s_time_step", "plot_z_time_step"])
def test_plot_time_zoom(ntwk1_dc: rf.Network, method: str):
    fig, ax = mpl.pyplot.subplots(1, 1)
    getattr(ntwk1_dc, method)(0, 0, ax=ax, t_span=(-1e-11, 1e-10))
    x = ax.lines[0].get_xdata()
    mpl.pyplot.close(fig)
    np.testing.assert_allclose([x[0], x[-1]], [-0.01, 0.1])

def test_z_time_impulse_step_z0(ntwk1_dc: rf.Network, ):
    se_diff = rf.network.concat_ports([ntwk1_dc, ntwk1_dc], port_order = 'second')
    mm_diff = se_diff.copy()
    mm_diff.se2gmm(p = 2)
    fig, ax = mpl.pyplot.subplots(1, 1)
    mm_diff.plot_z_time_step(0, 0, ax = ax)
    mm_diff.plot_z_time_impulse(0, 1, ax = ax)
    mm_diff.plot_z_time_step(2, 2, ax = ax)
    mm_diff.plot_z_time_impulse(2, 3, ax = ax)
    # test that start impedance is almost port z0 to 0.1%
    z0_start = [
        ax.lines[0].get_ydata()[0],
        ax.lines[1].get_ydata()[0],
        ax.lines[2].get_ydata()[0],
        ax.lines[3].get_ydata()[0]]
    np.testing.assert_allclose(z0_start, mm_diff.z0[0],
        rtol = 1e-3,
        err_msg = "plot_z_time_xxx start impedance does not match port impedance")

def test_x_y_labels(ntwk1_dc: rf.Network):
    fig, ax = mpl.pyplot.subplots(1, 1)
    ntwk1_dc.plot_s_db(ax = ax)
    # check that there are 4 traces
    np.testing.assert_equal(len(ax.lines), ntwk1_dc.nports**2,
                                    err_msg = "missing trace")
    # check x label
    np.testing.assert_string_equal(ax.get_xlabel(), f"Frequency ({ntwk1_dc.frequency.unit})")
    # check y label
    np.testing.assert_string_equal(ax.get_ylabel(), rf.Network.Y_LABEL_DICT['db'])



@pytest.mark.parametrize("usetex", [True, False])
def test_plot_it_all(ntwk1_dc: rf.Network, usetex):
    with mpl.rc_context({'text.usetex': usetex}):
        ntwk1_dc.plot_it_all()

@pytest.mark.parametrize("usetex", [True, False])
def test_plot_polar(ntwk1_dc: rf.Network, usetex):
    with mpl.rc_context({'text.usetex': usetex}):
        ntwk1_dc.plot_s_polar()

def test_plot_uncertainty_bounds_s(ntwk_set_zip: NetworkSet):
    ntwk_set_zip.plot_uncertainty_bounds_s()

def test_plot_uncertainty_bounds_s_db(ntwk_set_zip: NetworkSet):
    ntwk_set_zip.plot_uncertainty_bounds_s_db()

def test_plot_uncertainty_bounds_s_time_db(ntwk_set_zip: NetworkSet):
    ntwk_set_zip.plot_uncertainty_bounds_s_time_db()

def test_plot_uncertainty_decomposition(ntwk_set_zip: NetworkSet):
    ntwk_set_zip.plot_uncertainty_decomposition()

def test_plot_minmax_bounds_s_db(ntwk_set_zip: NetworkSet):
    ntwk_set_zip.plot_minmax_bounds_s_db()

def test_plot_minmax_bounds_s_db10(ntwk_set_zip: NetworkSet):
    ntwk_set_zip.plot_minmax_bounds_s_db10()

def test_plot_minmax_bounds_s_time_db(ntwk_set_zip: NetworkSet):
    ntwk_set_zip.plot_minmax_bounds_s_time_db()

def test_plot_signature(ntwk_set_zip: NetworkSet):
    ntwk_set_zip.signature()

def test_generated_violin_plots(ntwk_set_zip: NetworkSet, generated_functions: str):
    if "time" not in generated_functions:
        fig = ntwk_set_zip.plot_violin(generated_functions)
    else:
        with pytest.raises(NotImplementedError):
            fig = ntwk_set_zip.plot_violin(generated_functions)

def test_shade_bands():
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    rf.plotting.shade_bands([1, 2, 4], y_range=(0, 1), alpha=.2)
    assert len(ax.collections) == 2

@pytest.mark.parametrize("nports", [1, 2])
def test_frequency_plot_uses_given_axes(nports: int):
    freq = rf.Frequency(1, 10, 11, "GHz")
    y = np.ones((11, 2, 2)) if nports == 2 else np.ones(11)
    _, (given, current) = mpl.pyplot.subplots(1, 2)
    mpl.pyplot.sca(current)

    freq.plot(y, ax=given)

    assert len(given.lines) == nports**2
    assert given.get_xlabel() == "Frequency (GHz)"
    assert not current.lines
    assert current.get_xlabel() == ""


@pytest.mark.parametrize("method", ["plot_reciprocity", "plot_reciprocity2"])
def test_plot_reciprocity_labels(method):
    """Each pair of ports gets its own label."""
    freq = rf.Frequency(1, 2, 3, unit="GHz")
    rng = np.random.default_rng(0)
    ntwk = rf.Network(frequency=freq, s=rng.uniform(0.1, 0.3, (3, 3, 3)))

    getattr(ntwk, method)()
    lines = mpl.pyplot.gca().get_lines()
    assert [line.get_label() for line in lines] == ["ports 21", "ports 31", "ports 32"]

    # a label given by the user is kept
    mpl.pyplot.figure()
    getattr(ntwk, method)(label="mine")
    lines = mpl.pyplot.gca().get_lines()
    assert [line.get_label() for line in lines] == ["mine"] * 3

@pytest.mark.parametrize("method", ["plot_passivity", "plot_reciprocity", "plot_reciprocity2", "plot_s_error"])
def test_metric_plots_use_given_axes(ntwk1_dc: rf.Network, method: str):
    _, (given, current) = mpl.pyplot.subplots(1, 2)
    mpl.pyplot.sca(current)

    args = [ntwk1_dc] if method == "plot_s_error" else []
    getattr(ntwk1_dc, method)(*args, ax=given)

    assert given.lines
    assert given.get_legend() is not None
    assert not current.lines
    assert current.get_legend() is None
    assert current.get_ylabel() == ""
