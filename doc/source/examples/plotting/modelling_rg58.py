import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Properties of RG-58
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This example demonstrates how to use skrf to explore some properties of coax (RG-58).
    This is done through the `media` package, which provides basic transmission line models.
    Specifically, the coax is created by using `DistributedCircuit`.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    import skrf as rf
    from skrf.media import DistributedCircuit

    rf.stylely()
    return DistributedCircuit, mo, np, plt, rf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Create one `Media` object for each value of the series resistance, based on the distributed circuit values of RG-58.
    The dashed line in the plots shows the resistance chosen with the slider.
    """)
    return


@app.cell
def _(mo):
    # series resistance of the highlighted line, 53 mOhm/m is typical for RG-58
    r_slider = mo.ui.slider(
        steps=[0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 53, 100, 200, 500, 1000],
        value=53,
        label='R (mOhm/m)',
        show_value=True,
    )
    mo.sidebar([mo.md('## Series resistance'), r_slider])
    return (r_slider,)


@app.cell
def _(DistributedCircuit, np, rf):
    # define a frequency object from a vector
    freq = rf.Frequency.from_f(np.logspace(0, 6, 1001), unit='hz')

    def rg58(r):
        """Create RG-58 with a series resistance of r mOhm/m."""
        return DistributedCircuit(
            frequency=freq,
            C=93.5e-12,  # F/m
            L=273e-9,  # H/m
            R=r * 1e-3,  # Ohm/m
            G=0,  # S/m
        )

    lines = {r: rg58(r) for r in (0, 0.1, 1, 10, 100)}
    return freq, lines, rg58


@app.cell
def _(freq, lines, plt, r_slider, rg58):
    selected = rg58(r_slider.value)

    def plot_property(func, title, ylabel):
        """Plot func(line) over frequency for each resistance."""
        fig, ax = plt.subplots()
        for r, line in lines.items():
            ax.loglog(freq.f_scaled, func(line), label=rf'{r:.1e} $m \Omega/m $')
        ax.loglog(freq.f_scaled, func(selected), 'k--', label=rf'{r_slider.value:.1e} $m \Omega/m $ (selected)')
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        freq.labelXAxis(ax=ax)
        ax.legend()
        fig.tight_layout()
        return fig

    return (plot_property,)


@app.cell
def _(plot_property):
    plot_property(lambda line: line.v_p.real * 1e-6, 'Phase Velocity', 'Phase Velocity (m/us)')
    return


@app.cell
def _(plot_property):
    plot_property(lambda line: line.z0.real, 'Characteristic Impedance (Real)', 'Real($Z_0$)')
    return


@app.cell
def _(plot_property):
    plot_property(lambda line: -line.z0.imag, 'Characteristic Impedance (Imag)', '-Imag($Z_0$)')
    return


@app.cell
def _(plot_property):
    plot_property(lambda line: line.alpha, 'Propagation Constant (Real)', r'Real($\gamma$)')
    return


@app.cell
def _(plot_property):
    plot_property(lambda line: line.beta, 'Propagation Constant (Imag)', r'Imag($\gamma$)')
    return


if __name__ == "__main__":
    app.run()
