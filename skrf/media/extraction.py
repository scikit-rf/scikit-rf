"""
Line parameter extraction.

Functions to extract the propagation constant and the characteristic impedance
of a transmission line from measured or simulated S-parameters:
:func:`extract_line_parameters` and :func:`extract_gamma_two_lines`.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..network import Network

# |sinh(gamma*l)| = sqrt(|B*C|) below which Z0 is reported as NaN. This is well above the
# numerical noise of the S to ABCD conversion at a half-wave resonance (about 1e-8 for
# the test line of test_extraction.py), and low enough not to discard short or low-frequency lines.
_SINH_TOL = 1e-6
# Relative asymmetry |A - D| / |A + D| above which a warning is emitted.
_ASYMMETRY_TOL = 1e-6
# Relative difference of the eigenvalue moduli below which a line is considered lossless.
_LOSSLESS_TOL = 1e-9


def _check_two_port(ntwk: Network, name: str = "ntwk") -> None:
    if ntwk.nports != 2:
        raise ValueError(f"`{name}` must be a 2-port network, got {ntwk.nports} port(s).")


def _log_unwrapped(w: np.ndarray) -> np.ndarray:
    """
    Complex logarithm of `w` with the phase unwrapped along the frequency axis.

    The real part is ``ln|w|``. The imaginary part is the phase of `w`, unwrapped
    starting from the first sample, so it is only anchored correctly if the first
    sample lies in the principal range ``(-pi, pi]``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.abs(w)) + 1j * np.unwrap(np.angle(w))


def extract_line_parameters(ntwk: Network, length: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Extract propagation constant and characteristic impedance of a uniform line.

    The network must be a 2-port of a uniform, reciprocal and symmetric
    transmission line, whose reference planes are at the two ends of the line
    (no connectors, launches or other transitions). The ABCD parameters of such
    a line are

    .. math::

        \begin{bmatrix} A & B \\ C & D \end{bmatrix} =
        \begin{bmatrix} \cosh\gamma l & Z_0 \sinh\gamma l \\
                        \sinh\gamma l / Z_0 & \cosh\gamma l \end{bmatrix}

    so that :math:`\cosh\gamma l = (A + D)/2` and :math:`Z_0 = \sqrt{B/C}`.
    The ABCD parameters are taken from :attr:`~skrf.network.Network.a`, which
    accounts for the port impedances `z0` (they may be complex and different at
    each port) and for the S-parameter definition `s_def`.

    Parameters
    ----------
    ntwk : :class:`~skrf.network.Network`
        2-port network of the line, with increasing frequency axis.
    length : float, optional
        Physical length of the line in metres. If None (default), the
        dimensionless product :math:`\gamma l` is returned instead of
        :math:`\gamma`.

    Returns
    -------
    gamma : :class:`numpy.ndarray`, shape (nfreq,)
        Complex propagation constant :math:`\gamma = \alpha + j\beta` in 1/m if
        `length` is given. Otherwise the dimensionless :math:`\gamma l`
        (nepers + j radians).
    z0 : :class:`numpy.ndarray`, shape (nfreq,)
        Complex characteristic impedance in ohms, referred to the same
        reference as the ABCD parameters. NaN at frequencies where it is
        ill-conditioned (see Notes).

    Raises
    ------
    ValueError
        If `ntwk` is not a 2-port, or if `length` is not positive.

    Warns
    -----
    UserWarning
        If the network is not symmetric, that is if
        :math:`|A - D| > 10^{-6} |A + D|` at any frequency. The result is then
        only an average over the two directions.

    See Also
    --------
    extract_gamma_two_lines : propagation constant from two lines with identical transitions.

    Notes
    -----
    **Branches.** Writing :math:`e^{\gamma l} = \cosh\gamma l + \sinh\gamma l`,
    with :math:`\sinh\gamma l = B/Z_0`, the real part of :math:`\gamma l` is
    :math:`\ln|e^{\gamma l}|` and is non-negative for a passive line. The
    imaginary part is the phase of :math:`e^{\gamma l}` unwrapped along the
    frequency axis, starting at the lowest frequency, so that electrically long
    lines are supported. The unwrapping is only anchored correctly if the
    lowest frequency is below the first half-wave resonance of the line
    (:math:`\mathrm{Im}(\gamma l) < \pi`), and if the frequency step is small
    enough for the phase to advance by less than :math:`\pi` between points.
    :math:`Z_0` is the root of :math:`B/C` with a non-negative real part, which
    is the physical choice for a passive line. For an active line, where this
    choice and :math:`\mathrm{Re}(\gamma l) \geq 0` conflict, the choice of
    :math:`Z_0` takes priority and :math:`\mathrm{Re}(\gamma)` can be negative.

    **Ill-conditioning.** Where :math:`\sinh\gamma l = 0` (a lossless line at
    multiples of half a wavelength) both B and C vanish and :math:`Z_0 = \sqrt{B/C}`
    is undetermined. :math:`Z_0` is set to NaN where
    :math:`|\sinh\gamma l| = \sqrt{|BC|} < 10^{-6}`. The propagation constant
    is still returned at these points (with :math:`\sinh\gamma l` taken as zero).
    Close to, but not at, such points, :math:`Z_0` is determined but the relative
    error of noisy data is amplified by about :math:`1/|\sinh\gamma l|`. Likewise
    a very short or very low-frequency line (:math:`|\gamma l| < 10^{-6}`) gives NaN.

    Examples
    --------
    A lossy line with complex characteristic impedance, measured in a 50 ohm
    system:

    >>> import numpy as np
    >>> import skrf as rf
    >>> from skrf.media import DefinedGammaZ0, extract_line_parameters
    >>> freq = rf.Frequency(1, 10, 10, 'GHz')
    >>> gamma = 20 + 1j * 2 * np.pi * freq.f / 1.5e8
    >>> media = DefinedGammaZ0(freq, z0=35 - 4j, gamma=gamma, z0_port=50)
    >>> line = media.line(10, 'mm')
    >>> gamma_est, z0_est = extract_line_parameters(line, length=10e-3)
    >>> bool(np.allclose(gamma_est, gamma))
    True
    >>> bool(np.allclose(z0_est, 35 - 4j))
    True

    The differential mode of a coupled pair is extracted by converting to
    generalized mixed-mode parameters first, then taking the 2-port
    sub-network of the differential ports. Here a 4-port made of two uncoupled
    50 ohm lines (ports 0-2 and 1-3) stands in for a measurement; the
    differential mode of such a pair has :math:`Z_0 = 100` ohm. For the 12-port
    network of six coupled pairs, use ``se2gmm(p=6)`` and select the mode of
    interest, for example ``subnetwork([0, 1])`` for the differential mode of
    the first pair.

    >>> line50 = DefinedGammaZ0(freq, z0=50, gamma=gamma, z0_port=50).line(10, 'mm')
    >>> s = np.zeros((len(freq), 4, 4), dtype=complex)
    >>> s[:, [[0], [2]], [0, 2]] = line50.s
    >>> s[:, [[1], [3]], [1, 3]] = line50.s
    >>> ntwk4 = rf.Network(frequency=freq, s=s, z0=50)
    >>> ntwk4.se2gmm(p=2)
    >>> diff = ntwk4.subnetwork([0, 1])
    >>> gamma_d, z0_d = extract_line_parameters(diff, length=10e-3)
    >>> bool(np.allclose(z0_d, 100))
    True
    """
    _check_two_port(ntwk)
    if length is not None and not length > 0:
        raise ValueError("`length` must be a positive number of metres.")

    a = ntwk.a
    A, B, C, D = a[:, 0, 0], a[:, 0, 1], a[:, 1, 0], a[:, 1, 1]

    if np.any(np.abs(A - D) > _ASYMMETRY_TOL * np.abs(A + D)):
        warnings.warn(
            "The network is not symmetric (|A - D| > 1e-6 |A + D|): "
            "the extracted parameters are not those of a uniform line.",
            UserWarning,
            stacklevel=2,
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        # the principal square root has a non-negative real part
        z0 = np.sqrt(B / C)
        sinh_gl = B / z0
    ill_conditioned = np.abs(B * C) < _SINH_TOL**2
    z0 = np.where(ill_conditioned, np.nan, z0)
    sinh_gl = np.where(ill_conditioned, 0, sinh_gl)

    gamma_l = _log_unwrapped((A + D) / 2 + sinh_gl)
    if length is None:
        return gamma_l, z0
    return gamma_l / length, z0


def extract_gamma_two_lines(short: Network, long: Network, delta_length: float) -> np.ndarray:
    r"""
    Extract the propagation constant from two lines with identical transitions.

    The two 2-port networks are measurements of lines that share the same end
    transitions (connectors, launches, probe pads) and differ only in length. In
    cascading parameters,

    .. math::

        T_\mathrm{short} = T_L T_s T_R, \qquad T_\mathrm{long} = T_L T_s T_d T_R

    where :math:`T_d` is the line section of length :math:`\Delta l`. Hence
    :math:`M = T_\mathrm{long} T_\mathrm{short}^{-1} = T_L T_d T_L^{-1}` is a
    similarity transform of :math:`T_d` and has the eigenvalues
    :math:`e^{\pm\gamma\Delta l}`, independently of the transitions. This is the
    two-line method used inside multiline TRL.

    The cascading parameters used here are the ABCD parameters
    (:attr:`~skrf.network.Network.a`), which are equivalent to the wave
    cascading matrix (:func:`~skrf.network.s2t`) for equal real port impedances
    and in addition account for complex and different port impedances.

    Parameters
    ----------
    short : :class:`~skrf.network.Network`
        2-port network of the shorter line.
    long : :class:`~skrf.network.Network`
        2-port network of the longer line, on the same frequency axis.
    delta_length : float
        Length difference between the long and short line, in metres. Must be
        positive.

    Returns
    -------
    gamma : :class:`numpy.ndarray`, shape (nfreq,)
        Complex propagation constant :math:`\gamma = \alpha + j\beta` in 1/m.

    Raises
    ------
    ValueError
        If a network is not a 2-port, if the frequency axes differ, or if
        `delta_length` is not positive.

    See Also
    --------
    extract_line_parameters : propagation constant and impedance of a single line without transitions.

    Notes
    -----
    Of the two eigenvalues :math:`e^{\pm\gamma\Delta l}`, the one with the larger
    modulus is taken (so that :math:`\mathrm{Re}(\gamma) \geq 0`) and the phase
    is unwrapped along the frequency axis, starting at the lowest frequency.
    The unwrapping is anchored correctly only if the lowest frequency is below
    the first half-wave resonance of the length difference
    (:math:`\beta\Delta l < \pi`) and the phase advances by less than :math:`\pi`
    between frequency points.

    For a lossless line both eigenvalues have unit modulus and cannot be told
    apart. The one with the positive phase is then taken, so the result is
    reliable only while :math:`\beta\Delta l < \pi`. Choose a length difference
    that is short enough, and the loss of the lines will do the rest.

    The method is ill-conditioned where :math:`\gamma\Delta l` is close to a
    multiple of :math:`j\pi`, where the two eigenvalues coincide.

    Examples
    --------
    Two lines behind the same shunt-capacitor discontinuity at each end:

    >>> import numpy as np
    >>> import skrf as rf
    >>> from skrf.media import DefinedGammaZ0, extract_gamma_two_lines
    >>> freq = rf.Frequency(1, 10, 10, 'GHz')
    >>> gamma = 20 + 1j * 2 * np.pi * freq.f / 1.5e8
    >>> media = DefinedGammaZ0(freq, z0=50, gamma=gamma, z0_port=50)
    >>> bump = media.shunt_capacitor(0.1e-12)
    >>> short = bump ** media.line(5, 'mm') ** bump.flipped()
    >>> long = bump ** media.line(8, 'mm') ** bump.flipped()
    >>> gamma_est = extract_gamma_two_lines(short, long, delta_length=3e-3)
    >>> bool(np.allclose(gamma_est, gamma))
    True
    """
    _check_two_port(short, "short")
    _check_two_port(long, "long")
    if short.frequency != long.frequency:
        raise ValueError("`short` and `long` must have the same frequency axis.")
    if not delta_length > 0:
        raise ValueError("`delta_length` must be a positive number of metres.")

    m = long.a @ np.linalg.inv(short.a)
    eigenvalues = np.linalg.eigvals(m)  # shape (nfreq, 2)
    modulus = np.abs(eigenvalues)

    # eigenvalue with the larger modulus, exp(+gamma*dl), so that Re(gamma) >= 0
    idx = np.argmax(modulus, axis=1)
    # lossless: equal moduli, take the one with positive phase
    lossless = np.abs(modulus[:, 0] - modulus[:, 1]) <= _LOSSLESS_TOL * np.max(modulus, axis=1)
    idx = np.where(lossless, np.argmax(eigenvalues.imag, axis=1), idx)
    selected = np.take_along_axis(eigenvalues, idx[:, None], axis=1)[:, 0]

    return _log_unwrapped(selected) / delta_length
