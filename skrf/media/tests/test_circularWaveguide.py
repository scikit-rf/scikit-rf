import unittest

import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.optimize import newton
from scipy.special import jv, jvp

import skrf as rf
from skrf.media import CircularWaveguide

R = 10e-3  # radius of the guide, in m
RHO = 1.72e-8  # resistivity of the walls, in ohm*m
MODES = (('te', 1, 1), ('tm', 0, 1), ('te', 0, 1), ('te', 2, 1))


def exact_gamma(wg: CircularWaveguide) -> np.ndarray:
    """
    Propagation constant from the fields of a guide whose walls have the surface
    impedance of a good conductor, without the power loss approximation.

    With Ez = A*Jm(kc*r)*sin(m*phi) and Hz = B*Jm(kc*r)*cos(m*phi), the boundary
    conditions Ez = -Zs*Hphi and Ephi = Zs*Hz at the wall are a homogeneous system
    in A and B, whose determinant vanishes for the kc of a mode.
    """
    m, r, ep, mu = wg.m, wg.r, wg.ep, wg.mu
    gamma = []
    for w in wg.frequency.w:
        Zs = np.sqrt(1j*w*mu_0*wg.rho)

        def determinant(x, w=w, Zs=Zs):
            kc = x/r
            g = np.sqrt(kc**2 - w**2*ep*mu + 0j)
            J, dJ = jv(m, x), jvp(m, x)*kc
            return ((kc**2*J - Zs*1j*w*ep*dJ)*(1j*w*mu*dJ - Zs*kc**2*J)
                    + Zs*(g*m/r*J)**2)

        x0 = wg.kc*r
        x = newton(determinant, x0*(1 + 1e-5j), x1=x0*(1 + 1e-4 + 1e-4j), tol=1e-14, maxiter=200)
        gamma.append(np.sqrt((x/r)**2 - w**2*ep*mu + 0j))
    return np.array(gamma)


class CircularWaveguideTestCase(unittest.TestCase):
    """
    Test the propagation constant of CircularWaveguide against field theory.
    """
    def test_lossless(self):
        """
        The mode propagates without loss above cutoff and is evanescent below it.
        """
        freq = rf.Frequency(5, 20, 16, unit='GHz')
        for mode_type, m, n in MODES:
            wg = CircularWaveguide(freq, r=R, mode_type=mode_type, m=m, n=n, ep_r=2.1)
            above = freq.f > wg.f_cutoff
            beta = np.sqrt(np.abs(wg.k0**2 - wg.kc**2))
            np.testing.assert_allclose(wg.gamma, np.where(above, 1j*beta, beta), rtol=1e-12)

    def test_dielectric_loss(self):
        """
        A lossy filling attenuates the mode by k**2*tan(delta)/(2*beta), which is
        eq. (3.29) of Pozar, Microwave Engineering, 4th edition.
        """
        freq = rf.Frequency(15, 20, 6, unit='GHz')
        tan_delta = 1e-3
        for mode_type, m, n in MODES:
            kw = dict(frequency=freq, r=R, mode_type=mode_type, m=m, n=n)
            lossless = CircularWaveguide(ep_r=2.1, **kw)
            lossy = CircularWaveguide(ep_r=2.1*(1 - 1j*tan_delta), **kw)
            alpha_d = lossless.k0**2*tan_delta/(2*lossless.beta)
            np.testing.assert_allclose(lossy.alpha, alpha_d, rtol=1e-4)
            np.testing.assert_allclose(lossy.beta, lossless.beta, rtol=1e-4)

            # the same loss tangent on the permeability attenuates just as much
            lossy = CircularWaveguide(ep_r=2.1, mu_r=1 - 1j*tan_delta, **kw)
            np.testing.assert_allclose(lossy.alpha, alpha_d, rtol=1e-4)

    def test_conductor_loss(self):
        """
        The loss of the walls matches the exact solution, whatever the filling.
        """
        freq = rf.Frequency(25, 30, 3, unit='GHz')
        for mode_type, m, n in MODES:
            for ep_r, mu_r in ((1, 1), (2.1, 1), (9.8, 1), (2.1, 3), (2.1 - 2.1e-3j, 1)):
                with self.subTest(mode=f'{mode_type}{m}{n}', ep_r=ep_r, mu_r=mu_r):
                    wg = CircularWaveguide(freq, r=R, mode_type=mode_type, m=m, n=n,
                                           ep_r=ep_r, mu_r=mu_r, rho=RHO)
                    np.testing.assert_allclose(wg.alpha, exact_gamma(wg).real, rtol=5e-3)

    def test_conductor_loss_below_cutoff(self):
        """
        Lossy walls leave a band that crosses the cutoff finite, and the mode
        evanescent below it.
        """
        freq = rf.Frequency(5, 20, 16, unit='GHz')
        for mode_type, m, n in MODES:
            kw = dict(frequency=freq, r=R, mode_type=mode_type, m=m, n=n)
            lossless = CircularWaveguide(**kw)
            wg = CircularWaveguide(rho=RHO, **kw)
            below = freq.f < wg.f_cutoff
            self.assertTrue(np.any(below))
            np.testing.assert_allclose(wg.gamma[below], lossless.gamma[below])
            self.assertTrue(np.all(wg.alpha_c[~below] > 0))

        line = CircularWaveguide(freq, r=R, rho=RHO, z0_port=50).line(R, 'm')
        self.assertTrue(np.all(np.isfinite(line.s)))

    def test_z0(self):
        """
        The impedance of the mode is the one of its fields with a lossy filling too.
        """
        freq = rf.Frequency(5, 20, 4, unit='GHz')
        ep_r = 2.1 - 0.1j
        te = CircularWaveguide(freq, r=R, ep_r=ep_r)
        tm = CircularWaveguide(freq, r=R, ep_r=ep_r, mode_type='tm', m=0)
        np.testing.assert_allclose(te.z0, 1j*freq.w*mu_0/np.sqrt(te.kc**2 - te.k0**2))
        np.testing.assert_allclose(tm.z0, np.sqrt(tm.kc**2 - tm.k0**2)/(1j*freq.w*ep_r*epsilon_0))


if __name__ == '__main__':
    unittest.main()
