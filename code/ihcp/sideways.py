"""One-sweep sideways method for the inverse heat conduction problem with phase transitions.

The memory of the coefficient b_p[u](x, t) involves u(x, .) at the same position x only.
When the equation is integrated in the x direction, each step holds the complete time
trace u(x, .), so the phase state follows from one causal scan of that trace and the
coefficient is evaluated exactly. No outer iteration and no operator matrix are needed.

    u_x = q / a(u),          q_x = ( b_n(u) + b_p[u] ) * D u,         x from L1 down to 0,

where q = a(u) u_x and D is a bounded approximation of d/dt: the smoother of order k of
spectral.py (default k = 4), the cubic smoothing spline (kind="spline"), or a cosine cut-off. The Cauchy data at x = L1 come from the measured temperature and from
the well-posed direct problem on [L1, L].

solve_iterated adds a defect correction: the computed surface temperature is fed into the
direct problem on the whole slab, the misfit at the sensor is added to the data, and the
sweep is repeated. This removes most of the smoothing bias at the cost of one direct
solve and one sweep per correction.
"""
from math import comb

import numpy as np
from scipy.fft import dct, idct, dst
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.sparse import diags

from .forward import Grid, solve_direct
from .model import PHASE_A


# ----------------------------------------------------------------------------------
#  bounded approximations of the time derivative
# ----------------------------------------------------------------------------------
def _difference_matrix(n, k):
    """k-th forward difference operator on n samples, shape (n - k, n)."""
    coef = [(-1.0) ** (k - j) * comb(k, j) for j in range(k + 1)]
    return diags(coef, offsets=list(range(k + 1)), shape=(n - k, n), format="csr")


class SplineDerivative:
    """Discrete smoothing spline of order k and its derivative.

    y = S z minimises   sum_j w_j (y_j - z_j)^2 + mu ||D_k y||^2,   mu = (omega_c dt)^(-2k),
    so that a harmonic of angular frequency omega is multiplied by about
    1 / (1 + (omega/omega_c)^(2k)). k = 2 is the classical cubic smoothing spline.
    With pin_first the first sample keeps its value (the initial temperature is known).
    stencil = 2 or 4 selects the order of the difference quotient applied afterwards.
    """

    def __init__(self, n, dt, omega_c, order=2, pin_first=True, stencil=2):
        self.n, self.dt, self.omega_c = n, dt, omega_c
        self.order, self.stencil = int(order), int(stencil)
        k = self.order
        mu = (omega_c * dt) ** (-2.0 * k)
        M = (_difference_matrix(n, k).T @ _difference_matrix(n, k)).todia()
        self.w = np.ones(n)
        if pin_first:
            self.w[0] = 1.0e6 * mu
        ab = np.zeros((k + 1, n))                     # upper banded storage
        for off, row in zip(M.offsets, M.data):
            if off >= 0:                              # data[., j] holds A[j - off, j]
                ab[k - off, :] = mu * row
        ab[k, :] += self.w
        self.cb = cholesky_banded(ab, lower=False)

    def smooth(self, y):
        return cho_solve_banded((self.cb, False), self.w * y)

    def diff(self, s):
        dt = self.dt
        d = np.empty_like(s)
        if self.stencil == 4 and len(s) >= 6:
            d[2:-2] = (s[:-4] - 8.0 * s[1:-3] + 8.0 * s[3:-1] - s[4:]) / (12.0 * dt)
            d[0] = (-11.0 * s[0] + 18.0 * s[1] - 9.0 * s[2] + 2.0 * s[3]) / (6.0 * dt)
            d[1] = (-2.0 * s[0] - 3.0 * s[1] + 6.0 * s[2] - s[3]) / (6.0 * dt)
            d[-2] = (2.0 * s[-1] + 3.0 * s[-2] - 6.0 * s[-3] + s[-4]) / (6.0 * dt)
            d[-1] = (11.0 * s[-1] - 18.0 * s[-2] + 9.0 * s[-3] - 2.0 * s[-4]) / (6.0 * dt)
        else:
            d[1:-1] = (s[2:] - s[:-2]) / (2.0 * dt)
            d[0] = (-3.0 * s[0] + 4.0 * s[1] - s[2]) / (2.0 * dt)
            d[-1] = (3.0 * s[-1] - 4.0 * s[-2] + s[-3]) / (2.0 * dt)
        return d

    def ddt(self, y, smooth=True):
        return self.diff(self.smooth(y) if smooth else y)


class ButterDerivative:
    """Zero-phase Butterworth smoother of order 2k and its derivative.

    A Butterworth filter of order k with cut-off omega_c is applied forward and backward
    (second order sections, numerically stable for any k), which gives the real transfer
    function 1 / (1 + (omega/omega_c)^(2k)), the same as the smoothing spline of order k.
    The record is extended before filtering: odd symmetric about the first sample, whose
    value (the known initial temperature) is thereby preserved, and even symmetric about
    the last sample.
    """

    def __init__(self, n, dt, omega_c, order=2, stencil=2):
        from scipy.signal import butter
        self.n, self.dt, self.omega_c = n, dt, omega_c
        self.order, self.stencil = int(order), int(stencil)
        wn = min(omega_c / (np.pi / dt), 0.999)          # normalised to the Nyquist frequency
        self.sos = butter(self.order, wn, btype="low", output="sos")
        self.pad = min(n - 2, max(int(20.0 * 2.0 * np.pi / (omega_c * dt)), 3 * (2 * self.order + 1)))

    def smooth(self, y):
        from scipy.signal import sosfiltfilt
        p = self.pad
        left = 2.0 * y[0] - y[p:0:-1]                    # odd extension about the first sample
        right = y[-2:-p - 2:-1]                          # even extension about the last sample
        z = np.concatenate([left, y, right])
        s = sosfiltfilt(self.sos, z, padtype=None)
        return s[p:p + len(y)]

    def diff(self, s):
        return SplineDerivative.diff(self, s)

    def ddt(self, y, smooth=True):
        return self.diff(self.smooth(y) if smooth else y)


class CosineDerivative:
    """Cosine series cut-off. Modes k*pi/T above omega_c are removed."""

    def __init__(self, n, dt, omega_c):
        self.n, self.dt, self.omega_c = n, dt, omega_c
        T = (n - 1) * dt
        self.kc = max(int(np.floor(omega_c * T / np.pi)), 1)
        self.w = np.arange(n) * np.pi / T

    def smooth(self, y):
        c = dct(y, type=1)
        c[self.kc + 1:] = 0.0
        return idct(c, type=1)

    def ddt(self, y, smooth=True):
        n = self.n
        c = dct(y, type=1) / (2.0 * (n - 1))
        c[self.kc + 1:] = 0.0
        s = -2.0 * c[1:-1] * self.w[1:-1]
        d = np.zeros(n)
        d[1:-1] = dst(s, type=1) / 2.0
        return d


# ----------------------------------------------------------------------------------
#  phase state of one time trace
# ----------------------------------------------------------------------------------
def phase_trace(u, transitions, phase0=PHASE_A):
    """Phase state along a single temperature trace, event by event."""
    n = len(u)
    ph = np.empty(n, dtype=np.int8)
    j, p = 0, phase0
    while j < n:
        v1, v2, _, direction, target = transitions[p]
        hit = (u[j:] < v1) if direction < 0 else (u[j:] > v2)
        if not hit.any():
            ph[j:] = p
            break
        k = j + int(np.argmax(hit))
        ph[j:k] = p
        p, j = target, k
    return ph


def b_trace(mat, u):
    ph = phase_trace(u, mat.transitions)
    bp = mat.bp_given_phase(u, ph)
    return mat.bn(u) + bp, bp, ph


def enthalpy_trace(mat, u):
    """Enthalpy H[u](t) = int_0^t b[u] u_t along one trace: B_n(u) plus the latent part.

    Within a phase the latent part is E_p (F_p(u) - F_p(u_start)) with the phase fraction
    F_p = int_{v1}^{u} beta_p; at each switch the accumulated amount is carried over, so H is
    continuous and equals the time integral of b[u] u_t exactly for the piecewise model.
    """
    ph = phase_trace(u, mat.transitions)
    H = mat.bn_int(u)
    n = len(u)
    cut = np.flatnonzero(np.diff(ph.astype(np.int16))) + 1
    starts = np.concatenate([[0], cut]); ends = np.concatenate([cut, [n]])
    offset = 0.0
    for j0, j1 in zip(starts, ends):
        v1, v2, ep, _, _ = mat.transitions[int(ph[j0])]
        F = mat.bspline_int(u[j0:j1], v1, v2)
        H[j0:j1] += offset + ep * (F - F[0])
        if j1 < n:
            offset += ep * (mat.bspline_int(u[j1], v1, v2) - F[0])
    return H


# ----------------------------------------------------------------------------------
#  the method
# ----------------------------------------------------------------------------------
def cauchy_data(mat, g, h, x1, x2, t_end, u_init, nx=129):
    """Direct problem on [x1, x2] with Dirichlet data; returns the field and q(x1, t)."""
    nt = len(g) - 1
    sub = Grid(x2 - x1, t_end, nx, nt)
    U, P, Bp = solve_direct(sub, mat, g, u_init, right="dirichlet", h=h)
    return sub, U, P, Bp


def boundary_flux(mat, sub, U, Bp, dudt0):
    """q = a u_x at the left end of the sub-domain from the half-cell heat balance."""
    a_half = 0.5 * (mat.a(U[0]) + mat.a(U[1]))
    q_half = a_half * (U[1] - U[0]) / sub.dx
    b0 = mat.bn(U[0]) + Bp[0]
    return q_half - 0.5 * sub.dx * b0 * dudt0


def march(mat, deriv, g, q, x1, nsteps, return_field=True, form="coefficient"):
    """Integrate the regularised Cauchy problem from x = x1 down to x = 0 with RK4.

    form="coefficient":  q_x = b[u] D_rho u           (the method of the first paper)
    form="enthalpy":     q_x = D_rho H[u]             (regularised derivative of the enthalpy trace)
    """
    hx = -x1 / nsteps

    def rhs(U, Q):
        if form == "enthalpy":
            return Q / mat.a(U), deriv.ddt(enthalpy_trace(mat, U))
        b, _, _ = b_trace(mat, U)
        return Q / mat.a(U), b * deriv.ddt(U)

    U, Q = g.copy(), q.copy()
    n = len(g)
    if return_field:
        UU = np.empty((nsteps + 1, n)); QQ = np.empty((nsteps + 1, n))
        UU[0], QQ[0] = U, Q
    for i in range(nsteps):
        k1u, k1q = rhs(U, Q)
        k2u, k2q = rhs(U + 0.5 * hx * k1u, Q + 0.5 * hx * k1q)
        k3u, k3q = rhs(U + 0.5 * hx * k2u, Q + 0.5 * hx * k2q)
        k4u, k4q = rhs(U + hx * k3u, Q + hx * k3q)
        U = U + hx / 6.0 * (k1u + 2 * k2u + 2 * k3u + k4u)
        Q = Q + hx / 6.0 * (k1q + 2 * k2q + 2 * k3q + k4q)
        if return_field:
            UU[i + 1], QQ[i + 1] = U, Q
    if return_field:
        return U, Q, UU[::-1].copy(), QQ[::-1].copy()      # ordered from x = 0 to x = x1
    return U, Q


def solve(mat, g_delta, h_delta, x1, x2, t_end, u_init, omega_c, kind="butter",
          nsteps=80, nx_sub=129, return_field=True, order=4, stencil=2, flux_smooth=False,
          form="coefficient", flux_band=0):
    """Surface temperature from the two measured traces in a single sweep.

    flux_band > 0: the flux variable q_1 from the direct problem is passed through the same
    low-pass smoother (order 4) with the cut-off period flux_band * dt, i.e. a few sampling
    intervals. This removes the grid-scale content that the Crank-Nicolson direct solver with
    a large mesh ratio leaves in q_1 (undamped highest temporal mode, divided by dx in the flux
    formula), which otherwise makes the result depend on the grid of the direct problem.
    Eight sampling intervals are recommended.
    """
    n = len(g_delta)
    dt = t_end / (n - 1)
    if kind == "spline":
        deriv = SplineDerivative(n, dt, omega_c, order=order, stencil=stencil)
    elif kind in ("butter", "tikh"):
        from .spectral import SpectralDerivative
        deriv = SpectralDerivative(n, dt, omega_c, shape=kind, order=order, stencil=stencil)
    elif kind == "sos":
        deriv = ButterDerivative(n, dt, omega_c, order=order, stencil=stencil)
    else:
        deriv = CosineDerivative(n, dt, omega_c)
    gd, hd = np.array(g_delta, float), np.array(h_delta, float)
    gd[0] = hd[0] = u_init                      # known initial temperature
    g = deriv.smooth(gd); h = deriv.smooth(hd)
    sub, Usub, Psub, Bpsub = cauchy_data(mat, g, h, x1, x2, t_end, u_init, nx_sub)
    q = boundary_flux(mat, sub, Usub, Bpsub, deriv.ddt(g, smooth=False))
    if flux_band and flux_band > 0:
        from .spectral import SpectralDerivative
        q = SpectralDerivative(n, dt, 2.0 * np.pi / (flux_band * dt), shape="butter", order=4, stencil=2).smooth(q)
    if flux_smooth:
        # consistent Cauchy pair: the flux carries the same band limitation as the record
        q = deriv.smooth(q)
    out = march(mat, deriv, g, q, x1, nsteps, return_field, form=form)
    res = dict(f=out[0], q0=out[1], g=g, h=h, q1=q, sub=sub, Usub=Usub, deriv=deriv)
    if return_field:
        res["Uin"], res["Qin"] = out[2], out[3]
        res["x_in"] = np.linspace(0.0, x1, nsteps + 1)
    return res


def solve_iterated(mat, g_delta, h_delta, x1, x2, t_end, u_init, omega_c, n_corr=1,
                   nx_full=201, **kw):
    """Sweep followed by n_corr defect corrections.

    After a sweep the computed surface temperature f is used as Dirichlet data for the
    direct problem on the whole slab; the misfit g_delta - u_f(x1, .) at the sensor is
    added to the data and the sweep is repeated. For a linear problem this is the
    iterated form of the regularisation, which lowers the bias of the smoother.
    """
    res = solve(mat, g_delta, h_delta, x1, x2, t_end, u_init, omega_c, **kw)
    n = len(g_delta)
    full = Grid(x2, t_end, nx_full, n - 1)
    gd = np.array(g_delta, float); gd[0] = u_init
    hist = [res["f"]]
    for _ in range(n_corr):
        U, _, _ = solve_direct(full, mat, res["f"], u_init, right="dirichlet", h=res["h"])
        misfit = gd - full.at(U, x1)
        res = solve(mat, gd + misfit, h_delta, x1, x2, t_end, u_init, omega_c, **kw)
        hist.append(res["f"])
    res["f_hist"] = hist
    return res


def solve_auto(mat, g_delta, h_delta, x1, x2, t_end, u_init, periods=None, norm=None,
               nsteps=80, nx_sub=129, return_field=True, order=4, stencil=2, n_corr=0, kind="butter",
               flux_smooth=False, form="coefficient", flux_band=0):
    """Sideways method with the cut-off chosen by the quasi-optimality rule.

    The problem is solved for a geometric sequence of cut-off periods P_i. The rule
    picks the index that minimises || f_{i+1} - f_i ||, which needs neither the noise
    level nor the exact solution. Every sweep costs about one direct solve.
    """
    if periods is None:
        periods = np.geomspace(15.0, 300.0, 33)
    if norm is None:
        norm = np.linalg.norm
    kw = dict(nsteps=nsteps, nx_sub=nx_sub, order=order, stencil=stencil, kind=kind, flux_smooth=flux_smooth,
              form=form, flux_band=flux_band)

    def one(P, field):
        if n_corr > 0:
            return solve_iterated(mat, g_delta, h_delta, x1, x2, t_end, u_init, 2.0 * np.pi / P,
                                  n_corr=n_corr, return_field=field, **kw)
        return solve(mat, g_delta, h_delta, x1, x2, t_end, u_init, 2.0 * np.pi / P,
                     return_field=field, **kw)

    sols = [one(P, False)["f"] for P in periods]
    diffs = np.array([norm(sols[i + 1] - sols[i]) for i in range(len(periods) - 1)])
    i = int(np.argmin(diffs))
    res = one(periods[i], return_field)
    res.update(period=periods[i], periods=np.asarray(periods), qo=diffs, candidates=np.array(sols))
    return res
