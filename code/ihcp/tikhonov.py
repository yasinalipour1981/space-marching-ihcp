"""Iterative Tikhonov regularisation of Ngendahayo et al. (2026), Section 3.2.

At outer step k the coefficients are frozen at the previous iterate, the linear
operator K_0 is assembled as a full matrix, and

    min  || K_0 f - g ||_2^2  +  lambda^2 || f ||_{H^1}^2

is solved for the shifted surface temperature f = f_surface - u0. The H^1 norm
is taken on the scaled time t/T, as in the base paper. The parameter lambda is
chosen at the corner of the L-curve unless a value is prescribed.
"""
import time

import numpy as np
from scipy.linalg import cholesky_banded, solve_banded, svd

from .forward import sensor_response_matrix, solve_frozen
from .model import h1_norm


class H1Penalty:
    """M = dtau*I + D^T D / dtau = R^T R with f(0) = 0 built into D."""

    def __init__(self, n, dtau, residual_weight=1.0):
        self.n, self.dtau = n, dtau
        main = np.full(n, dtau + 2.0 / dtau)
        main[-1] = dtau + 1.0 / dtau
        off = np.full(n, -1.0 / dtau)
        ab = np.zeros((2, n))
        ab[0, 1:] = off[1:]
        ab[1, :] = main
        self.Rb = cholesky_banded(ab, lower=False)      # upper factor, banded storage
        self.cr = residual_weight

    def apply_Rinv(self, Y):
        """R^{-1} Y for a bidiagonal upper factor R."""
        ab = np.zeros((2, self.n))
        ab[0, 1:] = self.Rb[0, 1:]
        ab[1, :] = self.Rb[1, :]
        return solve_banded((0, 1), ab, Y)

    def norm(self, f):
        f0 = np.concatenate([[0.0], f])
        return h1_norm(f0, self.dtau)


class TikhonovStep:
    """SVD of K R^{-1}; gives the whole family f_lambda at negligible cost."""

    def __init__(self, K, gt, pen):
        self.K, self.gt, self.pen = K, gt, pen
        # K R^{-1} = (R^{-T} K^T)^T
        # R^T is lower bidiagonal: solve R^T Z = K^T
        lower = np.zeros((2, pen.n))
        lower[0, :] = pen.Rb[1, :]
        lower[1, :-1] = pen.Rb[0, 1:]
        Z = solve_banded((1, 0), lower, K.T)
        self.U, self.s, Vt = svd(Z.T, full_matrices=False, overwrite_a=True, check_finite=False)
        self.RinvV = pen.apply_Rinv(Vt.T)
        self.beta = self.U.T @ gt
        self.res_perp2 = max(float(gt @ gt - self.beta @ self.beta), 0.0)

    def solve(self, lam):
        mu = lam**2 / self.pen.cr
        return self.RinvV @ (self.s / (self.s**2 + mu) * self.beta)

    def curve(self, lams):
        """Residual norm ||K f - g||_2 and H^1 solution norm along the L-curve."""
        rho, eta = np.empty(len(lams)), np.empty(len(lams))
        for i, lam in enumerate(lams):
            mu = lam**2 / self.pen.cr
            phi = self.s**2 / (self.s**2 + mu)
            rho[i] = np.sqrt(np.sum(((1.0 - phi) * self.beta) ** 2) + self.res_perp2)
            eta[i] = np.sqrt(np.sum((phi * self.beta / self.s) ** 2))
        return rho, eta

    def lcurve_corner(self, lams):
        rho, eta = self.curve(lams)
        x, y = np.log(rho), np.log(eta)
        s = np.log(lams)
        dx, dy = np.gradient(x, s), np.gradient(y, s)
        ddx, ddy = np.gradient(dx, s), np.gradient(dy, s)
        kappa = (dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5
        kappa[:3] = kappa[-3:] = -np.inf
        i = int(np.argmax(kappa))
        return lams[i], rho, eta, kappa


def coefficient_fields(mat, U):
    Bp, P = mat.bp_field(U, return_phase=True)
    return mat.a(U), mat.bn(U) + Bp, Bp


def iterate(grid, mat, g_delta, h_delta, u0, xs, n_iter=10, lam=None,
            lam_grid=None, f_exact=None, residual_weight=1.0, verbose=True, keep=(),
            callback=None):
    """Run the outer iteration. Returns a dict with histories and the last state."""
    nt = grid.nt
    if lam_grid is None:
        lam_grid = np.logspace(-8, 4, 241)
    pen = H1Penalty(nt, grid.dtau, residual_weight)
    U = np.full((grid.nx, nt + 1), float(u0))
    A, B, Bp = coefficient_fields(mat, U)
    left_const = np.full(nt + 1, float(u0))
    hist = dict(lam=[], step=[], frob=[], err=[], rel=[], bp=[], time_K=[], time_svd=[])
    f_prev, saved = np.full(nt + 1, float(u0)), {}
    fex_norm = None if f_exact is None else h1_norm(f_exact, grid.dtau)
    for k in range(1, n_iter + 1):
        t0 = time.time()
        V = solve_frozen(grid, A, B, left_const, h_delta, u0)
        gt = (g_delta - grid.at(V, xs))[1:]
        K = sensor_response_matrix(grid, A, B, xs)
        tK = time.time() - t0
        t0 = time.time()
        step = TikhonovStep(K, gt, pen)
        tS = time.time() - t0
        if lam is None:
            lam_k, rho, eta, _ = step.lcurve_corner(lam_grid)
        else:
            lam_k = lam if np.isscalar(lam) else lam[min(k - 1, len(lam) - 1)]
        ft = step.solve(lam_k)
        f_new = np.concatenate([[float(u0)], ft + u0])
        U_new = solve_frozen(grid, A, B, f_new, h_delta, u0)
        A, B, Bp_new = coefficient_fields(mat, U_new)
        hist["lam"].append(lam_k)
        hist["step"].append(h1_norm(f_new - f_prev, grid.dtau))
        hist["frob"].append(np.linalg.norm(U_new - U))
        hist["bp"].append(np.linalg.norm(Bp_new - Bp))
        hist["time_K"].append(tK)
        hist["time_svd"].append(tS)
        if f_exact is not None:
            e = h1_norm(f_new - f_exact, grid.dtau)
            hist["err"].append(e)
            hist["rel"].append(e / fex_norm)
        if verbose:
            msg = "k=%2d lambda=%.3e step=%.3e frob=%.3e dbp=%.3e" % (
                k, lam_k, hist["step"][-1], hist["frob"][-1], hist["bp"][-1])
            if f_exact is not None:
                msg += " err=%.2f rel=%.4f" % (hist["err"][-1], hist["rel"][-1])
            print(msg + "  [K %.0fs, svd %.0fs]" % (tK, tS), flush=True)
        if k in keep:
            saved[k] = dict(step=step, V=V, f=f_new.copy(), U=U_new.copy(), lam=lam_k)
        if callback is not None:
            callback(k=k, step=step, V=V, f=f_new, U=U_new, Bp=Bp_new, lam=lam_k, gt=gt)
        U, Bp, f_prev = U_new, Bp_new, f_new
    return dict(hist={k: np.array(v) for k, v in hist.items()}, f=f_prev, U=U, Bp=Bp,
                saved=saved, lam_grid=lam_grid)
