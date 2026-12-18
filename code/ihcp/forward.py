"""Crank-Nicolson solvers for  b u_t = (a u_x)_x  on 0 <= x <= L.

Two solvers are provided.

solve_direct     nonlinear problem with a = a(u) and b = b_n(u) + b_p[u], the phase
                 state being tracked node by node while marching in time.
solve_frozen     linear problem with coefficient fields a(x_i,t_j), b(x_i,t_j) that are
                 held fixed. Many boundary data sets can be advanced at once,
                 which is how the matrix of the operator K_0 is assembled.

The left boundary is always of Dirichlet type. The right boundary is either
Dirichlet ("dirichlet") or insulated ("neumann").
"""
import numpy as np
from scipy.linalg import solve_banded

from .model import PHASE_A


class Grid:
    def __init__(self, length, t_end, nx=201, nt=5400):
        self.L, self.T = float(length), float(t_end)
        self.nx, self.nt = int(nx), int(nt)
        self.x = np.linspace(0.0, self.L, self.nx)
        self.t = np.linspace(0.0, self.T, self.nt + 1)
        self.dx = self.x[1] - self.x[0]
        self.dt = self.t[1] - self.t[0]
        self.dtau = 1.0 / self.nt          # step of the scaled time t/T

    def sensor(self, xs):
        """Index and weight for linear interpolation at the sensor position."""
        s = xs / self.dx
        i = int(np.floor(s + 1e-12))
        w = s - i
        if i >= self.nx - 1:
            i, w = self.nx - 2, 1.0
        return i, w

    def at(self, U, xs):
        i, w = self.sensor(xs)
        return (1.0 - w) * U[i] + w * U[i + 1]


def _stencil(a_nodes, dx, right):
    """Off-diagonal weights of the conservative difference operator."""
    ah = 0.5 * (a_nodes[:-1] + a_nodes[1:]) / dx**2      # a_{i+1/2}/dx^2, i=0..nx-2
    lo = ah[:-1].copy()                                  # couples i-1 -> i, i=1..nx-2
    up = ah[1:].copy()                                   # couples i+1 -> i
    return ah, lo, up


def _apply(ah, u, right, hc2=0.0, u_amb=0.0):
    """(Lambda u)_i for the unknown nodes.

    For right == "robin" the last node loses heat, -a u_x = h_c (u - u_amb) at x = L, which
    adds -hc2 (u_last - u_amb) with hc2 = 2 h_c / dx to the half-cell balance of that node."""
    flux = ah * (u[1:] - u[:-1])                         # a u_x / dx at i+1/2
    out = flux[1:] - flux[:-1]                           # nodes 1..nx-2
    if right == "neumann":
        out = np.append(out, -2.0 * flux[-1])
    elif right == "robin":
        out = np.append(out, -2.0 * flux[-1] - hc2 * (u[-1] - u_amb))
    return out


def _matrix(ah, bhalf, dt, right, hc2=0.0):
    """Banded matrix of  b/dt - Lambda/2  on the unknown nodes."""
    if right in ("neumann", "robin"):
        n = len(ah)                                      # nodes 1..nx-1
        diag = np.empty(n)
        diag[:-1] = 0.5 * (ah[:-1] + ah[1:])
        diag[-1] = 0.5 * 2.0 * ah[-1] + (0.5 * hc2 if right == "robin" else 0.0)
        upper = -0.5 * ah[1:]
        lower = -0.5 * ah[1:].copy()
        lower[-1] = -0.5 * 2.0 * ah[-1]
        b = bhalf[1:]
    else:
        n = len(ah) - 1                                  # nodes 1..nx-2
        diag = 0.5 * (ah[:-1] + ah[1:])
        upper = -0.5 * ah[1:-1]
        lower = -0.5 * ah[1:-1]
        b = bhalf[1:-1]
    ab = np.zeros((3, n))
    ab[0, 1:] = upper
    ab[1, :] = diag + b / dt
    ab[2, :-1] = lower
    return ab


def solve_direct(grid, mat, f, u_init, right="neumann", h=None, tol=1e-9, maxit=30,
                 phase0=PHASE_A, h_c=0.0, u_amb=20.0):
    """Nonlinear direct problem. Returns U[i, j], phase P[i, j] and b_p[i, j].

    right: "dirichlet" (temperature h at x = L), "neumann" (insulated) or "robin" (heat loss
    -a u_x = h_c (u - u_amb) at x = L)."""
    nx, nt, dx, dt = grid.nx, grid.nt, grid.dx, grid.dt
    hc2 = 2.0 * h_c / dx if right == "robin" else 0.0
    U = np.empty((nx, nt + 1))
    P = np.empty((nx, nt + 1), dtype=np.int8)
    u = np.full(nx, u_init, float) if np.isscalar(u_init) else np.array(u_init, float)
    u[0] = f[0]
    if right == "dirichlet":
        u[-1] = h[0]
    ph = mat.advance_phase(u, np.full(nx, phase0, dtype=np.int8))
    U[:, 0], P[:, 0] = u, ph
    a_old = mat.a(u)
    b_old = mat.bn(u) + mat.bp_given_phase(u, ph)
    last = nx if right in ("neumann", "robin") else nx - 1
    for j in range(nt):
        ah_old, _, _ = _stencil(a_old, dx, right)
        lam_old = _apply(ah_old, u, right, hc2, u_amb)
        un = u.copy()
        un[0] = f[j + 1]
        if right == "dirichlet":
            un[-1] = h[j + 1]
        for _ in range(maxit):
            ph_new = mat.advance_phase(un, ph)
            a_new = mat.a(un)
            b_new = mat.bn(un) + mat.bp_given_phase(un, ph_new)
            bhalf = 0.5 * (b_old + b_new)
            ah, _, _ = _stencil(a_new, dx, right)
            ab = _matrix(ah, bhalf, dt, right, hc2)
            rhs = bhalf[1:last] * u[1:last] / dt + 0.5 * lam_old
            rhs[0] += 0.5 * ah[0] * un[0]
            if right == "dirichlet":
                rhs[-1] += 0.5 * ah[-1] * un[-1]
            elif right == "robin":
                rhs[-1] += 0.5 * hc2 * u_amb                  # implicit half of the loss term
            sol = solve_banded((1, 1), ab, rhs)
            change = np.max(np.abs(sol - un[1:last]))
            un[1:last] = sol
            if change < tol:
                break
        ph = mat.advance_phase(un, ph)
        u, a_old = un, mat.a(un)
        b_old = mat.bn(un) + mat.bp_given_phase(un, ph)
        U[:, j + 1], P[:, j + 1] = u, ph
    return U, P, mat.bp_given_phase(U, P)


def solve_frozen(grid, A, B, left, right_values, u_init, causal=False):
    """Linear problem with frozen coefficient fields A[i, j], B[i, j].

    left          array (nt+1,) or (nt+1, ncol): Dirichlet data at x = 0
    right_values  array (nt+1,) or (nt+1, ncol): Dirichlet data at x = L
    u_init        scalar or array (nx,) : initial temperature
    causal        True when column k of `left` vanishes for time levels j < k+1
                  (unit pulses). Columns that are still zero are skipped.

    Returns W with shape (nx, nt+1) or (nx, nt+1, ncol).
    """
    nx, nt, dx, dt = grid.nx, grid.nt, grid.dx, grid.dt
    left = np.asarray(left, float)
    single = left.ndim == 1
    if single:
        left = left[:, None]
    ncol = left.shape[1]
    rv = np.asarray(right_values, float)
    if rv.ndim == 1:
        rv = np.repeat(rv[:, None], ncol, axis=1) if rv.size == nt + 1 else np.zeros((nt + 1, ncol))
    W = np.zeros((nx, nt + 1, ncol))
    u = np.zeros((nx, ncol))
    u[:] = u_init if np.isscalar(u_init) else np.asarray(u_init, float)[:, None]
    u[0], u[-1] = left[0], rv[0]
    W[:, 0] = u
    for j in range(nt):
        hi = min(ncol, j + 2) if causal else ncol
        ah_o = 0.5 * (A[:-1, j] + A[1:, j]) / dx**2
        ah_n = 0.5 * (A[:-1, j + 1] + A[1:, j + 1]) / dx**2
        bhalf = 0.5 * (B[:, j] + B[:, j + 1])
        uo = u[:, :hi]
        flux = ah_o[:, None] * (uo[1:] - uo[:-1])
        lam_old = flux[1:] - flux[:-1]
        ab = _matrix(ah_n, bhalf, dt, "dirichlet")
        rhs = bhalf[1:-1, None] * uo[1:-1] / dt + 0.5 * lam_old
        rhs[0] += 0.5 * ah_n[0] * left[j + 1, :hi]
        rhs[-1] += 0.5 * ah_n[-1] * rv[j + 1, :hi]
        sol = solve_banded((1, 1), ab, rhs)
        u[1:-1, :hi] = sol
        u[0, :hi], u[-1, :hi] = left[j + 1, :hi], rv[j + 1, :hi]
        W[:, j + 1] = u
    return W[:, :, 0] if single else W


def sensor_response_matrix(grid, A, B, xs, chunk=None):
    """Matrix of K_0: unit pulses at x = 0, zero data elsewhere, read at x = xs.

    Entry (j, k) is the response at time level j+1 to a unit value of the
    boundary function at time level k+1. Only the two grid lines next to the
    sensor are stored, so the full space-time field of every column is never
    kept in memory.
    """
    nx, nt, dx, dt = grid.nx, grid.nt, grid.dx, grid.dt
    i_s, w_s = grid.sensor(xs)
    K = np.zeros((nt, nt))
    u = np.zeros((nx, nt))
    for j in range(nt):
        hi = min(nt, j + 1)                       # pulses k = 0..j are active at level j+1
        ah_o = 0.5 * (A[:-1, j] + A[1:, j]) / dx**2
        ah_n = 0.5 * (A[:-1, j + 1] + A[1:, j + 1]) / dx**2
        bhalf = 0.5 * (B[:, j] + B[:, j + 1])
        uo = u[:, :hi]
        flux = ah_o[:, None] * (uo[1:] - uo[:-1])
        lam_old = flux[1:] - flux[:-1]
        ab = _matrix(ah_n, bhalf, dt, "dirichlet")
        rhs = bhalf[1:-1, None] * uo[1:-1] / dt + 0.5 * lam_old
        rhs[0, j] += 0.5 * ah_n[0]                # pulse k = j equals one at level j+1
        sol = solve_banded((1, 1), ab, rhs)
        u[1:-1, :hi] = sol
        u[0, :hi] = 0.0
        u[0, j] = 1.0
        K[j, :hi] = (1.0 - w_s) * u[i_s, :hi] + w_s * u[i_s + 1, :hi]
    return K
