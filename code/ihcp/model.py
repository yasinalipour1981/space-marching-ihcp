"""Material model of the test problem (Ngendahayo et al., 2026, Example 2.10).

Units: x in metres, t in seconds, u in degrees Celsius, kappa in W/(m C),
rho*c_p and b_p in J/(m^3 C).

The phase state is a three state machine (A, B, C). The latent energy of each
transition is spread over [v1, v2] with a unit-integral cubic B-spline.
"""
import numpy as np

L_SLAB = 0.055       # slab thickness [m]
L_SENSOR = 0.020     # interior thermocouple position [m]
T_END = 2700.0       # duration of the experiment [s]
U0 = 1200.0          # initial temperature [C]

PHASE_A, PHASE_B, PHASE_C = 0, 1, 2

# (from phase, v1, v2, latent energy E_p [J/m^3], direction, target phase)
# direction -1: transition completes when u < v1 (cooling)
# direction +1: transition completes when u > v2 (heating)
TRANSITIONS = {
    PHASE_A: (680.0, 720.0, 1.00e7, -1, PHASE_B),
    PHASE_B: (800.0, 840.0, 2.14e7, +1, PHASE_C),
    PHASE_C: (1200.0, 1240.0, 3.14e7, +1, PHASE_A),
}


class Material:
    def __init__(self, transitions=TRANSITIONS, table=None):
        """table: rows (u, kappa(u), rho c_p(u)); see ihcp.berntsson.original_material."""
        if table is None:
            raise ValueError("a material table is required, see ihcp.berntsson.original_material")
        self.u_tab = table[:, 0]
        self.k_tab = table[:, 1]
        self.c_tab = table[:, 2]
        self.transitions = transitions

    # --- temperature dependent parts -------------------------------------
    def a(self, u):
        """Thermal conductivity kappa(u)."""
        return np.interp(u, self.u_tab, self.k_tab)

    def bn(self, u):
        """Normal part of the heat capacity, rho*c_p(u)."""
        return np.interp(u, self.u_tab, self.c_tab)

    @staticmethod
    def bspline(u, v1, v2):
        """Cubic B-spline with support [v1, v2] and unit integral."""
        h = 0.25 * (v2 - v1)
        s = np.abs((u - 0.5 * (v1 + v2)) / h)
        out = np.where(s < 1.0, 2.0 / 3.0 - s**2 + 0.5 * s**3,
                       np.where(s < 2.0, (2.0 - s) ** 3 / 6.0, 0.0))
        return out / h

    # --- enthalpy form ---------------------------------------------------
    def bn_int(self, u):
        """Antiderivative of the normal heat capacity, B_n(u) = int_{u_0}^{u} b_n, on a fine table."""
        if not hasattr(self, "_bn_int_tab"):
            uf = np.arange(self.u_tab[0], self.u_tab[-1] + 0.25, 0.5)
            bf = self.bn(uf)
            cum = np.concatenate([[0.0], np.cumsum(0.5 * (bf[1:] + bf[:-1]) * np.diff(uf))])
            self._bn_int_tab = (uf, cum)
        uf, cum = self._bn_int_tab
        u = np.asarray(u, float)
        return np.interp(u, uf, cum) + np.where(u > uf[-1], (u - uf[-1]) * bf_last(self), 0.0) + np.where(u < uf[0], (u - uf[0]) * self.bn(uf[0]), 0.0)

    @staticmethod
    def bspline_int(u, v1, v2):
        """Phase fraction F(u) = int_{v1}^{u} beta, 0 below v1 and 1 above v2."""
        h = 0.25 * (v2 - v1)
        c = 0.5 * (v1 + v2)
        s = np.minimum(np.abs((np.asarray(u, float) - c) / h), 2.0)
        inner = 2.0 * s / 3.0 - s**3 / 3.0 + s**4 / 8.0
        outer = 11.0 / 24.0 + (1.0 - (2.0 - s) ** 4) / 24.0
        half = np.where(s < 1.0, inner, outer)
        return 0.5 + np.sign(np.asarray(u, float) - c) * half

    # --- history dependent part ------------------------------------------
    def bp_given_phase(self, u, phase):
        """b_p for temperatures u when the phase state is known."""
        u = np.asarray(u, float)
        out = np.zeros_like(u)
        for ph, (v1, v2, ep, _, _) in self.transitions.items():
            m = phase == ph
            if np.any(m):
                out[m] = ep * self.bspline(u[m], v1, v2)
        return out

    def advance_phase(self, u, phase):
        """Update the phase state after the temperature has moved to u."""
        new = phase.copy()
        for ph, (v1, v2, _, direction, target) in self.transitions.items():
            if direction < 0:
                done = (phase == ph) & (u < v1)
            else:
                done = (phase == ph) & (u > v2)
            new[done] = target
        return new

    def phase_history(self, U, phase0=PHASE_A):
        """Phase state for a temperature field U[i, j] = u(x_i, t_j).

        The scan runs over time for all x at once. Entry j holds the phase
        that is valid at time t_j, i.e. after the update with u(., t_j).
        """
        U = np.asarray(U, float)
        ph = np.full(U.shape[0], phase0, dtype=np.int8)
        P = np.empty(U.shape, dtype=np.int8)
        for j in range(U.shape[1]):
            ph = self.advance_phase(U[:, j], ph)
            P[:, j] = ph
        return P

    def bp_field(self, U, phase0=PHASE_A, return_phase=False):
        """History dependent coefficient b_p[u](x_i, t_j) for a whole field."""
        P = self.phase_history(U, phase0)
        Bp = self.bp_given_phase(U, P)
        return (Bp, P) if return_phase else Bp

    def b_field(self, U, phase0=PHASE_A):
        return self.bn(U) + self.bp_field(U, phase0)

    def active(self, U, phase0=PHASE_A):
        """Indicator of the set where a phase transition is in progress."""
        return self.bp_field(U, phase0) > 0.0


def bf_last(mat):
    return float(mat.bn(mat.u_tab[-1]))


def h1_norm(f, scaled_dt):
    """H1 norm on the unit time interval, the convention of the base paper."""
    f = np.asarray(f, float)
    return np.sqrt(scaled_dt * np.sum(f**2) + np.sum(np.diff(f) ** 2) / scaled_dt)
