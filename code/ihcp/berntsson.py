"""Line-by-line port of the MATLAB data generator sent by F. Berntsson (October 2026).

Source: berntsson_code/CodeForGeneratingDataset/*.m. Every function below names the
MATLAB file it reproduces. MATLAB's csape is replaced by scipy's CubicSpline with the
same end conditions:
  csape(x, y)                 Lagrange end conditions (end slope of the cubic through
                              the four data points nearest each end)
  csape(x, y, 'variational')  natural spline (zero second derivative at both ends)

Arrays follow the MATLAB layout: U[j, i] = u(x_i, t_j), time along axis 0.
"""
import numpy as np
from scipy.interpolate import CubicSpline, KroghInterpolator
from scipy.linalg import solve_banded


def csape(x, y, conds="lagrange"):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if conds == "variational":
        return CubicSpline(x, y, bc_type="natural")
    s0 = KroghInterpolator(x[:4], y[:4]).derivative(x[0])
    s1 = KroghInterpolator(x[-4:], y[-4:]).derivative(x[-1])
    return CubicSpline(x, y, bc_type=((1, float(s0)), (1, float(s1))))


# --- ThermalConductivity.m ------------------------------------------------
K_VALS = np.array([65.3, 62.8, 60.3, 57.8, 55.7, 53.2, 51.1, 48.6, 46.5, 43.5, 41.0, 39.4, 37.7,
                   36.0, 33.9, 31.8, 30.1, 27.6, 27.2, 27.2, 27.6, 28.1, 28.5, 29.3, 29.7, 30.9])
K_TEMP = np.array([0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750,
                   800, 850, 900, 950, 1000, 1050, 1100, 1150, 1200, 1300], float)
_K_PP = csape(K_TEMP, K_VALS)


def thermal_conductivity(u):
    u = np.asarray(u, float)
    out = np.full(u.shape, K_VALS[0])
    out[u > K_TEMP[-1]] = K_VALS[-1]
    m = (u >= K_TEMP[0]) & (u <= K_TEMP[-1])
    out[m] = _K_PP(u[m])
    return out


# --- DensitySpecificHeat.m ------------------------------------------------
C_VALS = 1e5 * np.array([35.7, 37.8, 39.3, 40.6, 41.8, 43.1, 44.6, 46.1, 48.3, 51.1, 54.5, 57.9, 61.2,
                         62.7, 63.7, 63.2, 62.4, 58.3, 50.3, 50.7, 50.5, 50.3, 50.1, 49.9, 49.8, 49.6,
                         49.5])
C_TEMP = np.array([0, 75, 125, 175, 225, 275, 325, 375, 425, 475, 525, 575, 625, 675, 725, 775, 825,
                   875, 925, 975, 1025, 1075, 1125, 1175, 1225, 1275, 1300], float)
_C_PP = csape(C_TEMP, C_VALS, "variational")


def density_specific_heat(u):
    u = np.asarray(u, float)
    out = np.full(u.shape, C_VALS[0])
    out[u > C_TEMP[-1]] = C_VALS[-1]
    m = (u >= C_TEMP[0]) & (u <= C_TEMP[-1])
    out[m] = _C_PP(u[m])
    return out


# --- BaseSpline.m ---------------------------------------------------------
_B_PP = csape([-2, -1, 0, 1, 2], [0, 1 / 6, 2 / 3, 1 / 6, 0], "variational")


def base_spline(s):
    s = np.asarray(s, float)
    out = np.zeros(s.shape)
    m = (s >= -2.0) & (s <= 2.0)
    out[m] = _B_PP(s[m])
    return out


# --- PhaseEnergy.m --------------------------------------------------------
# (centre of beta, EnergyConst) for the three transitions; beta argument is (u - centre)/10
ENERGY = {1: (700.0, 1e6), 2: (820.0, 2.14e6), 3: (1220.0, 3.14e6)}


def phase_energy(U, return_state=False):
    """Bp[u] for a field U[j, i]; the state machine of PhaseEnergy1D runs down each column.

    Vectorised over the columns; the order of the six tests inside one time step is the
    order of the MATLAB code, so each test sees the state left by the previous one.
    A transition receives energy only once its end has been detected; the energy is then
    written for all samples IndStart..IndEnd at once.
    """
    U = np.asarray(U, float)
    if U.ndim == 1:
        U = U[:, None]
    nt, nc = U.shape
    Bp = np.zeros_like(U)
    ind_start = np.full(nc, -1)
    ind_end = np.full(nc, -1)
    act = np.zeros(nc, int)
    phase = np.zeros(nc, int)
    started = np.zeros((nt, nc), bool) if return_state else None
    for i in range(1, nt):
        up, uc = U[i - 1], U[i]
        c = (up > 720) & (uc <= 720) & ((act == 0) | (act == 1)) & ((phase == 0) | (phase == 3))
        ind_start[c] = i; act[c] = 1; phase[c] = 1
        c = (up > 680) & (uc <= 680) & (act == 1) & (phase == 1)
        ind_end[c] = i; act[c] = 0; phase[c] = 1
        c = (uc >= 800) & (up < 800) & (act == 0)
        ind_start[c] = i; act[c] = 2; phase[c] = 2
        c = (act == 2) & (uc > 840) & (up <= 840) & (phase == 2)
        ind_end[c] = i; act[c] = 3; phase[c] = 2
        c = (uc >= 1200) & (up < 1200) & (phase == 2) & (act == 3)
        ind_start[c] = i; act[c] = 3; phase[c] = 3
        c = (phase == 3) & (uc > 1240) & (up <= 1240) & (act == 3)
        ind_end[c] = i; act[c] = 1; phase[c] = 3
        for col in np.nonzero(ind_end != -1)[0]:
            p = phase[col]
            if p in ENERGY:
                centre, const = ENERGY[p]
                a, b = ind_start[col], ind_end[col]
                Bp[a:b + 1, col] = const * base_spline((U[a:b + 1, col] - centre) / 10.0)
                ind_start[col] = -1; ind_end[col] = -1
        if return_state:
            started[i] = ind_start != -1
    if return_state:
        return Bp, started
    return Bp


# --- SHEForwardSolv.m -----------------------------------------------------
def she_forward_solve(x, t, F, G, a, b):
    """Crank-Nicolson for (a V_x)_x = b V_t with Dirichlet data F at x(1) and G at x(end).

    a and b are fields of size (N, n); time level j uses a(j,:), b(j,:) for both halves of
    the step, as in OneTimeStep. Initial value: mean(F(1), G(1)) everywhere.
    """
    N, n = len(t), len(x)
    dt, dx = t[1] - t[0], x[1] - x[0]
    V = np.zeros((N, n))
    V[0] = 0.5 * (F[0] + G[0])
    if np.ndim(a) == 0:
        a = a * np.ones((N, n))
    if np.ndim(b) == 0:
        b = b * np.ones((N, n))
    c = dt / 2.0 / dx**2
    ab = np.zeros((3, n - 2))
    for j in range(1, N):
        ah = 0.5 * (a[j, 1:] + a[j, :-1])           # m-1 half-node values
        bi = b[j, 1:-1]
        lo, hi = ah[:-1] * c, ah[1:] * c          # A(i,i), A(i,i+2) in MATLAB's m-2 x m matrix
        Vo = V[j - 1]
        AV = lo * Vo[:-2] - (lo + hi) * Vo[1:-1] + hi * Vo[2:]
        rhs = bi * Vo[1:-1] + AV
        rhs[0] += F[j] * lo[0]
        rhs[-1] += G[j] * hi[-1]
        ab[0, 1:] = -hi[:-1]
        ab[1] = bi + lo + hi
        ab[2, :-1] = -lo[1:]
        V[j, 1:-1] = solve_banded((1, 1), ab, rhs)
        V[j, 0], V[j, -1] = F[j], G[j]
    return V


# --- CreateTestExample2_9.m / CreateTestExample2_10.m -----------------------
F_KNOTS = {
    "29": (60 * np.array([0, 2, 3, 6, 7, 9, 10, 12, 20, 21, 22, 23, 25, 26, 27, 28, 30, 32, 35, 38, 40,
                          42, 44, 45], float),
           np.array([1200, 1170, 1160, 1100, 1090, 950, 900, 850, 700, 680, 670, 660, 620, 600, 580, 550,
                     400, 350, 330, 320, 310, 306, 304, 300], float)),
    "210": (60 * np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17, 18, 19, 20, 21, 22, 24,
                           27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45], float),
            np.array([1200, 1195, 1189, 1170, 1100, 900, 690, 500, 380, 360, 380, 400, 750, 1200, 1250, 1280,
                      1310, 1320, 1330, 1332, 1340, 1350, 1352, 1353, 1354, 1356, 1340, 1320, 1298, 1260,
                      1220, 1150, 900, 650, 500, 450, 420, 410, 400, 399], float)),
}
L_SLAB = 55e-3


def surface_temperature(example, t):
    tv, uv = F_KNOTS[example]
    return csape(tv, uv)(t)


def create_test_example(example="210", n=201, dt=0.5, n_picard=10, keep_history=False):
    """CreateTestExample2_9 / 2_10: symmetric problem on [0, 2L], global Picard iteration."""
    tv, _ = F_KNOTS[example]
    Tend = tv[-1]
    m = int(round(Tend / dt))
    t = np.linspace(0.0, Tend, m)
    f = surface_temperature(example, t)
    x1 = np.linspace(0.0, L_SLAB, n)
    x2 = np.linspace(0.0, 2 * L_SLAB, 2 * (n - 1) + 1)
    U_old = np.mean(f) * np.ones((m, len(x2)))
    A = thermal_conductivity(U_old)
    B = density_specific_heat(U_old)
    err = np.zeros(n_picard)
    hist = []
    for j in range(n_picard):
        U_new = she_forward_solve(x2, t, f, f, A, B)
        err[j] = np.linalg.norm(U_new - U_old)
        U_old = U_new
        A = thermal_conductivity(U_old)
        B = density_specific_heat(U_old)
        Bp = phase_energy(U_old)
        B = B + Bp
        if keep_history:
            hist.append(U_old[:, :n].copy())
    out = dict(x=x1, t=t, Tend=Tend, L=L_SLAB, f=f, U=U_old[:, :n], B=B[:, :n], Bp=Bp[:, :n],
               err=err, U_full=U_old)
    if keep_history:
        out["hist"] = hist
    return out


# --- the original test problem in the form used by our solvers ---------------
def original_material():
    """Material with the original tables, E_p of PhaseEnergy.m and our causal phase rule.

    On both examples the causal rule and the completion rule of PhaseEnergy.m give the
    same b_p field, because every transition that starts also ends.
    """
    from .model import Material, PHASE_A, PHASE_B, PHASE_C

    class OriginalMaterial(Material):
        def a(self, u):
            return thermal_conductivity(u)

        def bn(self, u):
            return density_specific_heat(u)

    trans = {PHASE_A: (680.0, 720.0, 1.00e7, -1, PHASE_B),
             PHASE_B: (800.0, 840.0, 2.14e7, +1, PHASE_C),
             PHASE_C: (1200.0, 1240.0, 3.14e7, +1, PHASE_A)}
    u = np.arange(0.0, 1400.01, 1.0)
    return OriginalMaterial(transitions=trans, table=np.c_[u, thermal_conductivity(u), density_specific_heat(u)])


def original_experiment(sigma=3.0, seed=2026, example="210", nx=201):
    """Records of the original generator (written by make_data.py) with added normally distributed noise."""
    import os
    from .forward import Grid
    res = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results"))
    d = np.load(os.path.join(res, "berntsson_ex%s.npz" % example))
    t = d["t"]
    grid = Grid(L_SLAB, float(t[-1]), nx, len(t) - 1)
    g, h = d["g"].copy(), d["h"].copy()
    rng = np.random.default_rng(seed)
    gd = g + sigma * rng.standard_normal(g.size)
    hd = h + sigma * rng.standard_normal(h.size)
    gd[0] = hd[0] = 1200.0
    return dict(grid=grid, mat=original_material(), f=d["f"].copy(), U=d["U"].T.copy(), Bp=d["Bp"].T.copy(),
                g=g, h=h, gd=gd, hd=hd, sigma=sigma)
