"""Computing times (Table IV). Run on an otherwise idle machine, one job at a time.

usage: python timing.py <mode>
  sweep    : one sweep (best of 5), Algorithm 2 with 33 periods, and the growth with the number of
             samples n (records of the original generator with dt = 2, 1, 0.5, 0.25, 0.125 s); single core
  itr      : one outer step of ITR at n = 5400 (assembly of K_0 and decomposition) with the BLAS threads
             of the environment (run once with OPENBLAS_NUM_THREADS=1 and once with 6)
  itr5     : complete ITR run as used in the comparison: five outer steps with the L-curve
  itrscale : growth of one ITR outer step with the number of samples
"""
import os
import sys
import time

import numpy as np

from ihcp import sideways as sw
from ihcp.berntsson import original_experiment, create_test_example, original_material
from ihcp.forward import Grid
from ihcp.model import L_SENSOR, L_SLAB, U0, h1_norm

mode = sys.argv[1] if len(sys.argv) > 1 else "sweep"
RES = "../results"
os.makedirs(RES, exist_ok=True)
FB = 8
PERIODS = np.geomspace(15.0, 300.0, 33)
threads = os.environ.get("OPENBLAS_NUM_THREADS", "?")

if mode == "sweep":
    E = original_experiment(3.0, 2026)
    grid, mat = E["grid"], E["mat"]
    nrm = lambda v: h1_norm(v, grid.dtau)
    ts = []
    for _ in range(5):
        t0 = time.time()
        sw.solve(mat, E["gd"], E["hd"], L_SENSOR, L_SLAB, grid.T, U0, 2 * np.pi / 88.8, return_field=False, flux_band=FB)
        ts.append(time.time() - t0)
    print("one sweep (n = %d): best %.2f s, median %.2f s" % (len(E["f"]), min(ts), np.median(ts)), flush=True)
    t_auto = np.inf
    for _ in range(3):
        t0 = time.time()
        r = sw.solve_auto(mat, E["gd"], E["hd"], L_SENSOR, L_SLAB, grid.T, U0, periods=PERIODS, norm=nrm, return_field=False, flux_band=FB)
        t_auto = min(t_auto, time.time() - t0)
    print("Algorithm 2 with 33 periods (best of 3): %.1f s ; selected period %.1f s" % (t_auto, r["period"]), flush=True)
    rows = [[len(E["f"]), min(ts), np.median(ts), t_auto]]
    scal = []
    for dt in (2.0, 1.0, 0.5, 0.25, 0.125):
        cache = RES + "/orig_ex210_n201_dt%g.npz" % dt
        if os.path.exists(cache):
            D = np.load(cache); t, f, g, h = D["t"], D["f"], D["g"], D["h"]
        else:
            D = create_test_example("210", n=201, dt=dt)
            t, f = D["t"], D["f"]
            gg = Grid(L_SLAB, float(t[-1]), 201, len(t) - 1)
            g, h = gg.at(D["U"].T, L_SENSOR), D["U"][:, -1].copy()
            np.savez_compressed(cache, t=t, f=f, g=g, h=h)
        rng = np.random.default_rng(2026)
        gd = g + 3.0 * rng.standard_normal(g.size); hd = h + 3.0 * rng.standard_normal(h.size); gd[0] = hd[0] = U0
        best = np.inf
        for _ in range(3):
            t0 = time.time()
            sw.solve(original_material(), gd, hd, L_SENSOR, L_SLAB, float(t[-1]), U0, 2 * np.pi / 88.8, return_field=False, flux_band=FB)
            best = min(best, time.time() - t0)
        scal.append([len(t), best])
        print("sweep with n = %6d samples: %.2f s" % (len(t), best), flush=True)
    np.savetxt(RES + "/timing_sweep.csv", np.array(rows), delimiter=",", header="n,sweep_best,sweep_median,algorithm2", comments="")
    np.savetxt(RES + "/scaling_sweep.csv", np.array(scal), delimiter=",", header="n,seconds", comments="")

elif mode == "itr":
    from ihcp.forward import sensor_response_matrix, solve_frozen
    from ihcp.tikhonov import H1Penalty, TikhonovStep, coefficient_fields
    E = original_experiment(3.0, 2026)
    grid, mat = E["grid"], E["mat"]
    nt = grid.nt
    U = np.full((grid.nx, nt + 1), float(U0)); A, B, _ = coefficient_fields(mat, U)
    pen = H1Penalty(nt, grid.dtau, grid.dtau)
    tK, tS = np.inf, np.inf
    for _ in range(2):
        t0 = time.time()
        V = solve_frozen(grid, A, B, np.full(nt + 1, float(U0)), E["hd"], U0)
        K = sensor_response_matrix(grid, A, B, L_SENSOR)
        tK = min(tK, time.time() - t0)
        t0 = time.time()
        step = TikhonovStep(K, (E["gd"] - grid.at(V, L_SENSOR))[1:], pen)
        tS = min(tS, time.time() - t0)
        del step, K
    print("ITR one outer step (best of 2), n = %d, BLAS threads %s: assembly %.1f s, decomposition %.1f s, total %.1f s" % (nt + 1, threads, tK, tS, tK + tS), flush=True)
    with open(RES + "/timing_itr.csv", "a") as fh:
        fh.write("%s,%d,%.2f,%.2f,%.2f\n" % (threads, nt + 1, tK, tS, tK + tS))

elif mode == "itr5":
    # complete ITR run as used in the comparison: five outer steps with the L-curve
    from ihcp.tikhonov import iterate
    E = original_experiment(3.0, 2026)
    t0 = time.time()
    out = iterate(E["grid"], E["mat"], E["gd"], E["hd"], U0, L_SENSOR, n_iter=5, f_exact=E["f"], residual_weight=E["grid"].dtau,
                  lam_grid=np.logspace(-8, 4, 241), verbose=False)
    tt = time.time() - t0
    print("ITR, five outer steps with the L-curve, BLAS threads %s: %.1f s (errors %s)" % (threads, tt, np.round(out["hist"]["err"], 1).tolist()), flush=True)
    with open(RES + "/timing_itr5.csv", "a") as fh:
        fh.write("%s,%.2f\n" % (threads, tt))

elif mode == "itrscale":
    # growth of one ITR outer step with the number of samples (records of the generator with dt = 2 .. 0.25 s)
    from ihcp.forward import sensor_response_matrix, solve_frozen
    from ihcp.tikhonov import H1Penalty, TikhonovStep, coefficient_fields
    mat = original_material()
    for dt in (2.0, 1.0, 0.5, 0.25):
        D = np.load(RES + "/orig_ex210_n201_dt%g.npz" % dt)
        t, g, h = D["t"], D["g"], D["h"]
        grid = Grid(L_SLAB, float(t[-1]), 201, len(t) - 1)
        nt = grid.nt
        rng = np.random.default_rng(2026)
        gd = g + 3.0 * rng.standard_normal(g.size); hd = h + 3.0 * rng.standard_normal(h.size); gd[0] = hd[0] = U0
        U = np.full((grid.nx, nt + 1), float(U0)); A, B, _ = coefficient_fields(mat, U)
        pen = H1Penalty(nt, grid.dtau, grid.dtau)
        tK, tS = np.inf, np.inf
        for _ in range(2 if nt < 8000 else 1):
            t0 = time.time()
            V = solve_frozen(grid, A, B, np.full(nt + 1, float(U0)), hd, U0)
            K = sensor_response_matrix(grid, A, B, L_SENSOR)
            tK = min(tK, time.time() - t0)
            gb = K.nbytes / 2 ** 30
            t0 = time.time()
            step = TikhonovStep(K, (gd - grid.at(V, L_SENSOR))[1:], pen)
            tS = min(tS, time.time() - t0)
            del step, K
        print("ITR one outer step, n = %5d, BLAS threads %s: assembly %.1f s, decomposition %.1f s, total %.1f s; K alone %.2f GB" % (
            nt + 1, threads, tK, tS, tK + tS, gb), flush=True)
        with open(RES + "/scaling_itr.csv", "a") as fh:
            fh.write("%s,%d,%.2f,%.2f,%.2f,%.3f\n" % (threads, nt + 1, tK, tS, tK + tS, gb))
print("done")
