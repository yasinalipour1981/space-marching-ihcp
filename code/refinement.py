"""Refinement study at the working cut-off period and further numbers quoted in the text.

usage: python refinement.py [R|X|I|S|L|all]
 R. refinement at the working cut-off period 88.8 s: for records of the generator on (201, 0.5 s),
    (201, 0.25 s), (401, 0.5 s), (401, 0.25 s) and direct grids 129 / 257 / 513:
      exact data (pure discretisation effect), and noisy data as the mean over ten realisations
      (delta = 3 C per sample; for the 0.25 s records also 3*sqrt(2) C, the same spectral density)
 X. differences between the records of the generator on the four grids
 I. both methods on records of the generator on a grid four times finer in space and time,
    sampled at the 5400 times of the main experiment
 S. times of the transitions at the surface of the exact solution
 L. local ratios M_k / m_k at the switching times of the exact records (sharper Lipschitz constant)
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import CubicSpline

from ihcp import sideways as sw
from ihcp.berntsson import original_experiment, original_material
from ihcp.forward import Grid
from ihcp.model import L_SENSOR, L_SLAB, U0, h1_norm

FB = 8
RES = "../results"
os.makedirs(RES, exist_ok=True)
RECS = [(201, 0.5), (201, 0.25), (401, 0.5), (401, 0.25)]
what = sys.argv[1] if len(sys.argv) > 1 else "all"


def load(n, dt):
    D = np.load(RES + "/orig_ex210_n%d_dt%g.npz" % (n, dt))
    return D["t"], D["f"], D["g"], D["h"]


def job(args):
    n, dt, nx_sub, nsteps, sigma, seed, P = args
    t, f, g, h = load(n, dt)
    grid = Grid(L_SLAB, float(t[-1]), 201, len(t) - 1)
    mat = original_material()
    if sigma > 0:
        rng = np.random.default_rng(seed)
        g = g + sigma * rng.standard_normal(g.size); h = h + sigma * rng.standard_normal(h.size); g[0] = h[0] = U0
    fc = sw.solve(mat, g, h, L_SENSOR, L_SLAB, grid.T, U0, 2 * np.pi / P, nx_sub=nx_sub, nsteps=nsteps, flux_band=FB, return_field=False)["f"]
    return [n, dt, nx_sub, nsteps, sigma, seed, P, h1_norm(fc - f, grid.dtau)]


if __name__ == "__main__":
    if what in ("all", "R"):
        jobs = []
        for n, dt in RECS:
            for nx_sub in (129, 257, 513):
                jobs.append((n, dt, nx_sub, 80, 0.0, 0, 88.8))
                jobs.append((n, dt, nx_sub, 80, 0.0, 0, 10.0))
                sig = [3.0] + ([3.0 * np.sqrt(2.0)] if dt == 0.25 else [])
                for s in sig:
                    jobs += [(n, dt, nx_sub, 80, s, k, 88.8) for k in range(1, 11)]
            jobs.append((n, dt, 129, 320, 0.0, 0, 88.8))
            jobs += [(n, dt, 129, 320, 3.0, k, 88.8) for k in range(1, 11)]
        with Pool(int(os.environ.get("IHCP_NCORES", "8"))) as pool:
            rows = np.array(pool.map(job, jobs, chunksize=1))
        np.savetxt(RES + "/refinement2.csv", rows, delimiter=",", comments="", header="n_rec,dt_rec,nx_direct,nsteps,sigma,seed,period,err")
        print("=== R. refinement at rho = 88.8 s (N_x = 80 unless stated)")
        for n, dt in RECS:
            for nx_sub in (129, 257, 513):
                m = rows[(rows[:, 0] == n) & (rows[:, 1] == dt) & (rows[:, 2] == nx_sub) & (rows[:, 3] == 80)]
                ex = m[(m[:, 4] == 0) & (m[:, 6] == 88.8)][0, 7]; ex10 = m[(m[:, 4] == 0) & (m[:, 6] == 10.0)][0, 7]
                a = m[np.isclose(m[:, 4], 3.0)][:, 7]
                msg = "records (%d, %.2f s), direct %3d: exact data %.2f (rho = 10 s: %.2f) | delta = 3: mean %.1f +- %.1f" % (n, dt, nx_sub, ex, ex10, a.mean(), a.std())
                b = m[np.isclose(m[:, 4], 3.0 * np.sqrt(2.0))][:, 7]
                if len(b):
                    msg += " | delta = 3 sqrt 2: mean %.1f +- %.1f" % (b.mean(), b.std())
                print(msg)
            m = rows[(rows[:, 0] == n) & (rows[:, 1] == dt) & (rows[:, 3] == 320)]
            print("records (%d, %.2f s), direct 129, N_x = 320: exact %.2f | delta = 3: mean %.1f" % (n, dt, m[m[:, 4] == 0][0, 7], m[m[:, 4] > 0][:, 7].mean()), flush=True)

    if what in ("all", "X"):
        print("=== X. records of the generator on finer grids against the grid of the experiments (201, 0.5 s)")
        t0, f0, g0, h0 = load(201, 0.5)
        for n, dt in RECS[1:]:
            t, f, g, h = load(n, dt)
            gi, hi, fi = CubicSpline(t, g)(t0), CubicSpline(t, h)(t0), CubicSpline(t, f)(t0)
            print("(%d, %.2f s): g rms %.4f max %.4f C ; h rms %.4f max %.4f C ; f max %.5f C" % (
                n, dt, np.sqrt(np.mean((gi - g0) ** 2)), np.abs(gi - g0).max(), np.sqrt(np.mean((hi - h0) ** 2)), np.abs(hi - h0).max(), np.abs(fi - f0).max()), flush=True)

    if what in ("all", "I"):
        # both methods on records of the generator on a grid 4 x finer in space and time, sampled at the 5400 times
        print("=== I. records of the generator on (801, 0.125 s), sampled at the times of the experiment; seed 2026", flush=True)
        from ihcp.berntsson import create_test_example
        from ihcp.tikhonov import iterate
        cache = RES + "/orig_ex210_n801_dt0.125.npz"
        if os.path.exists(cache):
            D = np.load(cache); tf, ff, gf, hf = D["t"], D["f"], D["g"], D["h"]
        else:
            D = create_test_example("210", n=801, dt=0.125)
            tf, ff = D["t"], D["f"]
            gg = Grid(L_SLAB, float(tf[-1]), 801, len(tf) - 1)
            gf, hf = gg.at(D["U"].T, L_SENSOR), D["U"][:, -1].copy()
            np.savez_compressed(cache, t=tf, f=ff, g=gf, h=hf)
        E0 = original_experiment(3.0, 2026)
        grid, mat, f, t = E0["grid"], E0["mat"], E0["f"], E0["grid"].t
        g, h = CubicSpline(tf, gf)(t), CubicSpline(tf, hf)(t)
        print("   fine records against the records of the experiment: g rms %.4f max %.4f C, h rms %.4f max %.4f C" % (
            np.sqrt(np.mean((g - E0["g"]) ** 2)), np.abs(g - E0["g"]).max(), np.sqrt(np.mean((h - E0["h"]) ** 2)), np.abs(h - E0["h"]).max()), flush=True)
        nrm = lambda v: h1_norm(v, grid.dtau)
        PERIODS = np.geomspace(15.0, 300.0, 33)
        lam_scan = np.logspace(-6, 0, 121)
        rows = []
        for sigma in (0.1, 0.3, 3.0):
            rng = np.random.default_rng(2026)
            gd = g + sigma * rng.standard_normal(g.size); hd = h + sigma * rng.standard_normal(h.size); gd[0] = hd[0] = U0
            r = sw.solve_auto(mat, gd, hd, L_SENSOR, L_SLAB, grid.T, U0, periods=PERIODS, norm=nrm, return_field=False, flux_band=FB)
            errs = np.array([nrm(c - f) for c in r["candidates"]])
            keep = {}

            def cb(k, step, f=None, **kw):
                if k == 5:
                    ee = np.array([nrm(np.concatenate([[U0], step.solve(l) + U0]) - E0["f"]) for l in lam_scan])
                    keep["best"] = ee.min()
            out = iterate(grid, mat, gd, hd, U0, L_SENSOR, n_iter=5, f_exact=E0["f"], residual_weight=grid.dtau,
                          lam_grid=np.logspace(-8, 4, 241), callback=cb, verbose=False)
            rows.append([sigma, nrm(r["f"] - f), errs.min(), out["hist"]["err"][-1], keep["best"]])
            print("   delta = %-4g sideways rule %.1f, best %.1f | ITR L-curve %.1f, best %.1f" % tuple(rows[-1]), flush=True)
        np.savetxt(RES + "/fine_records_orig.csv", np.array(rows), delimiter=",", comments="", header="sigma,sw_qo,sw_best,itr_lcurve,itr_best")

    if what in ("all", "S", "L"):
        E = original_experiment(3.0, 2026)
        grid, mat, t = E["grid"], E["mat"], E["grid"].t
        dt = grid.dt
        print("=== S. transitions at the surface (exact solution)")
        bp0 = E["Bp"][0]
        act = bp0 > 0
        edges = np.flatnonzero(np.diff(act.astype(int)))
        for a, b in zip(edges[::2], edges[1::2]):
            print("   active from t = %.1f to %.1f s, peak %.3e at t = %.1f s" % (t[a + 1], t[b], bp0[a:b + 1].max(), t[a + np.argmax(bp0[a:b + 1])]))
        print("=== L. local constants at the switching times of the exact records, 0 <= x <= L1")
        from transversality import constants
        i1 = grid.sensor(L_SENSOR)[0] + 1
        rows = E["U"][: i1 + 1]
        eta = 20.0
        m_g, M_g, _, _, _ = constants(rows, t, mat, eta)
        eps0 = m_g * eta / (3 * M_g)
        ratios, mks, Mks = [], [], []
        for v in rows:
            ph = sw.phase_trace(v, mat.transitions)
            idx = np.where(np.diff(ph) != 0)[0] + 1
            starts = np.r_[0, idx]
            vt = np.abs(np.gradient(v, dt))
            for k, j in enumerate(idx):
                v1, v2, _, s_, _ = mat.transitions[int(ph[j - 1])]
                c = v1 if s_ < 0 else v2
                tau = t[j - 1] + (c - v[j - 1]) / (v[j] - v[j - 1]) * dt
                before = np.arange(starts[k], j)
                d_b = -s_ * (v[before] - c)
                near = d_b < eta
                mk = np.min(d_b[near] / np.maximum(tau - t[before][near], 1e-12))       # best constant in (T1) at this switch
                win = (t >= tau - eps0 / mk - dt) & (t <= tau + dt)
                Mk = vt[win].max()                                                       # Lipschitz constant of v just before the switch
                ratios.append(Mk / mk); mks.append(mk); Mks.append(Mk)
        ratios = np.array(ratios)
        print("   global: m = %.3f, M = %.3f, M/m = %.2f, eps0 = %.3f" % (m_g, M_g, M_g / m_g, eps0))
        print("   local: m_k in [%.3f, %.3f], M_k in [%.3f, %.3f], M_k/m_k: max %.3f, median %.3f (%d switches)" % (
            min(mks), max(mks), min(Mks), max(Mks), ratios.max(), np.median(ratios), len(ratios)))
    print("done")
