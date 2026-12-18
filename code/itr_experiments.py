"""Experiments with the ITR method on the records of the original data generator. Results go to ../results/.

usage: python itr_experiments.py <mode>
  final  : seed 2026, delta = 3, 15 outer iterations with the L-curve; stores what the figures need
           (convergence history, singular values, error against lambda at k = 5)
  fixed  : seed 2026, delta = 3, six outer iterations with the fixed lambda = 4.4e-4 of
           Ngendahayo et al. (2026) (first row of Table III)
  qo     : seed 2026, delta = 3, lambda chosen by the quasi-optimality rule in every outer step
  paired : seeds 1..10 (and 2026), five noise levels, L-curve and best lambda at k = 5 (Table V);
           resumable; IHCP_ITR_WORKERS parallel runs (default 4), each with the BLAS threads of
           the environment
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from ihcp.berntsson import original_experiment
from ihcp.model import L_SENSOR, U0, h1_norm
from ihcp.tikhonov import iterate

mode = sys.argv[1] if len(sys.argv) > 1 else "paired"
RES = "../results"
os.makedirs(RES, exist_ok=True)
SIGMAS = [0.1, 0.3, 1.0, 3.0, 10.0]
lam_grid = np.logspace(-8, 4, 241)
lam_scan = np.logspace(-6, 0, 121)


def best_lambda(step, f, grid):
    errs = np.array([h1_norm(np.concatenate([[U0], step.solve(l) + U0]) - f, grid.dtau) for l in lam_scan])
    return lam_scan[errs.argmin()], errs.min()


if mode == "final":
    E = original_experiment(3.0, 2026)
    grid, mat, f = E["grid"], E["mat"], E["f"]
    store = {}
    lam_err = np.logspace(np.log10(6.9e-5), np.log10(0.11), 60)

    def on_step(k, step, V, f, U, Bp, lam, gt):
        if k == 1:
            store["k1_V"], store["k1_U"], store["k1_f"], store["k1_lam"] = V[:, ::10].copy(), U[:, ::10].copy(), f.copy(), lam
            Uk, sk, _ = np.linalg.svd(step.K, full_matrices=False)
            store["k1_sigma"], store["k1_fourier"] = sk, np.abs(Uk.T @ gt)
            del Uk
        if k == 5:
            rho, eta = step.curve(lam_grid)
            store["k5_rho"], store["k5_eta"], store["k5_lam"] = rho, eta, lam
            store["k5_corner"] = np.array(step.curve(np.array([lam]))).ravel()
            store["k5_f"], store["k5_U"], store["k5_Bp"] = f.copy(), U[:, ::10].copy(), Bp[:, ::10].copy()
            store["k5_active"] = (Bp > 0)[:, ::10].copy()
            store["k5_err_lam"] = np.array([h1_norm(np.concatenate([[U0], step.solve(l) + U0]) - E["f"], grid.dtau) for l in lam_err])
            store["k5_f_large"] = np.concatenate([[U0], step.solve(5.1e-2) + U0])
            lb, eb = best_lambda(step, E["f"], grid)
            store["k5_lam_best"], store["k5_err_best"] = lb, eb
            store["k5_f_best"] = np.concatenate([[U0], step.solve(lb) + U0])
        if k == 7:
            store["k7_f_small"] = np.concatenate([[U0], step.solve(4.2e-6) + U0])

    t0 = time.time()
    out = iterate(grid, mat, E["gd"], E["hd"], U0, L_SENSOR, n_iter=15, f_exact=f, residual_weight=grid.dtau,
                  lam_grid=lam_grid, callback=on_step)
    total = time.time() - t0
    print("total wall time %.1f s for 15 outer iterations; best lambda at k=5: %.3e err %.1f" % (total, store["k5_lam_best"], store["k5_err_best"]))
    np.savez_compressed(RES + "/base_full_210.npz", t=grid.t, x=grid.x, f_exact=f, lam_grid=lam_grid, lam_err=lam_err, total_time=total,
                        f_last=out["f"], **out["hist"], **store)

elif mode == "fixed":
    E = original_experiment(3.0, 2026)
    t0 = time.time()
    out = iterate(E["grid"], E["mat"], E["gd"], E["hd"], U0, L_SENSOR, n_iter=6, lam=4.4e-4, f_exact=E["f"],
                  residual_weight=E["grid"].dtau)
    print("fixed lambda 4.4e-4: errors per step", np.round(out["hist"]["err"], 1), flush=True)
    np.savez_compressed(RES + "/itr_fixed.npz", f=out["f"], total_time=time.time() - t0, **out["hist"])

elif mode == "qo":
    from ihcp.tikhonov import H1Penalty, TikhonovStep, coefficient_fields
    from ihcp.forward import sensor_response_matrix, solve_frozen
    E = original_experiment(3.0, 2026)
    grid, mat, f = E["grid"], E["mat"], E["f"]
    nt = grid.nt
    lam_q = np.geomspace(1e-5, 1e-1, 81)

    def pick(step):
        sols = np.array([step.solve(l) for l in lam_q])
        d = np.array([h1_norm(np.concatenate([[0.0], sols[i + 1] - sols[i]]), grid.dtau) for i in range(len(lam_q) - 1)])
        return lam_q[int(d.argmin())], d

    pen = H1Penalty(nt, grid.dtau, grid.dtau)
    U = np.full((grid.nx, nt + 1), float(U0)); A, B, Bp = coefficient_fields(mat, U)
    left = np.full(nt + 1, float(U0)); rows = []
    f_prev = np.full(nt + 1, float(U0))
    for k in range(1, 7):
        t0 = time.time()
        V = solve_frozen(grid, A, B, left, E["hd"], U0)
        gt = (E["gd"] - grid.at(V, L_SENSOR))[1:]
        step = TikhonovStep(sensor_response_matrix(grid, A, B, L_SENSOR), gt, pen)
        lam_k, dq = pick(step)
        f_new = np.concatenate([[float(U0)], step.solve(lam_k) + U0])
        U_new = solve_frozen(grid, A, B, f_new, E["hd"], U0)
        A, B, Bp = coefficient_fields(mat, U_new)
        err = h1_norm(f_new - f, grid.dtau)
        rows.append([k, lam_k, err, h1_norm(f_new - f_prev, grid.dtau)])
        print("k=%d: QO lambda=%.3e err=%.1f step=%.3e  (%.0f s)" % (k, lam_k, err, rows[-1][3], time.time() - t0), flush=True)
        U, f_prev = U_new, f_new
    np.savez_compressed(RES + "/base_qo_210.npz", rows=np.array(rows), f=f_prev, lam_q=lam_q, qo=dq)


def paired_job(args):
    sigma, seed = args
    E = original_experiment(sigma, seed)
    keep = {}

    def cb(k, step, f, **kw):
        if k == 5:
            keep["best"] = best_lambda(step, E["f"], E["grid"])
    t0 = time.time()
    out = iterate(E["grid"], E["mat"], E["gd"], E["hd"], U0, L_SENSOR, n_iter=5, f_exact=E["f"], residual_weight=E["grid"].dtau,
                  lam_grid=lam_grid, callback=cb, verbose=False)
    lam_b, err_b = keep["best"]
    return [sigma, seed, out["hist"]["lam"][-1], out["hist"]["err"][-1], lam_b, err_b, time.time() - t0]


if mode == "paired":
    out_csv = RES + "/itr_noise.csv"
    rows = np.atleast_2d(np.loadtxt(out_csv, delimiter=",", skiprows=1)).tolist() if os.path.exists(out_csv) else []
    done = {(round(r[0], 6), int(r[1])) for r in rows}
    jobs = [(s, k) for s in SIGMAS for k in [2026] + list(range(1, 11)) if (round(s, 6), k) not in done]
    print("%d runs to do, %d already done" % (len(jobs), len(rows)), flush=True)
    nw = int(os.environ.get("IHCP_ITR_WORKERS", "4"))
    with Pool(nw) as pool:
        for r in pool.imap_unordered(paired_job, jobs, chunksize=1):
            rows.append(r)
            print("sigma=%g seed=%d : L-curve lambda=%.3e err=%.1f | best lambda=%.3e err=%.1f | %.0f s" % tuple(r), flush=True)
            np.savetxt(out_csv, np.array(rows), delimiter=",", header="sigma,seed,lam_lcurve,err_lcurve,lam_opt,err_opt,seconds", comments="")
    rows = np.array(rows)
    for s in SIGMAS:
        m = rows[(rows[:, 0] == s) & (rows[:, 1] != 2026)]
        print("sigma=%-4g ten seeds: L-curve %.1f +- %.1f [%.1f, %.1f] | best %.1f +- %.1f [%.1f, %.1f]" % (
            s, m[:, 3].mean(), m[:, 3].std(), m[:, 3].min(), m[:, 3].max(), m[:, 5].mean(), m[:, 5].std(), m[:, 5].min(), m[:, 5].max()), flush=True)
print("done")
