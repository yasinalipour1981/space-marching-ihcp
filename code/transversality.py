"""Transversality constants (Definition 4.1) of the computed records U(x, .) at all 81 levels of the
march, for every cut-off period of the grid, every noise level and ten noise realisations, plus the
exact data. Original data generator, band-limited flux. Output ../results/transversality.csv.
"""
import os
from multiprocessing import Pool

import numpy as np

from ihcp import sideways as sw
from ihcp.berntsson import original_experiment
from ihcp.model import L_SENSOR, L_SLAB, U0

FB = 8
PERIODS = np.geomspace(15.0, 300.0, 33)
SIGMAS = [0.1, 0.3, 1.0, 3.0, 10.0]
RES = "../results"
os.makedirs(RES, exist_ok=True)
ETA = 20.0


def constants(rows, t, mat, eta=ETA):
    """m (min crossing rate within eta of the exit temperatures), M (max |u_t|), window and T3 flags."""
    dt = t[1] - t[0]
    M = np.abs(np.gradient(rows, dt, axis=1)).max()
    m_all, ok_far, ok_window, n_switch = np.inf, True, True, 0
    for v in rows:
        ph = sw.phase_trace(v, mat.transitions)
        idx = np.where(np.diff(ph) != 0)[0] + 1
        starts = np.r_[0, idx]
        for k, j in enumerate(idx):
            n_switch += 1
            p_old = ph[j - 1]
            v1, v2, _, s, _ = mat.transitions[int(p_old)]
            c = v1 if s < 0 else v2
            tau = t[j - 1] + (c - v[j - 1]) / (v[j] - v[j - 1]) * dt
            before = np.arange(starts[k], j)
            d_before = -s * (v[before] - c)
            near = d_before < eta
            if near.any():
                m_all = min(m_all, np.min(d_before[near] / np.maximum(tau - t[before][near], 1e-12)))
            after = np.arange(j, len(v))
            d_after = s * (v[after] - c)
            if (d_after >= eta).any():
                reach = int(np.argmax(d_after >= eta))
            else:
                reach = len(after) - 1; ok_window = False
            seg = slice(0, reach + 1)
            m_all = min(m_all, np.min(d_after[seg] / np.maximum(t[after][seg] - tau, 1e-12)))
        p_last = int(ph[-1]); v1, v2, _, s, _ = mat.transitions[p_last]; c = v1 if s < 0 else v2
        last = np.arange(starts[-1], len(v))
        ok_far &= bool(np.all(-s * (v[last] - c) >= eta))
    return m_all, M, ok_far, ok_window, n_switch / len(rows)


def job(args):
    sigma, seed, P = args
    E = original_experiment(max(sigma, 1e-9), seed)
    g, h = (E["g"], E["h"]) if sigma == 0 else (E["gd"], E["hd"])
    r = sw.solve(E["mat"], g, h, L_SENSOR, L_SLAB, E["grid"].T, U0, 2 * np.pi / P, return_field=True, flux_band=FB)
    m, M, ok_far, ok_window, nsw = constants(r["Uin"], E["grid"].t, E["mat"])
    return [sigma, seed, P, m, M, float(ok_far), float(ok_window), nsw, m * ETA / (3 * M)]


if __name__ == "__main__":
    jobs = [(0.0, 2026, P) for P in PERIODS] + [(s, k, P) for s in SIGMAS for k in [2026] + list(range(1, 11)) for P in PERIODS]
    with Pool(int(os.environ.get("IHCP_NCORES", "8"))) as pool:
        rows = np.array(pool.map(job, jobs, chunksize=4))
    np.savetxt(RES + "/transversality.csv", rows, delimiter=",", comments="",
               header="sigma,seed,period,m,M,ok_T3,ok_window,switches_per_record,eps0_eta20")
    print("exact data, all periods: m in [%.3f, %.3f], M in [%.2f, %.2f], eps0 in [%.3f, %.3f], T3 ok %d/%d, window ok %d/%d" % (
        rows[:33, 3].min(), rows[:33, 3].max(), rows[:33, 4].min(), rows[:33, 4].max(), rows[:33, 8].min(), rows[:33, 8].max(),
        int(rows[:33, 5].sum()), 33, int(rows[:33, 6].sum()), 33))
    for s in SIGMAS:
        m = rows[rows[:, 0] == s]
        print("delta=%-4g %d records: m in [%.3f, %.3f] (median %.3f), M in [%.2f, %.2f], eps0 in [%.3f, %.3f], T3 ok %d, window ok %d, switches/record %.2f..%.2f" % (
            s, len(m), m[:, 3].min(), m[:, 3].max(), np.median(m[:, 3]), m[:, 4].min(), m[:, 4].max(), m[:, 8].min(), m[:, 8].max(),
            int(m[:, 5].sum()), int(m[:, 6].sum()), m[:, 7].min(), m[:, 7].max()))
        sel = m[np.isclose(m[:, 2], 88.8, atol=0.5)]
        if len(sel):
            print("     at P = 88.8 s: m in [%.3f, %.3f], eps0 in [%.3f, %.3f]" % (sel[:, 3].min(), sel[:, 3].max(), sel[:, 8].min(), sel[:, 8].max()))
    print("done")
