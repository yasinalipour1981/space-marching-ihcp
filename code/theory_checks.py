"""Constants and checks quoted in Sections 2 to 5 of the paper.
Original data generator, band-limited flux (8 sampling intervals), selected period 88.8 s.

usage: python theory_checks.py [A|B|C|D|E|F|G|all]
 A. bounds and Lipschitz constants of the material on the temperature range of the experiments
 B. exact solution: transversality constants and the Lipschitz quotient of the memory term
 C. regularised solution at rho = 88.8 s: transversality, smoothed noise and its growth, the constant C
 D. bumps placed at the switching times and away from them
 E. norms of D_rho (maximum norm and l2 norm) for orders 4 and 2
 F. sensitivity to the latent energies
 G. norm used in the quasi-optimality rule, eleven noise realisations at five noise levels
"""
import copy
import os
import sys
from multiprocessing import Pool

import numpy as np

from ihcp import sideways as sw
from ihcp.berntsson import original_experiment, original_material, thermal_conductivity, density_specific_heat
from ihcp.model import L_SENSOR, L_SLAB, U0, h1_norm
from ihcp.spectral import SpectralDerivative
from transversality import constants

FB = 8
RHO = 88.8
WC = 2 * np.pi / RHO
PERIODS = np.geomspace(15.0, 300.0, 33)
SIGMAS = [0.1, 0.3, 1.0, 3.0, 10.0]
RES = "../results"
os.makedirs(RES, exist_ok=True)
what = sys.argv[1] if len(sys.argv) > 1 else "all"


def norm_job(args):
    sigma, seed = args
    E = original_experiment(sigma, seed)
    grid = E["grid"]; dtau = grid.dtau
    H1 = lambda v: h1_norm(v, dtau)
    r = sw.solve_auto(E["mat"], E["gd"], E["hd"], L_SENSOR, L_SLAB, grid.T, U0, periods=PERIODS, norm=H1, return_field=False, flux_band=FB)
    C = r["candidates"]
    errs = np.array([H1(c - E["f"]) for c in C])
    out = [sigma, seed, errs.min(), PERIODS[errs.argmin()]]
    for nrm in (H1, lambda v: np.sqrt(dtau * np.sum(v ** 2)), lambda v: np.abs(v).max()):
        d = np.array([nrm(C[i + 1] - C[i]) for i in range(len(PERIODS) - 1)])
        i = int(np.argmin(d))
        out += [PERIODS[i], errs[i], int(np.sum((d[1:-1] < d[:-2]) & (d[1:-1] < d[2:])))]
    return out


if __name__ == "__main__":
    E = original_experiment(3.0, 2026)
    grid, mat, f = E["grid"], E["mat"], E["f"]
    t, dt, n, T = grid.t, grid.dt, len(grid.t), grid.T
    nrm = lambda v: h1_norm(v, grid.dtau)
    solve = lambda g, h, m=mat, field=False, P=RHO: sw.solve(m, g, h, L_SENSOR, L_SLAB, T, U0, 2 * np.pi / P, return_field=field, flux_band=FB)

    # ------------------------------------------------------------------ A
    print("=== A. material on 300..1400 C (range of both examples)", flush=True)
    u = np.arange(300.0, 1400.0001, 0.1)
    a, bn = thermal_conductivity(u), density_specific_heat(u)
    alpha0, alpha1, beta0, beta1 = a.min(), a.max(), bn.min(), bn.max()
    gamma1, gamma2 = np.abs(np.gradient(a, u)).max(), np.abs(np.gradient(bn, u)).max()
    print("a in [%.2f, %.2f] W/(m C), max |a'| = %.4f ; b_n in [%.4e, %.4e], max |b_n'| = %.4e" % (alpha0, alpha1, gamma1, beta0, beta1, gamma2))
    u2 = np.arange(350.0, 1400.0001, 0.1)
    print("on 350..1400 only: a in [%.2f, %.2f], b_n in [%.4e, %.4e], slopes %.4f, %.4e" % (
        thermal_conductivity(u2).min(), thermal_conductivity(u2).max(), density_specific_heat(u2).min(), density_specific_heat(u2).max(),
        np.abs(np.gradient(thermal_conductivity(u2), u2)).max(), np.abs(np.gradient(density_specific_heat(u2), u2)).max()))
    EL = []
    for ph, (v1, v2, ep, s, tg) in mat.transitions.items():
        h = 0.25 * (v2 - v1)
        EL.append(ep * (2.0 / 3.0) / h ** 2)
        print("phase %d: [%g, %g], E = %.3e, h = %g, peak of b_p = %.4e, E L = %.4e" % (ph, v1, v2, ep, h, ep * (2.0 / 3.0) / h, EL[-1]))
    Emax_peak = max(ep * (2.0 / 3.0) / (0.25 * (v2 - v1)) for (v1, v2, ep, s, tg) in mat.transitions.values())
    beta_star = beta1 + Emax_peak
    ELmax = max(EL)
    print("beta_3 = %.4e, beta* = %.4e, beta_0/2 = %.4e, max E L = %.4e" % (Emax_peak, beta_star, beta0 / 2, ELmax), flush=True)

    # ------------------------------------------------------------------ B
    if what in ("all", "B"):
        print("=== B. exact solution, records u(x, .), 0 <= x <= L1", flush=True)
        i1 = grid.sensor(L_SENSOR)[0] + 1
        rows = E["U"][: i1 + 1]
        for eta in (20.0, 60.0):
            m, M, far, win, nsw = constants(rows, t, mat, eta)
            print("eta = %g: m = %.3f, M = %.3f, M/m = %.2f, eps0 = %.3f C, T3 %s, windows %s, switches per record %.1f; gamma_3 = %.3e" % (
                eta, m, M, M / m, m * eta / (3 * M), far, win, nsw, M / m * ELmax))
        rng = np.random.default_rng(7)
        for eps in (0.01, 0.1, 0.5, 1.0, 3.0):
            worst = 0.0
            for i in np.linspace(0, i1, 40).astype(int):
                v = rows[i]
                bv = sw.b_trace(mat, v)[1]
                for _ in range(20):
                    k = rng.integers(1, 40, size=6)
                    phi = sum(rng.standard_normal() * np.cos(np.pi * kk * t / T + rng.uniform(0, 6.28)) for kk in k)
                    phi /= np.abs(phi).max()
                    bw = sw.b_trace(mat, v + eps * phi)[1]
                    worst = max(worst, np.abs(bw - bv).max() / eps)
            print("   perturbation %.2f C: worst quotient %.4e (max E L = %.4e)" % (eps, worst, ELmax), flush=True)

    # ------------------------------------------------------------------ E (before C, C uses the factor)
    c4 = 1.60
    if what in ("all", "E", "C"):
        print("=== E. norms of D_rho, n = %d" % n, flush=True)
        for k, kind in ((4, "butter"), (2, "butter"), (2, "spline")):
            for P in ((40.0, 88.8, 200.0) if kind == "butter" else (88.8,)):
                wc = 2 * np.pi / P
                D = sw.SplineDerivative(n, dt, wc) if kind == "spline" else SpectralDerivative(n, dt, wc, shape="butter", order=k, stencil=2)
                Mx = np.empty((n, n)); e = np.zeros(n)
                for j in range(n):
                    e[j] = 1.0; Mx[:, j] = D.ddt(e); e[j] = 0.0
                rows_sum = np.abs(Mx).sum(1)
                sinf = rows_sum.max(); sint = rows_sum[n // 4: 3 * n // 4].max()
                msg = "order %d (%s), rho = %5.1f s: ||D||_inf = %.3f wc (interior rows %.3f wc)" % (k, kind, P, sinf / wc, sint / wc)
                if abs(P - 88.8) < 1e-9:
                    s2 = np.linalg.norm(Mx, 2)
                    xk = (1.0 / (2 * k - 1)) ** (1.0 / (2 * k))
                    msg += ", ||D||_2 = %.3f wc, max of w sigma_k(w) = %.3f wc" % (s2 / wc, xk / (1 + xk ** (2 * k)))
                    if k == 4 and kind == "butter":
                        c4 = sinf / wc
                print(msg, flush=True)
                del Mx

    # ------------------------------------------------------------------ C
    if what in ("all", "C"):
        print("=== C. regularised solution at rho = %.1f s" % RHO, flush=True)
        r_ex = solve(E["g"], E["h"], field=True); r_no = solve(E["gd"], E["hd"], field=True)
        for name, r in (("exact data", r_ex), ("noisy data", r_no)):
            for eta in (20.0, 40.0, 60.0):
                m, M, far, win, nsw = constants(r["Uin"], t, mat, eta)
                print("   %-10s eta = %2.0f: m = %.3f, M = %.3f, eps0 = %.3f C, T3 %s, windows %s" % (name, eta, m, M, m * eta / (3 * M), far, win))
        for sigma in SIGMAS:
            gr = []
            for seed in [2026] + list(range(1, 11)):
                E2 = original_experiment(sigma, seed)
                rn = solve(E2["gd"], E2["hd"])
                dg = np.abs(rn["g"] - r_ex["g"]).max(); df = np.abs(rn["f"] - r_ex["f"]).max()
                gr.append([dg, df, df / dg, np.abs(rn["q1"] - r_ex["q1"]).max()])
            gr = np.array(gr)
            print("   delta = %-4g seed 2026: sup|dg_rho| = %.3f C, sup|df_rho| = %.3f C, growth %.2f ; eleven seeds: sup|dg_rho| %.3f..%.3f, growth %.2f..%.2f (mean %.2f)" % (
                sigma, gr[0, 0], gr[0, 1], gr[0, 2], gr[:, 0].min(), gr[:, 0].max(), gr[:, 2].min(), gr[:, 2].max(), gr[:, 2].mean()), flush=True)
        m, M, _, _, _ = constants(r_no["Uin"], t, mat, 20.0)
        gamma3 = M / m * ELmax; gamma4 = gamma2 + gamma3
        MQ = np.abs(r_no["Qin"]).max()
        MD = max(np.abs(r_no["deriv"].ddt(row)).max() for row in r_no["Uin"])
        print("   alpha0 = %.2f, beta* = %.4e, gamma1 = %.4f, gamma2 = %.4e, gamma3 = %.4e (M/m = %.2f), M_Q = %.4e, M_D = %.4f, factor of d_rho = %.3f" % (
            alpha0, beta_star, gamma1, gamma2, gamma3, M / m, MQ, MD, c4))
        for name, d in (("max norm", c4 * WC), ("l2 symbol 0.686 wc", 0.686 * WC)):
            lin = np.sqrt(beta_star * d / alpha0) * L_SENSOR
            C = gamma1 * MQ / alpha0 ** 2 + np.sqrt((beta_star * d + gamma4 * MD) / alpha0)
            Cm = gamma1 * MQ / alpha0 ** 2 + np.sqrt((beta_star * d + gamma2 * MD) / alpha0)
            print("   %s: C = %.1f 1/m, C L1 = %.2f ; without gamma_3 M_D: C L1 = %.2f ; linear part L1 sqrt(beta* d/alpha0) = %.2f" % (name, C, C * L_SENSOR, Cm * L_SENSOR, lin))
        uu = np.linspace(400, 1300, 91)
        abar, bbar = thermal_conductivity(uu).mean(), density_specific_heat(uu).mean()
        e1 = L_SENSOR * np.sqrt(WC * bbar / (2 * abar)); e2 = L_SENSOR * np.sqrt(0.686 * WC * bbar / (2 * abar))
        print("   constant coefficients (mean a = %.1f, b = %.3e): L1 sqrt(wc b/2a) = %.2f (factor %.2f); with the order 4 symbol, L1 sqrt(0.686 wc b/2a) = %.2f (factor %.2f)" % (
            abar, bbar, e1, np.exp(e1), e2, np.exp(e2)), flush=True)

    # ------------------------------------------------------------------ D
    if what in ("all", "D"):
        print("=== D. bumps in the record g, rho = %.1f s" % RHO, flush=True)
        g0 = E["g"]; base = solve(g0, E["h"])
        ph = sw.phase_trace(g0, mat.transitions)
        cross = t[np.where(np.diff(ph) != 0)[0] + 1]
        print("   switching times of the sensor record:", np.round(cross, 1))
        res = {}
        for tc, label in ((cross[0], "switch"), (cross[1], "switch"), (cross[2], "switch"), (1500.0, "away"), (300.0, "away")):
            for amp in (0.3, 1.0, 3.0):
                for w in (15.0, 40.0):
                    rp = solve(g0 + amp * np.exp(-0.5 * ((t - tc) / w) ** 2), E["h"])
                    gr = np.abs(rp["f"] - base["f"]).max() / np.abs(rp["g"] - base["g"]).max()
                    res.setdefault(label, []).append(gr)
        for k, v in res.items():
            print("   bumps %s: growth %.2f .. %.2f (%d cases)" % (k, min(v), max(v), len(v)), flush=True)

    # ------------------------------------------------------------------ F
    if what in ("all", "F"):
        print("=== F. sensitivity to the latent energies (seed 2026, delta = 3)", flush=True)
        f0 = solve(E["gd"], E["hd"])["f"]
        print("   original material: error %.2f" % nrm(f0 - f))

        def variant(fac):
            m2 = copy.copy(mat)
            m2.transitions = {ph: (v1, v2, ep * fac.get(ph, 1.0), s, tg) for ph, (v1, v2, ep, s, tg) in mat.transitions.items()}
            return m2
        cases = [("E_%d x %.1f" % (ph + 1, fc), {ph: fc}) for ph in (0, 1, 2) for fc in (0.8, 1.2)]
        cases += [("all E x 0.8", {0: 0.8, 1: 0.8, 2: 0.8}), ("all E x 1.2", {0: 1.2, 1: 1.2, 2: 1.2}), ("no latent energy", {0: 0.0, 1: 0.0, 2: 0.0})]
        for name, fac in cases:
            fv = solve(E["gd"], E["hd"], m=variant(fac))["f"]
            print("   %-48s error %.2f (%+.2f %%), max |f - f_nominal| = %.3f C, H1 distance %.2f" % (
                name, nrm(fv - f), 100 * (nrm(fv - f) / nrm(f0 - f) - 1), np.abs(fv - f0).max(), nrm(fv - f0)), flush=True)

    # ------------------------------------------------------------------ G
    if what in ("all", "G"):
        print("=== G. norm in the quasi-optimality rule (seeds 2026, 1..10)", flush=True)
        jobs = [(s, k) for s in SIGMAS for k in [2026] + list(range(1, 11))]
        with Pool(int(os.environ.get("IHCP_NCORES", "8"))) as pool:
            rows = np.array(pool.map(norm_job, jobs, chunksize=1))
        np.savetxt(RES + "/qo_norms.csv", rows, delimiter=",", comments="",
                   header="sigma,seed,err_best,P_best,P_H1,err_H1,nmin_H1,P_L2,err_L2,nmin_L2,P_max,err_max,nmin_max")
        for s in SIGMAS:
            m = rows[rows[:, 0] == s]
            msg = "   delta = %-4g best %.1f |" % (s, m[:, 2].mean())
            for name, c in (("H1", 4), ("L2", 7), ("max", 10)):
                ex = 100 * (m[:, c + 1] / m[:, 2] - 1)
                msg += " %s: mean period %.1f s, error %.1f, excess mean %.1f %% max %.1f %%, mean number of local minima %.1f |" % (
                    name, m[:, c].mean(), m[:, c + 1].mean(), ex.mean(), ex.max(), m[:, c + 2].mean())
            print(msg, flush=True)
    print("done")
