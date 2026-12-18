"""Experiments with the sideways method on the records of the original data generator, with the
band-limited flux (flux_band = 8 sampling intervals). Results go to ../results/.

usage: python sideways_experiments.py <mode>
  final   : seed 2026, both examples: everything the figures need, the order table (Table II)
            for five noise levels, exact-data error against the period
  noise   : seeds 1..10 and 2026, five noise levels, order 4 and the cubic spline (Table V)
  qo64    : seeds 1..64, five noise levels, order 4: statistics of the quasi-optimality rule
  robust  : correlated noise, bias, outliers, grid of periods, aborted transition (Table VI)
  refine  : records from the generator on (201, 0.5 s), (201, 0.25 s), (401, 0.5 s), (401, 0.25 s);
            sweep with direct grids 129/257/513 and 80/160/320 steps, with and without the band
            limitation of the flux (Table VII)
  flux    : sensitivity of the flux variable and split of the surface error (seed 2026)
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from ihcp import sideways as sw
from ihcp.berntsson import original_experiment, original_material, create_test_example
from ihcp.forward import Grid, solve_direct
from ihcp.model import L_SENSOR, L_SLAB, U0, h1_norm
from ihcp.spectral import SpectralDerivative

FB = 8                                   # band limitation of the flux: cut-off = FB * dt
PERIODS = np.geomspace(15.0, 300.0, 33)
SIGMAS = [0.1, 0.3, 1.0, 3.0, 10.0]
RES = "../results"
os.makedirs(RES, exist_ok=True)
mode = sys.argv[1] if len(sys.argv) > 1 else "final"
NPROC = int(os.environ.get("IHCP_NCORES", "8"))


def auto(E, gd, hd, order=4, kind="butter", periods=PERIODS, field=False, nx_sub=129, nsteps=80, fb=FB):
    grid = E["grid"]
    nrm = lambda v: h1_norm(v, grid.dtau)
    r = sw.solve_auto(E["mat"], gd, hd, L_SENSOR, L_SLAB, grid.T, U0, periods=periods, norm=nrm, return_field=field,
                      order=order, kind=kind, nx_sub=nx_sub, nsteps=nsteps, flux_band=fb)
    r["errs"] = np.array([nrm(c - E["f"]) for c in r["candidates"]])
    r["err"] = nrm(r["f"] - E["f"]); r["maxabs"] = float(np.abs(r["f"] - E["f"]).max())
    return r


def one(E, g, h, P, nx_sub=129, nsteps=80, fb=FB, field=False, order=4, kind="butter"):
    grid = E["grid"]
    return sw.solve(E["mat"], g, h, L_SENSOR, L_SLAB, grid.T, U0, 2 * np.pi / P, nx_sub=nx_sub, nsteps=nsteps,
                    flux_band=fb, return_field=field, order=order, kind=kind)


def order_job(args):
    kind, k, sigma = args
    E = original_experiment(sigma, 2026)
    r = auto(E, E["gd"], E["hd"], order=k, kind=kind)
    return [0 if kind == "spline" else k, sigma, r["period"], r["err"], PERIODS[r["errs"].argmin()], r["errs"].min(), r["maxabs"]]


def noise_job(args):
    sigma, seed, kind, k = args
    E = original_experiment(sigma, seed)
    r = auto(E, E["gd"], E["hd"], order=k, kind=kind)
    d = r["qo"]
    nloc = int(np.sum((d[1:-1] < d[:-2]) & (d[1:-1] < d[2:])))
    return [sigma, seed, 0 if kind == "spline" else k, r["period"], r["err"], PERIODS[r["errs"].argmin()], r["errs"].min(),
            r["maxabs"], nloc]


if mode == "final":
    for example in ("210", "29"):
        E = original_experiment(3.0, 2026, example)
        grid, mat, f = E["grid"], E["mat"], E["f"]
        nrm = lambda v: h1_norm(v, grid.dtau)
        print("example %s: n = %d samples, dt = %.6f s, ||f||_H1 = %.1f" % (example, len(f), grid.dt, nrm(f)), flush=True)
        t0 = time.time(); r = auto(E, E["gd"], E["hd"], field=True); t_auto = time.time() - t0
        gd = E["gd"].copy(); gd[0] = U0
        misfit = np.array([np.linalg.norm(sw.SplineDerivative(len(f), grid.dt, 2 * np.pi / P).smooth(gd) - gd) for P in PERIODS])
        t0 = time.time(); one(E, E["gd"], E["hd"], r["period"]); t_one = time.time() - t0
        print("  QO period %.1f s, err %.1f (rel %.4f), max abs err %.2f C | best %.1f at %.1f s | one sweep %.2f s, scan %.1f s" % (
            r["period"], r["err"], r["err"] / nrm(f), r["maxabs"], r["errs"].min(), PERIODS[r["errs"].argmin()], t_one, t_auto), flush=True)
        rs = auto(E, E["gd"], E["hd"], order=2, kind="spline")
        print("  cubic spline (k = 2): QO period %.1f s, err %.1f | best %.1f at %.1f s" % (
            rs["period"], rs["err"], rs["errs"].min(), PERIODS[rs["errs"].argmin()]), flush=True)
        x_in, Uin = r["x_in"], r["Uin"]
        x_sub, Usub = L_SENSOR + r["sub"].x, r["Usub"]
        x_all = np.r_[x_in, x_sub[1:]]
        U_all = np.vstack([Uin, Usub[1:]])
        Bp_all = np.array([sw.b_trace(mat, row)[1] for row in U_all])
        f_small = one(E, E["gd"], E["hd"], 15.0)["f"]
        f_large = one(E, E["gd"], E["hd"], 600.0)["f"]
        P0 = np.array([300.0, 200.0, 120.0, 80.0, 50.0, 30.0, 20.0, 10.0, 5.0])
        e0 = np.array([nrm(one(E, E["g"], E["h"], P)["f"] - f) for P in P0])
        e0_nofb = np.array([nrm(one(E, E["g"], E["h"], P, fb=0)["f"] - f) for P in P0])
        print("  exact data: period -> error:", dict(zip(P0.tolist(), np.round(e0, 1).tolist())), "| without band limitation:",
              np.round(e0_nofb, 1).tolist(), flush=True)
        st = 10
        np.savez_compressed(RES + "/sideways_final_%s.npz" % example, t=grid.t, f_exact=f, f=r["f"], period=r["period"], periods=PERIODS,
                            qo=r["qo"], errs=r["errs"], misfit=misfit, g_rho=r["g"], h_rho=r["h"], q1=r["q1"], q0=r["q0"],
                            x_all=x_all, U_all=U_all[:, ::st], Bp_all=Bp_all[:, ::st], active=(Bp_all > 0)[:, ::3],
                            f_small=f_small, f_large=f_large, P0=P0, e0=e0, e0_nofb=e0_nofb, t_one=t_one, t_auto=t_auto,
                            f_spline=rs["f"], errs_spline=rs["errs"], U_exact=E["U"][:, ::st], x_exact=grid.x,
                            active_exact=(E["Bp"] > 0)[:, ::3], g=E["g"], h=E["h"], gd=E["gd"], hd=E["hd"], Bp0=E["Bp"][0])
    print("order table (Table II), seed 2026", flush=True)
    jobs = [(kind, k, s) for kind, k in (("spline", 2), ("butter", 3), ("butter", 4), ("butter", 5), ("butter", 6), ("butter", 8)) for s in SIGMAS]
    with Pool(min(NPROC, len(jobs))) as pool:
        rows = np.array(pool.map(order_job, jobs, chunksize=1))
    np.savetxt(RES + "/order_table.csv", rows, delimiter=",", comments="", header="order,sigma,P_qo,err_qo,P_best,err_best,maxabs")
    for k in (0, 3, 4, 5, 6, 8):
        m = rows[rows[:, 0] == k]
        print("  k=%d (0 = spline): QO errors %s | best %s" % (k, np.round(m[:, 3], 1).tolist(), np.round(m[:, 5], 1).tolist()), flush=True)

elif mode == "noise":
    jobs = [(s, k, kind, o) for s in SIGMAS for k in [2026] + list(range(1, 11)) for kind, o in (("butter", 4), ("spline", 2))]
    with Pool(min(NPROC, len(jobs))) as pool:
        rows = np.array(pool.map(noise_job, jobs, chunksize=1))
    np.savetxt(RES + "/noise_study.csv", rows, delimiter=",", comments="",
               header="sigma,seed,order,P_qo,err_qo,P_best,err_best,maxabs,n_local_min")
    for s in SIGMAS:
        for o in (4, 0):
            m = rows[(rows[:, 0] == s) & (rows[:, 2] == o) & (rows[:, 1] != 2026)]
            m26 = rows[(rows[:, 0] == s) & (rows[:, 2] == o) & (rows[:, 1] == 2026)][0]
            ex = 100 * (m[:, 4] / m[:, 6] - 1)
            print("sigma=%-4g k=%d: seed 2026 QO %.1f (best %.1f) | ten seeds: QO %.1f +- %.1f [%.1f, %.1f], best %.1f +- %.1f, P* %.1f, excess %.1f %% (max %.1f %%), max|err| %.1f C" % (
                s, o, m26[4], m26[6], m[:, 4].mean(), m[:, 4].std(), m[:, 4].min(), m[:, 4].max(), m[:, 6].mean(), m[:, 6].std(),
                m[:, 3].mean(), ex.mean(), ex.max(), m[:, 7].mean()), flush=True)

elif mode == "qo64":
    jobs = [(s, k, "butter", 4) for s in SIGMAS for k in range(1, 65)]
    with Pool(min(NPROC, len(jobs))) as pool:
        rows = np.array(pool.map(noise_job, jobs, chunksize=2))
    np.savetxt(RES + "/qo64.csv", rows, delimiter=",", comments="", header="sigma,seed,order,P_qo,err_qo,P_best,err_best,maxabs,n_local_min")
    for s in SIGMAS:
        m = rows[rows[:, 0] == s]
        ex = 100 * (m[:, 4] / m[:, 6] - 1)
        print("sigma=%-4g 64 seeds: QO %.1f +- %.1f, best %.1f +- %.1f, excess mean %.1f %%, median %.1f %%, 95 %% %.1f %%, max %.1f %%; single local minimum in %d of 64" % (
            s, m[:, 4].mean(), m[:, 4].std(), m[:, 6].mean(), m[:, 6].std(), ex.mean(), np.median(ex), np.percentile(ex, 95), ex.max(),
            int(np.sum(m[:, 8] == 1))), flush=True)

elif mode == "robust":
    E = original_experiment(3.0, 2026)
    grid, mat, f = E["grid"], E["mat"], E["f"]
    nrm = lambda v: h1_norm(v, grid.dtau)
    n = len(f)
    rng = np.random.default_rng(77)
    rows = []

    def run(gd, hd, fx=f, periods=PERIODS, tag="", Ex=None):
        Ex = E if Ex is None else Ex
        r = auto(Ex, gd, hd, periods=periods)
        e = nrm(r["f"] - fx); eb = r["errs"].min()
        print("  %-42s rho*=%6.1f  err=%7.1f (rel %.4f)  best %7.1f at %6.1f  max|err| %.2f C" % (
            tag, r["period"], e, e / nrm(fx), eb, periods[r["errs"].argmin()], np.abs(r["f"] - fx).max()), flush=True)
        rows.append([r["period"], e, eb, np.abs(r["f"] - fx).max()])
        return r

    print("reference: white noise, std 3, seed 2026")
    run(E["gd"], E["hd"], tag="white noise, std 3")

    def ar1(std, phi):
        e = rng.standard_normal(n) * std * np.sqrt(1 - phi ** 2)
        x = np.empty(n); x[0] = rng.standard_normal() * std
        for j in range(1, n):
            x[j] = phi * x[j - 1] + e[j]
        return x
    print("a) correlated noise")
    for phi in (0.5, 0.9):
        run(E["g"] + ar1(3.0, phi), E["h"] + ar1(3.0, phi), tag="AR(1), phi=%.1f, std 3" % phi)
    print("b) sensor bias")
    for bias in (1.0, 2.0):
        run(E["gd"] + bias, E["hd"], tag="bias +%.0f C on g" % bias)
    print("c) outliers")
    gd, hd = E["gd"].copy(), E["hd"].copy()
    k = rng.choice(np.arange(1, n), size=int(0.005 * n), replace=False); gd[k] += rng.choice([-30.0, 30.0], size=len(k))
    k = rng.choice(np.arange(1, n), size=int(0.005 * n), replace=False); hd[k] += rng.choice([-30.0, 30.0], size=len(k))
    run(gd, hd, tag="0.5 percent outliers of 30 C")
    np.savetxt(RES + "/robust_table.csv", np.array(rows), delimiter=",", comments="", header="P_qo,err_qo,err_best,maxabs")
    print("d) grid of cut-off periods")
    grows = []
    for lo, hi, m in ((15, 300, 33), (30, 300, 41), (20, 200, 21), (10, 600, 49), (15, 300, 17), (10, 600, 17), (10, 600, 25)):
        r = run(E["gd"], E["hd"], periods=np.geomspace(lo, hi, m), tag="grid [%d, %d] s, %d points" % (lo, hi, m))
        grows.append([lo, hi, m, r["period"], r["err"]])
    np.savetxt(RES + "/period_grids.csv", np.array(grows), delimiter=",", comments="", header="lo,hi,m,P_qo,err_qo")
    print("e) aborted transition (surface dips to 700 C and returns, then cools to 400 C); original material, our generator")
    from scipy.interpolate import CubicSpline
    g2 = Grid(L_SLAB, 2700.0, 201, 5400)
    t = g2.t
    knots = np.array([0, 300, 600, 700, 800, 1100, 1500, 1800, 2100, 2400, 2700.0])
    vals = np.array([1200, 1150, 720, 700, 720, 900, 1000, 800, 500, 420, 400.0])
    fa = CubicSpline(knots, vals, bc_type=((1, 0.0), (1, 0.0)))(t)
    Ua, Pa, Bpa = solve_direct(g2, mat, fa, U0, right="neumann")
    ga, ha = g2.at(Ua, L_SENSOR), Ua[-1]
    print("  transitions at the surface:", np.where(np.diff(Pa[0]) != 0)[0] * g2.dt, "; min surface temperature in the dip: %.1f C" % fa[(t > 500) & (t < 1000)].min())
    na = len(t)
    noise = rng.standard_normal(na) * 3.0, rng.standard_normal(na) * 3.0
    gad, had = ga + noise[0], ha + noise[1]
    gad[0] = had[0] = U0
    Ea = dict(grid=g2, mat=mat, f=fa)
    nrm2 = lambda v: h1_norm(v, g2.dtau)
    r = sw.solve_auto(mat, gad, had, L_SENSOR, L_SLAB, g2.T, U0, periods=PERIODS, norm=nrm2, return_field=True, flux_band=FB)
    errs = np.array([nrm2(c - fa) for c in r["candidates"]])
    print("  %-42s rho*=%6.1f  err=%7.1f (rel %.4f)  best %7.1f at %6.1f  max|err| %.2f C" % (
        "aborted transition, white noise std 3", r["period"], nrm2(r["f"] - fa), nrm2(r["f"] - fa) / nrm2(fa), errs.min(),
        PERIODS[errs.argmin()], np.abs(r["f"] - fa).max()), flush=True)
    act_est = np.array([sw.b_trace(mat, row)[1] > 0 for row in r["Uin"]])
    i1 = g2.sensor(L_SENSOR)[0] + 1
    act_ex = (Bpa[: i1 + 1] > 0)
    xs_ex = g2.x[: i1 + 1]
    act_est_on_ex = np.array([act_est[np.argmin(np.abs(r["x_in"] - x))] for x in xs_ex])
    print("  active set on [0,L1]: exact fraction %.4f, computed %.4f, symmetric difference %.4f of the domain" % (
        act_ex.mean(), act_est_on_ex.mean(), (act_ex != act_est_on_ex).mean()))
    np.savez_compressed(RES + "/aborted_example.npz", t=t, f=fa, g=ga, h=ha, gd=gad, hd=had, f_est=r["f"], period=r["period"],
                        x=g2.x, act_exact=(Bpa > 0)[:, ::3], x_in=r["x_in"], act_est=act_est[:, ::3], U=Ua[:, ::10],
                        err=nrm2(r["f"] - fa), rel=nrm2(r["f"] - fa) / nrm2(fa), maxabs=np.abs(r["f"] - fa).max(),
                        frac_exact=act_ex.mean(), frac_diff=(act_ex != act_est_on_ex).mean())

elif mode == "refine":
    rows = []
    for n, dt in ((201, 0.5), (201, 0.25), (401, 0.5), (401, 0.25)):
        cache = RES + "/orig_ex210_n%d_dt%g.npz" % (n, dt)
        if os.path.exists(cache):
            D = np.load(cache); t, f, g, h = D["t"], D["f"], D["g"], D["h"]
        else:
            t0 = time.time()
            D = create_test_example("210", n=n, dt=dt)
            t, f = D["t"], D["f"]
            gg = Grid(L_SLAB, float(t[-1]), n, len(t) - 1)
            g, h = gg.at(D["U"].T, L_SENSOR), D["U"][:, -1].copy()
            np.savez_compressed(cache, t=t, f=f, g=g, h=h)
            print("generated records n=%d dt=%g in %.0f s" % (n, dt, time.time() - t0), flush=True)
        grid = Grid(L_SLAB, float(t[-1]), 201, len(t) - 1)
        E = dict(grid=grid, mat=original_material(), f=f)
        nrm = lambda v: h1_norm(v, grid.dtau)
        rng = np.random.default_rng(2026)
        gd = g + 3.0 * rng.standard_normal(g.size); hd = h + 3.0 * rng.standard_normal(h.size); gd[0] = hd[0] = U0
        r = auto(E, gd, hd)
        print("records n=%d dt=%g (%d samples): rule P*=%.1f err %.1f (rel %.4f), best %.1f at %.1f s" % (
            n, dt, len(t), r["period"], r["err"], r["err"] / nrm(f), r["errs"].min(), PERIODS[r["errs"].argmin()]), flush=True)
        for nx_sub in (129, 257, 513):
            for nsteps in (80, 160, 320):
                e_n = nrm(one(E, gd, hd, 88.8, nx_sub, nsteps)["f"] - f)
                e_x = nrm(one(E, g, h, 10.0, nx_sub, nsteps)["f"] - f)
                e_n0 = nrm(one(E, gd, hd, 88.8, nx_sub, nsteps, fb=0)["f"] - f)
                e_x0 = nrm(one(E, g, h, 10.0, nx_sub, nsteps, fb=0)["f"] - f)
                rows.append([n, dt, nx_sub, nsteps, e_n, e_x, e_n0, e_x0])
                print("   direct %3d, steps %3d: noisy P=88.8: %.1f (no band limit %.1f) | exact P=10: %.2f (no band limit %.2f)" % (
                    nx_sub, nsteps, e_n, e_n0, e_x, e_x0), flush=True)
        np.savetxt(RES + "/refinement.csv", np.array(rows), delimiter=",", comments="",
                   header="n_records,dt_records,nx_direct,nsteps,err_noisy_88.8,err_exact_10,err_noisy_noband,err_exact_noband")

elif mode == "flux":
    rows = []
    E0 = original_experiment(3.0, 2026)
    grid = E0["grid"]; nrm = lambda v: h1_norm(v, grid.dtau); T = grid.T

    def parts(E, g_in, h_in, P, q_from=None):
        n = len(g_in); dt = T / (n - 1)
        deriv = SpectralDerivative(n, dt, 2 * np.pi / P, shape="butter", order=4, stencil=2)
        gd, hd = np.array(g_in, float), np.array(h_in, float); gd[0] = hd[0] = U0
        g = deriv.smooth(gd); h = deriv.smooth(hd)
        if q_from is None:
            q_from = (g_in, h_in)
        gq, hq = np.array(q_from[0], float), np.array(q_from[1], float); gq[0] = hq[0] = U0
        gq, hq = deriv.smooth(gq), deriv.smooth(hq)
        sub, Usub, Psub, Bpsub = sw.cauchy_data(E["mat"], gq, hq, L_SENSOR, L_SLAB, T, U0, 129)
        q = sw.boundary_flux(E["mat"], sub, Usub, Bpsub, deriv.ddt(gq, smooth=False))
        q = SpectralDerivative(n, dt, 2 * np.pi / (FB * dt), shape="butter", order=4, stencil=2).smooth(q)
        out = sw.march(E["mat"], deriv, g, q, L_SENSOR, 80, False)
        return out[0], q

    f_ex, q_ex = parts(E0, E0["g"], E0["h"], 88.8)
    print("exact records, P = 88.8: error %.1f ; max |q_1| = %.3e W/m2" % (nrm(f_ex - E0["f"]), np.abs(q_ex).max()), flush=True)
    for sigma in SIGMAS:
        E = original_experiment(sigma, 2026)
        f_all, q_n = parts(E, E["gd"], E["hd"], 88.8)
        f_g, _ = parts(E, E["gd"], E["hd"], 88.8, q_from=(E["g"], E["h"]))
        f_q, _ = parts(E, E["g"], E["h"], 88.8, q_from=(E["gd"], E["hd"]))
        f_h, _ = parts(E, E["g"], E["hd"], 88.8)
        dq = q_n - q_ex
        rows.append([sigma, np.sqrt(np.mean(dq ** 2)), np.abs(dq).max(), nrm(f_all - E["f"]), nrm(f_g - E["f"]), nrm(f_q - E["f"]), nrm(f_h - E["f"])])
        print("delta=%-4g rms(q_1 err) %.3e (%.3f %% of max|q_1|), max %.3e | error: both %.1f, via g %.1f, via q_1 %.1f, h noisy only %.1f" % (
            sigma, rows[-1][1], 100 * rows[-1][1] / np.abs(q_ex).max(), rows[-1][2], *rows[-1][3:]), flush=True)
    np.savetxt(RES + "/flux_split.csv", np.array(rows), delimiter=",", comments="",
               header="sigma,rms_q1_err,max_q1_err,err_both,err_via_g,err_via_q1,err_h_only")
print("done")
