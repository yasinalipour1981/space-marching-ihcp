"""Prints the numbers of the tables and of the text from ../results/ (run after the experiments).
"""
import os

import numpy as np

RES = os.path.join("..", "results")
ld = lambda name: np.loadtxt(os.path.join(RES, name), delimiter=",", skiprows=1)
ex = lambda name: os.path.exists(os.path.join(RES, name))

if ex("sideways_final_210.npz"):
    S = np.load(os.path.join(RES, "sideways_final_210.npz"))
    nf = np.sqrt(np.sum(S["f_exact"] ** 2 + np.gradient(S["f_exact"], 1.0 / (len(S["t"]) - 1)) ** 2) / (len(S["t"]) - 1))
    print("=== Example 2.10, seed 2026: QO period %.1f, error %.1f, rel %.4f, best %.1f at %.1f; spline best %.1f at %.1f; sweep %.2f s, scan %.1f s" % (
        S["period"], S["errs"][np.argmin(S["qo"])], S["errs"][np.argmin(S["qo"])] / nf, S["errs"].min(), S["periods"][S["errs"].argmin()],
        S["errs_spline"].min(), S["periods"][S["errs_spline"].argmin()], S["t_one"], S["t_auto"]))
    print("    max abs error %.2f C; exact data: %s" % (np.abs(S["f"] - S["f_exact"]).max(), dict(zip(S["P0"].tolist(), np.round(S["e0"], 1).tolist()))))
if ex("sideways_final_29.npz"):
    S2 = np.load(os.path.join(RES, "sideways_final_29.npz"))
    nf2 = np.sqrt(np.sum(S2["f_exact"] ** 2 + np.gradient(S2["f_exact"], 1.0 / (len(S2["t"]) - 1)) ** 2) / (len(S2["t"]) - 1))
    i = int(np.argmin(S2["qo"]))
    print("=== Example 2.9: QO period %.1f, error %.1f, rel %.4f, best %.1f at %.1f, spline QO err %.1f, max abs %.2f C" % (
        S2["period"], S2["errs"][i], S2["errs"][i] / nf2, S2["errs"].min(), S2["periods"][S2["errs"].argmin()],
        S2["errs_spline"][np.argmin(S2["qo"])] if False else S2["errs_spline"].min(), np.abs(S2["f"] - S2["f_exact"]).max()))
if ex("order_table.csv"):
    O = ld("order_table.csv")
    print("=== Table II (orders x noise levels, QO error):")
    for k in (0, 3, 4, 5, 6, 8):
        m = O[O[:, 0] == k]; m = m[np.argsort(m[:, 1])]
        print("    k=%d: " % k + " & ".join("%.1f" % v for v in m[:, 3]))
if ex("base_full_210.npz"):
    B = np.load(os.path.join(RES, "base_full_210.npz"))
    print("=== ITR seed 2026: L-curve lambda %.2e err %.1f (k=15), at k=5 lambda %.2e err %.1f; best lambda %.2e err %.1f; one step K %.0f s, svd %.0f s; total %.0f s" % (
        B["lam"][-1], B["err"][-1], B["k5_lam"], B["err"][4], B["k5_lam_best"], B["k5_err_best"], B["time_K"][:5].mean(), B["time_svd"][:5].mean(), B["total_time"]))
if ex("itr_fixed.npz"):
    X = np.load(os.path.join(RES, "itr_fixed.npz"))
    print("=== ITR with lambda = 4.4e-4: error %.1f, relative %.4f after %d outer steps" % (X["err"][-1], X["rel"][-1], len(X["err"])))
if ex("base_qo_210.npz"):
    Q = np.load(os.path.join(RES, "base_qo_210.npz"))
    print("=== ITR with QO rule: ", np.round(Q["rows"], 4).tolist())
if ex("noise_study.csv"):
    N = ld("noise_study.csv")
    print("=== Table V, sideways (ten seeds): sigma | k=4 rule mean+-std [min,max] | k=4 best mean | k=2 rule mean | mean P* | seed 2026 k=4 rule / best")
    for s in np.unique(N[:, 0]):
        a = N[(N[:, 0] == s) & (N[:, 2] == 4) & (N[:, 1] != 2026)]; b = N[(N[:, 0] == s) & (N[:, 2] == 0) & (N[:, 1] != 2026)]
        c = N[(N[:, 0] == s) & (N[:, 2] == 4) & (N[:, 1] == 2026)][0]
        exc = 100 * (a[:, 4] / a[:, 6] - 1)
        print("    %-4g | %.1f +- %.1f [%.1f, %.1f] | %.1f +- %.1f | %.1f | %.1f | %.1f / %.1f | excess %.1f %% max %.1f %%" % (
            s, a[:, 4].mean(), a[:, 4].std(), a[:, 4].min(), a[:, 4].max(), a[:, 6].mean(), a[:, 6].std(), b[:, 4].mean(), a[:, 3].mean(), c[4], c[6], exc.mean(), exc.max()))
    a = N[(N[:, 2] == 4) & (N[:, 1] != 2026)]
    print("    all fifty runs: excess mean %.1f %%, max %.1f %%" % ((100 * (a[:, 4] / a[:, 6] - 1)).mean(), (100 * (a[:, 4] / a[:, 6] - 1)).max()))
if ex("itr_noise.csv"):
    I = ld("itr_noise.csv")
    print("=== Table V, ITR: sigma | L-curve mean+-std [min,max] | best mean+-std [min,max] | seed 2026 L-curve / best")
    for s in np.unique(I[:, 0]):
        a = I[(I[:, 0] == s) & (I[:, 1] != 2026)]; c = I[(I[:, 0] == s) & (I[:, 1] == 2026)]
        c = c[0] if len(c) else [np.nan] * 7
        print("    %-4g | %.1f +- %.1f [%.1f, %.1f] | %.1f +- %.1f [%.1f, %.1f] | %.1f / %.1f  (n=%d)" % (
            s, a[:, 3].mean(), a[:, 3].std(), a[:, 3].min(), a[:, 3].max(), a[:, 5].mean(), a[:, 5].std(), a[:, 5].min(), a[:, 5].max(), c[3], c[5], len(a)))
if ex("robust_table.csv"):
    R = ld("robust_table.csv")
    names = ["white noise", "AR(1) 0.5", "AR(1) 0.9", "bias +1", "bias +2", "outliers"]
    print("=== Table VI:")
    for nm, r in zip(names, R):
        print("    %-12s P* %.1f, err %.1f, best %.1f, max %.1f C" % (nm, *r))
if ex("period_grids.csv"):
    G = ld("period_grids.csv")
    print("=== period grids: P* in [%.1f, %.1f], err in [%.1f, %.1f]" % (G[:, 3].min(), G[:, 3].max(), G[:, 4].min(), G[:, 4].max()))
if ex("aborted_example.npz"):
    A = np.load(os.path.join(RES, "aborted_example.npz"))
    print("=== aborted: P* %.1f, err %.1f, rel %.4f, max %.2f C, exact fraction %.4f, difference %.4f" % (
        A["period"], A["err"], A["rel"], A["maxabs"], A["frac_exact"], A["frac_diff"]))
if ex("refinement.csv"):
    F = ld("refinement.csv")
    print("=== refinement (records n, dt | direct, steps | noisy 88.8 (no band) | exact 10 (no band)):")
    for r in F:
        print("    %d %.2f | %d %d | %.1f (%.1f) | %.2f (%.2f)" % tuple(r))
if ex("transversality.csv"):
    T = ld("transversality.csv")
    noisy = T[T[:, 0] > 0]
    print("=== transversality: %d noisy records: m min %.3f median %.3f, M max %.2f, eps0 min %.3f, T3 violated %d, window violated %d" % (
        len(noisy), noisy[:, 3].min(), np.median(noisy[:, 3]), noisy[:, 4].max(), noisy[:, 8].min(), int((noisy[:, 5] == 0).sum()), int((noisy[:, 6] == 0).sum())))
if ex("qo64.csv"):
    Q = ld("qo64.csv")
    print("=== QO on 64 seeds: sigma | excess mean / median / 95 % / max | single minimum")
    for s in np.unique(Q[:, 0]):
        m = Q[Q[:, 0] == s]; e = 100 * (m[:, 4] / m[:, 6] - 1)
        print("    %-4g | %.1f / %.1f / %.1f / %.1f | %d of 64" % (s, e.mean(), np.median(e), np.percentile(e, 95), e.max(), int((m[:, 8] == 1).sum())))
if ex("flux_split.csv"):
    print("=== flux split:"); print(ld("flux_split.csv"))
for nm in ("timing_sweep.csv", "scaling_sweep.csv", "timing_itr.csv"):
    if ex(nm):
        print("=== " + nm); print(open(os.path.join(RES, nm)).read())
