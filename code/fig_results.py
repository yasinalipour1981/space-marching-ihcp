"""Figures 5 to 15 (results). Reads ../results/ (run the experiments first) and the published
results in ../data/published/, writes PDF and PNG files to ../figures/.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

from ihcp import plotstyle as ps

ps.setup()
OUT = os.path.join("..", "figures")
RES = os.path.join("..", "results")
DIG = os.path.join("..", "data", "published")
os.makedirs(OUT, exist_ok=True)
W, H = 3.1, 2.45
TLAB, FLAB = r"Time: $t[s]$", r"Temperatures: $f(t),f_\rho(t)[^oC]$"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=170); plt.close(fig)


def pair(exact, est, t, ax, ylim, leg="upper left"):
    ax.plot(t, exact, "k--", lw=0.9, label="Exact solution")
    ax.plot(t, est, "r-", lw=0.8, label="Estimated solution")
    ax.set_xlim(0, 2700); ax.set_ylim(*ylim); ax.set_xlabel(TLAB); ax.set_ylabel(FLAB)
    ax.legend(loc=leg, fontsize=6.5); ps.sans_ticks(ax)


S = np.load(os.path.join(RES, "sideways_final_210.npz"))
B = np.load(os.path.join(RES, "base_full_210.npz"))
t, f = S["t"], S["f_exact"]

# ---------------------------------------------------------------- validation of the reference method
ref9 = np.loadtxt(os.path.join(DIG, "fig9_convergence.csv"), delimiter=",", skiprows=1)
ref8 = np.loadtxt(os.path.join(DIG, "fig8_singular_values.csv"), delimiter=",", skiprows=1)
fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
k = np.arange(1, 11)
ax[0].semilogy(k, B["step"][:10], "k-.", label="ITR, present implementation")
ax[0].semilogy(ref9[:, 0], ref9[:, 1], "ro", ms=3.5, mfc="none", label="ITR, Ngendahayo et al.")
ax[0].set_xlabel(r"Iteration number: $k$"); ax[0].set_ylabel(r"Step size : $||f_\lambda^{(k+1)}-f_\lambda^{(k)}||_{H^1}$")
ax[0].set_xlim(1, 10); ax[0].set_ylim(1e-8, 1e4)
ax[1].semilogy(k, B["frob"][:10], "k-.", label="ITR, present implementation")
ax[1].semilogy(ref9[:, 0], ref9[:, 2], "ro", ms=3.5, mfc="none", label="ITR, Ngendahayo et al.")
ax[1].set_xlabel(r"Iteration number: $k$"); ax[1].set_ylabel(r"Frobenius norm: $||u^{(k+1)}-u^{(k)}||_F$")
ax[1].set_xlim(1, 10); ax[1].set_ylim(1e-6, 1e6)
for a in ax: ps.log_grid(a); a.legend(loc="upper right", fontsize=6.5); ps.sans_ticks(a)
fig.tight_layout(w_pad=2.0); save(fig, "validation_convergence")

fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
i = np.arange(1, 601)
ax[0].semilogy(i, B["k1_fourier"][:600], "k.", ms=1.6, label=r"$|u_i^T\tilde g_\delta^{(1)}|$")
ax[0].semilogy(i, B["k1_sigma"][:600], "r--", lw=1.0, label=r"$\sigma_i$, present implementation")
ax[0].semilogy(ref8[::2, 0], ref8[::2, 1], "bo", ms=3.2, mfc="none", label=r"$\sigma_i$, Ngendahayo et al.")
ax[0].set_xlim(0, 600); ax[0].set_ylim(1e-2, 1e4); ax[0].set_xlabel(r"Index: $i$"); ax[0].legend(loc="upper right", fontsize=6.5)
pe = np.loadtxt(os.path.join(DIG, "fig12_error_vs_lambda.csv"), delimiter=",", skiprows=1)
ax[1].semilogx(B["lam_err"], B["k5_err_lam"], "k-.", label="ITR, present implementation")
ax[1].semilogx(pe[::3, 0], pe[::3, 1], "ro", ms=3.2, mfc="none", label="ITR, Ngendahayo et al.")
ax[1].set_xlim(7e-5, 1.1e-1); ax[1].set_ylim(0, 4500); ax[1].set_xlabel(r"Regularization parameter: $\lambda$")
ax[1].set_ylabel(r"Error norm: $||f_\lambda^{(5)}-f||_{H^1}$"); ax[1].legend(loc="upper center", fontsize=6.5)
for a in ax: ps.log_grid(a); ps.sans_ticks(a)
fig.tight_layout(w_pad=2.0); save(fig, "validation_svd_error")

# ---------------------------------------------------------------- the sweep: Cauchy data, field, estimate
x_mm = S["x_all"] * 1e3
tt = t[::10]
fig = plt.figure(figsize=(2 * W + 0.4, 2 * H + 1.1))
a1 = fig.add_subplot(2, 2, 1)
a1.plot(t, S["g_rho"], "k-", label=r"$g_\rho(t)$"); a1.plot(t, S["h_rho"], "r--", label=r"$h_\rho(t)$")
a1.set_xlim(0, 2700); a1.set_ylim(400, 1400); a1.set_xlabel(TLAB); a1.set_ylabel(r"Smoothed data: $g_\rho(t),h_\rho(t)[^oC]$"); a1.legend(loc="upper left")
a2 = fig.add_subplot(2, 2, 2)
a2.plot(t, S["q1"] * 1e-3, "k-"); a2.set_xlim(0, 2700); a2.set_xlabel(TLAB); a2.set_ylabel(r"Flux variable: $q_{1,\rho}(t)[kW/m^2]$")
a3 = fig.add_subplot(2, 2, 3, projection="3d")
X, Y = np.meshgrid(x_mm, tt[::3], indexing="ij")
ps.mesh(a3, X, Y, S["U_all"][:, ::3], r"Temperature: $U(x,t)[^oC]$")
a4 = fig.add_subplot(2, 2, 4)
pair(f, S["f"], t, a4, (200, 1400))
for a in (a1, a2): ps.sans_ticks(a)
fig.subplots_adjust(wspace=0.3, hspace=0.25)
save(fig, "sweep")

# ---------------------------------------------------------------- quasi-optimality and error against the period
fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
P = S["periods"]; istar = int(np.argmin(S["qo"]))
ax[0].loglog(P[:-1], S["qo"], "k-."); ax[0].loglog(P[istar], S["qo"][istar], "r*", ms=8)
ax[0].set_xlabel(r"Cut-off period: $\rho[s]$"); ax[0].set_ylabel(r"$||f_{\rho_{i+1}}-f_{\rho_i}||_{H^1}$")
ax[1].semilogx(P, S["errs_spline"], "r--", label=r"order $k=2$ (spline)")
ax[1].semilogx(P, S["errs"], "k-.", label=r"order $k=4$"); ax[1].semilogx(P[istar], S["errs"][istar], "r*", ms=8)
ax[1].set_xlabel(r"Cut-off period: $\rho[s]$"); ax[1].set_ylabel(r"Error norm: $||f_\rho-f||_{H^1}$"); ax[1].set_ylim(0, 1200)
ax[1].legend(loc="upper right", fontsize=6.5)
for a in ax:
    a.set_xlim(P[0], P[-1]); ps.log_grid(a)
    a.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200, 300])); a.xaxis.set_major_formatter(ScalarFormatter()); a.xaxis.set_minor_formatter(NullFormatter())
ax[0].yaxis.set_major_locator(FixedLocator([20, 50, 100, 200])); ax[0].yaxis.set_major_formatter(ScalarFormatter()); ax[0].yaxis.set_minor_formatter(NullFormatter()); ax[0].set_ylim(20, 200)
for a in ax: ps.sans_ticks(a)
fig.tight_layout(w_pad=2.0); save(fig, "quasi_optimality")

# ---------------------------------------------------------------- under and over regularisation
fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
pair(f, S["f_small"], t, ax[0], (0, 1600)); pair(f, S["f_large"], t, ax[1], (200, 1400))
fig.tight_layout(w_pad=2.0); save(fig, "under_over")

# ---------------------------------------------------------------- side by side with the reference method
fig, ax = plt.subplots(2, 2, figsize=(2 * W, 2 * H))
pair(f, B["f_last"], t, ax[0, 0], (200, 1400)); ax[0, 0].set_ylabel(r"Temperatures: $f(t),f_\lambda^{(15)}(t)[^oC]$")
pair(f, S["f"], t, ax[0, 1], (200, 1400))
ax[1, 0].plot(t, B["f_last"] - f, "k-", lw=0.6); ax[1, 1].plot(t, S["f"] - f, "k-", lw=0.6)
ax[1, 0].set_ylabel(r"Error: $f_\lambda^{(15)}(t)-f(t)[^oC]$"); ax[1, 1].set_ylabel(r"Error: $f_\rho(t)-f(t)[^oC]$")
for a in ax[1]: a.set_xlim(0, 2700); a.set_ylim(-12, 12); a.set_xlabel(TLAB); ps.sans_ticks(a)
fig.tight_layout(w_pad=2.0, h_pad=1.5); save(fig, "side_by_side")

# ---------------------------------------------------------------- phase transition domain, exact and recovered
fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
ps.transition_domain(ax[0], S["x_exact"] * 1e3, t[::3], S["active_exact"])
ps.transition_domain(ax[1], x_mm, t[::3], S["active"])
for a in ax: ps.sans_ticks(a)
fig.tight_layout(w_pad=2.0); save(fig, "transition_domain")

# ---------------------------------------------------------------- exact data: error against the period
fig, ax = plt.subplots(1, 1, figsize=(W, H))
ax.loglog(S["P0"], S["e0"], "k-.", marker="o", ms=3, mfc="none")
ax.set_xlabel(r"Cut-off period: $\rho[s]$"); ax.set_ylabel(r"Error norm: $||f_\rho-f||_{H^1}$"); ps.log_grid(ax)
ax.yaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 500, 1000])); ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200, 300])); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
ps.sans_ticks(ax)
fig.tight_layout(); save(fig, "exact_data")

# ---------------------------------------------------------------- noise levels: ten realisations for both methods
ns = np.loadtxt(os.path.join(RES, "noise_study.csv"), delimiter=",", skiprows=1)
ns = ns[ns[:, 1] != 2026]
sig = np.unique(ns[:, 0])
k4 = ns[ns[:, 2] == 4]; k2 = ns[ns[:, 2] == 0]
mean = np.array([k4[k4[:, 0] == s, 4].mean() for s in sig]); std = np.array([k4[k4[:, 0] == s, 4].std() for s in sig])
per = np.array([k4[k4[:, 0] == s, 3].mean() for s in sig])
mean2 = np.array([k2[k2[:, 0] == s, 4].mean() for s in sig])
fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
ax[0].semilogx(sig, per, "k-.", marker="o", ms=3, mfc="none"); ax[0].set_ylabel(r"Selected period: $\rho^\ast[s]$")
ax[1].errorbar(sig, mean, yerr=std, fmt="k-.", marker="o", ms=3, mfc="none", capsize=2, lw=0.9, label=r"sideways, $k=4$, quasi-optimality")
ax[1].semilogx(sig, mean2, "k:", marker="d", ms=3, mfc="none", lw=0.9, label=r"sideways, $k=2$, quasi-optimality")
nf = os.path.join(RES, "itr_noise.csv")
if os.path.exists(nf):
    bn = np.atleast_2d(np.loadtxt(nf, delimiter=",", skiprows=1)); bn = bn[bn[:, 1] != 2026]
    sb = np.unique(bn[:, 0])
    lc = np.array([bn[bn[:, 0] == s, 3].mean() for s in sb]); lcs = np.array([bn[bn[:, 0] == s, 3].std() for s in sb])
    bo = np.array([bn[bn[:, 0] == s, 5].mean() for s in sb]); bos = np.array([bn[bn[:, 0] == s, 5].std() for s in sb])
    ax[1].errorbar(sb, lc, yerr=lcs, fmt="r--", marker="s", ms=3, mfc="none", capsize=2, lw=0.9, label=r"ITR, $L$-curve")
    ax[1].errorbar(sb, bo, yerr=bos, fmt="b:", marker="^", ms=3, mfc="none", capsize=2, lw=0.9, label=r"ITR, best $\lambda$")
ax[1].set_xscale("log"); ax[1].set_ylim(0, 720); ax[1].set_ylabel(r"Error norm: $||f_{comp}-f||_{H^1}$"); ax[1].legend(loc="upper right", fontsize=6.5)
for a in ax: a.set_xlabel(r"Noise level: $\delta[^oC]$"); ps.log_grid(a); ps.sans_ticks(a)
fig.tight_layout(w_pad=2.0); save(fig, "noise_levels")

# ---------------------------------------------------------------- second example
f29 = os.path.join(RES, "sideways_final_29.npz")
if os.path.exists(f29):
    S2 = np.load(f29)
    fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
    pair(S2["f_exact"], S2["f"], S2["t"], ax[0], (200, 1300), leg="upper right")
    ps.transition_domain(ax[1], S2["x_all"] * 1e3, S2["t"][::3], S2["active"]); ps.sans_ticks(ax[1])
    fig.tight_layout(w_pad=2.0); save(fig, "example_single")
# ---------------------------------------------------------------- aborted transition
fab = os.path.join(RES, "aborted_example.npz")
if os.path.exists(fab):
    A = np.load(fab)
    fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
    pair(A["f"], A["f_est"], A["t"], ax[0], (200, 1400), leg="upper right")
    tt3 = A["t"][::3]
    ps.transition_domain(ax[1], A["x"] * 1e3, tt3, A["act_exact"])
    ax[1].contour(A["x_in"] * 1e3, tt3, A["act_est"].T.astype(float), levels=[0.5], colors="r", linewidths=0.9, linestyles="--")
    ax[1].axvline(A["x_in"][-1] * 1e3, color=ps.DARK, lw=0.5, ls=":")
    ps.sans_ticks(ax[1])
    fig.tight_layout(w_pad=2.0); save(fig, "aborted")
print("done")
