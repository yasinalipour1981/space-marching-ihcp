"""Figures 1 to 4 (test problem): material tables, surface temperature, fields and records of the
original data generator. Writes PDF and PNG files to ../figures/.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ihcp import plotstyle as ps
from ihcp.berntsson import original_experiment

ps.setup()
OUT = os.path.join("..", "figures")
os.makedirs(OUT, exist_ok=True)
E = original_experiment(3.0, 2026)
grid, mat = E["grid"], E["mat"]
t, x_mm = grid.t, grid.x * 1e3
W, H = 3.1, 2.45


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=200); plt.close(fig)


# ---- surface temperature and surface phase transition coefficient
fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
ax[0].plot(t, E["f"], "k"); ax[0].set_xlabel(r"Time: $t[s]$"); ax[0].set_ylabel(r"Temperature: $f(t)[^oC]$")
ax[0].set_xlim(0, 2700); ax[0].set_ylim(200, 1400)
ax[1].plot(t, E["Bp"][0], "k"); ax[1].set_xlabel(r"Time: $t[s]$"); ax[1].set_ylabel(r"Phase transition energy: $b_p[u]$")
ax[1].set_xlim(0, 2700); ax[1].set_ylim(0, 2.5e6)
for a in ax: ps.sans_ticks(a)
fig.tight_layout(w_pad=2.0); save(fig, "surface_f_bp")

# ---- material properties (original tables)
u = np.linspace(350, 1400, 600)
fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
ax[0].plot(u, mat.a(u), "k"); ax[0].set_xlabel(r"Temperature: $u[^oC]$"); ax[0].set_ylabel(r"Thermal conductivity: $\kappa[W/m^oC]$")
ax[0].set_xlim(350, 1400); ax[0].set_ylim(25, 50)
ax[1].plot(u, mat.bn(u), "k"); ax[1].set_xlabel(r"Temperature: $u[^oC]$"); ax[1].set_ylabel(r"Heat capacity: $b_n(u)[J/m^{3o}C]$")
ax[1].set_xlim(350, 1400); ax[1].set_ylim(4.4e6, 6.4e6)
for a in ax: ps.sans_ticks(a)
fig.tight_layout(w_pad=2.0); save(fig, "material")

# ---- data, exact and noisy
fig, ax = plt.subplots(1, 2, figsize=(2 * W, H))
ax[0].plot(t, E["g"], "k-", label=r"$g(t)$"); ax[0].plot(t, E["h"], "r--", label=r"$h(t)$")
ax[0].set_ylabel(r"Temperature: $u(x_i,t)[^oC]$")
ax[1].plot(t, E["gd"], "k-", lw=0.6, label=r"$g_\delta(t)$"); ax[1].plot(t, E["hd"], "r-", lw=0.6, label=r"$h_\delta(t)$")
ax[1].set_ylabel(r"Measurements: $g_\delta(t),h_\delta(t)[^oC]$")
for a in ax:
    a.set_xlabel(r"Time: $t[s]$"); a.set_xlim(0, 2700); a.set_ylim(400, 1400); a.legend(loc="upper left"); ps.sans_ticks(a)
fig.tight_layout(w_pad=2.0); save(fig, "data")

# ---- fields: temperature, transition domain, b_p, b
st = 27
X, Y = np.meshgrid(x_mm[::2], t[::st], indexing="ij")
fig = plt.figure(figsize=(2 * W + 0.4, 2 * H + 1.2))
a1 = fig.add_subplot(2, 2, 1, projection="3d")
ps.mesh(a1, X, Y, E["U"][::2, ::st], r"Temperature: $u(x,t)[^oC]$")
a2 = fig.add_subplot(2, 2, 2)
ps.transition_domain(a2, x_mm, t[::3], (E["Bp"] > 0)[:, ::3]); ps.sans_ticks(a2)
a3 = fig.add_subplot(2, 2, 3, projection="3d")
ps.mesh(a3, X, Y, E["Bp"][::2, ::st], r"Phase transition energy: $b_p[u]$", zpower=6)
a4 = fig.add_subplot(2, 2, 4, projection="3d")
ps.mesh(a4, X, Y, mat.bn(E["U"][::2, ::st]) + E["Bp"][::2, ::st], r"Coefficient: $b[u][J/m^{3o}C]$", zpower=6)
fig.subplots_adjust(wspace=0.22, hspace=0.08)
pos = a2.get_position(); a2.set_position([pos.x0 + 0.05, pos.y0 + 0.06, pos.width * 0.82, pos.height * 0.72])
fig.savefig(os.path.join(OUT, "fields.png"), dpi=200); fig.savefig(os.path.join(OUT, "fields.pdf")); plt.close(fig)
print("figures written to", os.path.abspath(OUT))
