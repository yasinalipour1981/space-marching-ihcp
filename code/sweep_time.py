"""Time of one sweep (best and median of seven); with the argument "auto" also Algorithm 2.

usage: python sweep_time.py [auto]
"""
import sys
import time

import numpy as np

from ihcp import sideways as sw
from ihcp.berntsson import original_experiment
from ihcp.model import L_SENSOR, L_SLAB, U0, h1_norm

E = original_experiment(3.0, 2026)
grid, mat = E["grid"], E["mat"]
ts = []
for _ in range(7):
    t0 = time.time()
    sw.solve(mat, E["gd"], E["hd"], L_SENSOR, L_SLAB, grid.T, U0, 2 * np.pi / 88.8, return_field=False, flux_band=8)
    ts.append(time.time() - t0)
msg = "sweep: best %.2f s, median %.2f s" % (min(ts), np.median(ts))
if len(sys.argv) > 1 and sys.argv[1] == "auto":
    nrm = lambda v: h1_norm(v, grid.dtau)
    best = np.inf
    for _ in range(2):
        t0 = time.time()
        sw.solve_auto(mat, E["gd"], E["hd"], L_SENSOR, L_SLAB, grid.T, U0, periods=np.geomspace(15.0, 300.0, 33), norm=nrm, return_field=False, flux_band=8)
        best = min(best, time.time() - t0)
    msg += " | Algorithm 2 (33 periods): %.1f s" % best
print(msg, flush=True)
