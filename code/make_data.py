"""Records of the test problem from the original data generator (ihcp/berntsson.py).

Writes ../results/berntsson_ex210.npz (Example 2.10, three transitions) and
../results/berntsson_ex29.npz (Example 2.9, one transition): the surface temperature f, the
temperature field U on 201 points and 5400 times after ten Picard sweeps, the coefficient b_p,
and the exact records g (sensor at x = 20 mm) and h (insulated end x = L). Run this first.
"""
import os
import time

import numpy as np

from ihcp import berntsson as B
from ihcp.model import L_SENSOR

RES = os.path.join("..", "results")
os.makedirs(RES, exist_ok=True)


def sensor(U, x, xs=L_SENSOR):
    s = xs / (x[1] - x[0]); i = int(np.floor(s)); w = s - i
    return (1 - w) * U[:, i] + w * U[:, i + 1]


for ex in ("210", "29"):
    t0 = time.time()
    D = B.create_test_example(ex, n_picard=10)
    t, x, f, U = D["t"], D["x"], D["f"], D["U"]
    np.savez_compressed(os.path.join(RES, "berntsson_ex%s.npz" % ex), t=t, x=x, f=f, U=U, Bp=B.phase_energy(U),
                        g=sensor(U, x), h=U[:, -1], err=D["err"])
    print("Example 2.%s: %d times, %d points, %.1f s" % (ex[1:], len(t), len(x), time.time() - t0), flush=True)
