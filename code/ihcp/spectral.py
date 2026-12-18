"""Frequency domain smoothers for a record on a uniform time grid.

The record is extended at both ends before it is filtered with a cosine transform, so that
the ends of the data are far away from the ends of the transform interval:
  * at t = 0 by the odd reflection about the known initial value, which the symmetric
    filter then preserves exactly and which continues the slope of the record;
  * at t = T by the odd reflection about the end value of the straight line fitted by least
    squares to the last window of the record (the analogue of the natural end of a spline).
The extensions are several cut-off periods long, so the filter has decayed before the
transform boundary can be felt in the data region.

Filter shapes (gain 1/2 at the cut-off frequency omega_c in every case):
  butter : 1 / (1 + (omega / omega_c)^(2k))                  the smoothing spline of order k
  tikh   : 1 / (1 + exp(2 c (sqrt(omega) - sqrt(omega_c)))) the Tikhonov filter of the linear
           sideways heat equation with constant coefficients, c = L1 sqrt(b / (2a))
"""
import numpy as np
from scipy.fft import dct, idct


class SpectralDerivative:
    def __init__(self, n, dt, omega_c, shape="butter", order=2, expo=5.66, stencil=2, window=None, pads=4.0,
                 end_deg=2, wfac=1.0):
        self.n, self.dt, self.omega_c = n, dt, omega_c
        self.shape, self.order, self.expo, self.stencil = shape, int(order), float(expo), int(stencil)
        W = window if window is not None else int(round(wfac * 2.0 * np.pi / (omega_c * dt)))
        self.W = int(min(max(W, 8), n // 4))
        self.end_deg = int(end_deg)
        self.P = int(min(max(int(pads * 2.0 * np.pi / (omega_c * dt)), 16), n - 1))
        m = n + 2 * self.P
        Tm = (m - 1) * dt
        w = np.arange(m) * np.pi / Tm                     # frequencies of the DCT-I modes
        if shape == "butter":
            self.gain = 1.0 / (1.0 + (w / omega_c) ** (2 * self.order))
        elif shape == "tikh":
            self.gain = 1.0 / (1.0 + np.exp(np.clip(2.0 * self.expo * (np.sqrt(w) - np.sqrt(omega_c)), -60, 60)))
        else:
            raise ValueError(shape)

    def _extend(self, z):
        P, W = self.P, self.W
        left = 2.0 * z[0] - z[P:0:-1]                      # odd reflection about (t0, z0)
        tt = np.arange(W) * self.dt
        A = np.vander(tt - tt[-1], self.end_deg + 1, increasing=True)
        v1 = np.linalg.lstsq(A, z[-W:], rcond=None)[0][0]
        right = 2.0 * v1 - z[-2:-P - 2:-1]                  # odd reflection about (T, v1), v1 from the fit
        return np.concatenate([left, z, right])

    def smooth(self, z):
        y = self._extend(np.asarray(z, float))
        s = idct(dct(y, type=1) * self.gain, type=1)
        return s[self.P:self.P + self.n]

    def diff(self, s):
        dt = self.dt
        d = np.empty_like(s)
        if self.stencil == 4 and len(s) >= 6:
            d[2:-2] = (s[:-4] - 8.0 * s[1:-3] + 8.0 * s[3:-1] - s[4:]) / (12.0 * dt)
            d[0] = (-11.0 * s[0] + 18.0 * s[1] - 9.0 * s[2] + 2.0 * s[3]) / (6.0 * dt)
            d[1] = (-2.0 * s[0] - 3.0 * s[1] + 6.0 * s[2] - s[3]) / (6.0 * dt)
            d[-2] = (2.0 * s[-1] + 3.0 * s[-2] - 6.0 * s[-3] + s[-4]) / (6.0 * dt)
            d[-1] = (11.0 * s[-1] - 18.0 * s[-2] + 9.0 * s[-3] - 2.0 * s[-4]) / (6.0 * dt)
        else:
            d[1:-1] = (s[2:] - s[:-2]) / (2.0 * dt)
            d[0] = (-3.0 * s[0] + 4.0 * s[1] - s[2]) / (2.0 * dt)
            d[-1] = (3.0 * s[-1] - 4.0 * s[-2] + s[-3]) / (2.0 * dt)
        return d

    def ddt(self, y, smooth=True):
        return self.diff(self.smooth(y) if smooth else y)
