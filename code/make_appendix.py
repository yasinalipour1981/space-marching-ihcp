"""Write ../results/appendix_data.tex: the data of the test problem (Appendix A, Tables VIII to X)
as set in the original data generator.
"""
import os

import numpy as np

from ihcp.berntsson import K_TEMP, K_VALS, C_TEMP, C_VALS, F_KNOTS

OUT = os.path.join("..", "results", "appendix_data.tex")
BS = chr(92)
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def tex(s):
    return s.replace("\\\\", BS + BS)


lines = []
w = lines.append
w(r"\appendix")
w(r"\section{Data of the test problem}\label{app:data}")
w("")
w(r"This appendix lists the data that define the test problem of Section \ref{sec:numerics}, as they are set in the program that generated the data of \cite{Ngendahayo2026}. "
  r"Table \ref{tab:appmat} gives the values through which the thermal conductivity $a=\kappa$ and the heat capacity $b_n$ are interpolated. "
  r"The conductivity is the cubic spline through its 26 values whose slopes at the two ends are those of the cubic polynomials through the first four and through the last four values. "
  r"The heat capacity is the natural cubic spline through its 27 values. Above $1300\,^\circ$C both functions are continued by their last tabulated value. "
  r"Tables \ref{tab:appf210} and \ref{tab:appf29} give the knots and the values that define the exact surface temperatures of the two examples. "
  r"Both are cubic splines through these values, with the end slopes determined in the same way as for the conductivity. "
  r"The records are computed on the grid of 201 equidistant points in $[0,L]$ and at the 5400 times $t_j=jT/5399$, with $T=2700$ s. "
  r"The phase transitions are those of Table \ref{tab:phases}, the slab is insulated at $x=L$ when the records are generated, and the noise is normally distributed with the standard deviation stated in each experiment.")
w("")
# material table: (u, kappa) in two blocks, (u, b_n) in two blocks
w(r"\begin{table}[htbp]")
w(r"\centering")
w(r"\caption{Thermal conductivity $\kappa$ [W/(m\,$^\circ$C)] and heat capacity $b_n$ [$10^6$ J/(m$^3\,^\circ$C)] of the test material at the temperatures $u$ [$^\circ$C] of the data generator of \cite{Ngendahayo2026}.}")
w(r"\begin{tabular}{|c|c|c|c||c|c|c|c|}")
w(r"\hline")
w(r"$u$ & $\kappa$ & $u$ & $\kappa$ & $u$ & $b_n$ & $u$ & $b_n$\\")
w(r"\hline\hline")
nk, nc = len(K_TEMP), len(C_TEMP)
hk, hc = (nk + 1) // 2, (nc + 1) // 2
for i in range(max(hk, hc)):
    cells = []
    for T, V, half, fmt, scale in ((K_TEMP, K_VALS, hk, "%.1f", 1.0), (C_TEMP, C_VALS, hc, "%.2f", 1e-6)):
        for j in (i, i + half):
            if (j < half or i + half == j) and j < len(T) and (j >= half or i < half):
                cells += ["%.0f" % T[j], fmt % (V[j] * scale)]
            else:
                cells += ["", ""]
    w(" & ".join(cells) + r"\\")
w(r"\hline")
w(r"\end{tabular}")
w(r"\label{tab:appmat}")
w(r"\end{table}")
w("")
for ex, lab, name, per in (("210", "tab:appf210", "Example 2.10 (three transitions)", 10), ("29", "tab:appf29", "Example 2.9 (one transition)", 12)):
    tv, uv = F_KNOTS[ex]
    w(r"\begin{table}[htbp]")
    w(r"\centering")
    w(r"\caption{Exact surface temperature of %s: knots $t$ [min] and values $f$ [$^\circ$C] of the cubic spline.}" % name)
    w(r"\begin{tabular}{|c|" + "c|" * per + "}")
    w(r"\hline")
    for i in range(0, len(tv), per):
        tt = ["%.0f" % (v / 60.0) for v in tv[i:i + per]]; ff = ["%.0f" % v for v in uv[i:i + per]]
        tt += [""] * (per - len(tt)); ff += [""] * (per - len(ff))
        w("$t$ & " + " & ".join(tt) + r"\\")
        w("$f$ & " + " & ".join(ff) + r"\\")
        w(r"\hline")
    w(r"\end{tabular}")
    w(r"\label{%s}" % lab)
    w(r"\end{table}")
    w("")
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines))
print("written", OUT, "| kappa values", nk, "| b_n values", nc, "| knots", len(F_KNOTS["210"][0]), len(F_KNOTS["29"][0]))
