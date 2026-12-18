"""Figure style that follows the look of the base paper (MATLAB graphics, LaTeX labels)."""
import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

# blue - teal - green - orange - yellow map in the spirit of the MATLAB default
_ANCHORS = [
    (0.2422, 0.1504, 0.6603), (0.2810, 0.3228, 0.9579), (0.1786, 0.5289, 0.9682),
    (0.0689, 0.6948, 0.8394), (0.2161, 0.7843, 0.5923), (0.6720, 0.7793, 0.2227),
    (0.9970, 0.7659, 0.2199), (0.9769, 0.9839, 0.0805),
]
CMAP = LinearSegmentedColormap.from_list("bty", _ANCHORS, N=256)
GRID = (0.87, 0.87, 0.87)
DARK = (0.15, 0.15, 0.15)


def setup():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.5,
        "axes.edgecolor": DARK, "xtick.color": DARK, "ytick.color": DARK, "axes.labelcolor": DARK,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.0,
        "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": DARK,
        "legend.framealpha": 1.0, "legend.borderpad": 0.3, "legend.handlelength": 2.6,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
    })
    for ax in ("xtick.labelsize", "ytick.labelsize"):
        mpl.rcParams[ax] = 8


def sans_ticks(ax):
    """Tick labels in a sans serif face, as MATLAB draws them."""
    for lab in ax.get_xticklabels() + ax.get_yticklabels() + (ax.get_zticklabels() if hasattr(ax, "get_zticklabels") else []):
        lab.set_fontfamily("DejaVu Sans")
        lab.set_fontsize(7.5)


def log_grid(ax, which="both"):
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.grid(True, which="minor", color=GRID, linewidth=0.35, linestyle=":")


def mesh(ax, X, Y, Z, zlabel, xlabel=r"Position: $x[mm]$", ylabel=r"Time: $t[s]$", stride=(1, 1), lw=0.25,
         elev=30.0, azim=-127.5, vmin=None, vmax=None, zpower=0):
    """MATLAB like mesh: white faces, edges coloured by height.

    zpower = p plots Z / 10^p and writes the factor next to the z axis, as MATLAB does.
    """
    if zpower:
        Z = Z / 10.0**zpower
        ax.text2D(0.03, 0.80, r"$\times10^{%d}$" % zpower, transform=ax.transAxes, fontsize=8, family="DejaVu Sans")
    norm = Normalize(Z.min() if vmin is None else vmin, Z.max() if vmax is None else vmax)
    Zc = 0.25 * (Z[:-1, :-1] + Z[1:, :-1] + Z[:-1, 1:] + Z[1:, 1:])
    surf = ax.plot_surface(X, Y, Z, rstride=stride[0], cstride=stride[1], facecolors=CMAP(norm(Z)),
                           linewidth=lw, shade=False, antialiased=True)
    edge = CMAP(norm(Zc[::stride[0], ::stride[1]])).reshape(-1, 4)
    surf.set_facecolor((1, 1, 1, 1))
    surf.set_edgecolor(edge)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel(xlabel, labelpad=-4); ax.set_ylabel(ylabel, labelpad=-4)
    ax.zaxis.set_rotate_label(False); ax.set_zlabel(zlabel, labelpad=4, rotation=90)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 1)); axis.pane.set_edgecolor(GRID)
        axis._axinfo["grid"].update(color=GRID, linewidth=0.5)
        axis.line.set_color(DARK); axis.line.set_linewidth(0.5)
    ax.tick_params(pad=-2, length=2)
    sans_ticks(ax)
    ax.set_box_aspect((1.25, 1.25, 0.8))
    return surf


def transition_domain(ax, x_mm, t, active, facecolor=(0.45, 0.45, 0.45), edge="k"):
    """Grey bands in the (x, t) plane where a phase transition is in progress."""
    act = active.astype(float)
    ax.contourf(x_mm, t, act.T, levels=[0.5, 1.5], colors=[facecolor])
    ax.contour(x_mm, t, act.T, levels=[0.5], colors=edge, linewidths=0.7)
    ax.set_xlabel(r"Position: $x[mm]$"); ax.set_ylabel(r"Time: $t[s]$")
    ax.set_xlim(x_mm[0], x_mm[-1]); ax.set_ylim(t[0], t[-1])
