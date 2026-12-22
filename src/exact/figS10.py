"""Supplementary Figure S10, drawn at final size to match the curated Illustrator file.

Replica of the curated Illustrator file `manuscript/supplement/Supplementary_Figure_S07.ai`
(named for its original number; artboard = page 1, 493 x 762 pt). The technical-QC sibling
of S9 (`src/exact/figS09.py`): ten scatter panels
(malignant left, benign right) of P(malignant) against protein IDs and four contamination
indices. Every axes rectangle, tick, label position, font size, marker size/alpha, shading
and reference line was measured from the .ai with `utils.aispec`. Only data-derived
content (points, LOWESS curves, x-range/ticks, rho/p/n) comes from the current caches.

x-limits: in the .ai every LOWESS curve spans exactly 5 % in from both spine ends, i.e.
the x-range is the data range with matplotlib's default 5 % margin (log space for the
contamination indices). That rule is kept, so the axis follows the new data.

Data: same as `src/figS10_techqc_vs_prediction.py` (nbutils.figS10_inputs).

Writes config.FIGURES_OUT/Supplementary_Figure_S10.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS10.py
"""
import contextlib
import io
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils import nbutils  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S07.ai'
AI_PAGE = 1
W, H = 493.208, 762.330

BLACK = '#000000'
DASH_C = '#231f20'
EDGE_C = '#231f20'
SHADE_C, SHADE_A = '#bcbec0', 0.27
COL = {'Malignant': '#d55e00', 'Benign': '#009e73'}
SPINE_LW, TICK_LEN = 0.8, 2.2
MINOR_LW, MINOR_LEN = 0.6, 1.5
FS_TICK, FS_LAB, FS_ANN, FS_LET, FS_EXP = 7.0, 9.0, 7.0, 9.0, 3.66
SCAT_D, SCAT_A, EDGE_W = 2.7, 0.55, 0.25
LOWESS_LW = 1.7
DASH = (2.96, 1.28)

COL_X = {'L': (31.25, 235.82), 'R': (280.82, 485.38)}
ROW_Y = [(18.69, 132.64), (168.06, 282.00), (319.42, 433.37),
         (470.78, 584.73), (622.15, 736.09)]
KEYS = 'ABCDEFGHIJ'


def _rect(key):
    i = KEYS.index(key)
    x0, x1 = COL_X['L' if i % 2 == 0 else 'R']
    y0, y1 = ROW_Y[i // 2]
    return (x0, y0, x1, y1)


RECT = {k: _rect(k) for k in KEYS}
# Grey "correct side of 0.5" shading: hand-placed rectangles in the .ai
SHADE = {
    'A': (30.84, 18.02, 232.97, 75.80), 'B': (280.71, 75.67, 482.84, 132.63),
    'C': (31.49, 166.85, 233.62, 224.64), 'D': (280.71, 224.96, 482.84, 281.93),
    'E': (31.36, 318.60, 233.49, 376.39), 'F': (280.79, 376.43, 482.91, 433.39),
    'G': (31.44, 469.97, 233.57, 527.75), 'H': (280.82, 527.67, 482.95, 584.63),
    'I': (31.41, 621.34, 233.54, 679.12), 'J': (281.09, 679.17, 483.22, 736.14),
}
# Offsets relative to the spine box
TITLE_DY = -4.47           # title baseline above the top of the spine box
LET_DY = -9.67             # letter baseline above the top of the spine box
LET_X = {'L': 4.707, 'R': 254.271}
YLAB_X = {'L': 13.9, 'R': 263.5}       # rotated y-label baseline x
XLAB_DY = {False: 16.96, True: 19.70}  # x-label baseline below the bottom spine (lin/log)
XTL_DY = {False: 8.56, True: 10.80}    # x tick-label baseline below the bottom spine
XLAB_DX = {False: -1.0, True: 0.0}     # x-label offset from the axes centre (lin/log)
LIN_TL_DX = 0.5                        # linear tick label shift per digit beyond two
LOG_TL_DX = -0.2                       # '10^e' group shift from centred on the tick
EXP_DX, EXP_DY = 5.9, -3.6             # superscript offset from the '10' origin
YTL_PAD = 1.15                         # y tick label right edge 1.15 pt from tick end
# rho / p / n block: left x and the three baselines (hand-placed in the .ai)
STAT_XY = {
    'A': (202.3, (112.4, 120.4, 128.4)), 'B': (448.8, (24.5, 31.1, 37.6)),
    'C': (37.1, (262.1, 269.2, 276.4)), 'D': (434.2, (180.4, 188.0, 195.5)),
    'E': (209.4, (414.3, 421.8, 429.2)), 'F': (285.7, (340.7, 347.5, 354.3)),
    'G': (34.4, (566.3, 573.7, 581.1)), 'H': (451.8, (484.5, 491.7, 498.9)),
    'I': (207.2, (701.5, 708.4, 715.4)), 'J': (447.3, (631.6, 639.3, 646.9)),
}

_FP = FontProperties(family='Arial')


def _w(s, size):
    """Advance width of a string in Arial at `size` pt."""
    return TextPath((0, 0), s, size=size, prop=_FP).get_extents().width


def _side(key):
    return 'L' if KEYS.index(key) % 2 == 0 else 'R'


# ---------------------------------------------------------------------------
# Shared drawing helpers
# ---------------------------------------------------------------------------
def _style_axes(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
    ax.tick_params(axis='both', which='major', length=TICK_LEN, width=SPINE_LW,
                   color=BLACK, labelcolor=BLACK, labelsize=FS_TICK, direction='out')
    ax.tick_params(axis='both', which='minor', length=MINOR_LEN, width=MINOR_LW,
                   color=BLACK, direction='out')
    ax.tick_params(axis='y', pad=YTL_PAD)
    ax.tick_params(axis='x', labelbottom=False)
    ax.patch.set_alpha(0)


def _shade(ax, page, key):
    x0, y0, x1, y1 = SHADE[key]
    ax.add_patch(Rectangle((x0 / page.w, 1 - y1 / page.h), (x1 - x0) / page.w,
                           (y1 - y0) / page.h, transform=page.fig.transFigure,
                           facecolor=SHADE_C, alpha=SHADE_A, edgecolor='none', zorder=0,
                           clip_on=False))


def _page_x(ax, page, xv):
    """Data x -> page x (pt from left)."""
    return ax.transData.transform((xv, 0))[0] / page.fig.dpi * 72


def _xtick_labels(ax, page, key, log_x):
    x0, _, x1, y1 = RECT[key]
    lo, hi = ax.get_xlim()
    yb = y1 + XTL_DY[log_x]
    for t in ax.get_xticks():
        if not (min(lo, hi) - 1e-12 <= t <= max(lo, hi) + 1e-12):
            continue
        px = _page_x(ax, page, t)
        if not log_x:
            lab = f'{t:g}'
            # the .ai labels sit 0.5 pt right of the tick per digit beyond two
            page.text(px + LIN_TL_DX * (len(lab) - 2), yb, lab, size=FS_TICK, ha='center',
                      color=BLACK)
            continue
        e = int(round(np.log10(t)))
        es = str(e).replace('-', '−')
        wtot = EXP_DX + _w(es, FS_EXP)
        left = px - wtot / 2 + LOG_TL_DX
        page.text(left, yb, '10', size=FS_TICK, color=BLACK)
        page.text(left + EXP_DX, yb + EXP_DY, es, size=FS_EXP, color=BLACK)


def _labels(page, key, title, xlabel, log_x):
    x0, y0, x1, y1 = RECT[key]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    page.text(cx, y0 + TITLE_DY, title, size=FS_LAB, ha='center', color=BLACK)
    page.text(cx + XLAB_DX[log_x], y1 + XLAB_DY[log_x], xlabel, size=FS_LAB, ha='center', color=BLACK)
    page.text(YLAB_X[_side(key)], cy, 'Predicted P(malignant)', size=FS_LAB, ha='center',
              va='baseline', rotation=90, rotation_mode='anchor', color=BLACK)
    page.text(LET_X[_side(key)], y0 + LET_DY, key, size=FS_LET, weight='bold', color=BLACK)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def _scatter_panel(ax, page, key, d, xcol, xlabel, short, cname, scale, log_x):
    from scipy import stats as st
    from statsmodels.nonparametric.smoothers_lowess import lowess

    d = d[[xcol, 'p_mal']].apply(pd.to_numeric, errors='coerce').dropna()
    if log_x:
        d = d[d[xcol] > 0]
    x, y = d[xcol].values * scale, d['p_mal'].values
    _style_axes(ax)
    _shade(ax, page, key)
    if log_x:
        ax.set_xscale('log')
    ax.scatter(x, y, s=SCAT_D ** 2, facecolor=COL[cname], edgecolor=EDGE_C,
               linewidths=EDGE_W, alpha=SCAT_A, zorder=2)
    if len(d) > 15:
        lo = lowess(y, x, frac=0.7, return_sorted=True)
        ax.plot(lo[:, 0], lo[:, 1], color=BLACK, lw=LOWESS_LW, zorder=3,
                solid_capstyle='projecting')
    ax.axhline(0.5, ls=(0, DASH), lw=1.0, color=DASH_C, zorder=1.5)

    # x-range = data range + 5 % margin (as in the .ai), in log space for log axes
    if log_x:
        a, b = np.log10(x.min()), np.log10(x.max())
        pad = 0.05 * (b - a)
        ax.set_xlim(10 ** (a - pad), 10 ** (b + pad))
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        pad = 0.05 * (x.max() - x.min())
        ax.set_xlim(x.min() - pad, x.max() + pad)
        ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks(np.round(np.arange(0, 1.01, 0.2), 1))
    ax.set_yticklabels([f'{v:.1f}' for v in np.arange(0, 1.01, 0.2)])
    ax.tick_params(axis='y', which='minor', length=0)
    _xtick_labels(ax, page, key, log_x)

    rho, p = st.spearmanr(d[xcol], d['p_mal'])
    sx, (b1, b2, b3) = STAT_XY[key]
    for yb, s in ((b1, f'ρ = {rho:.3f}'), (b2, f'p = {p:.2g}'), (b3, f'n = {len(d)}')):
        page.text(sx, yb, s, size=FS_ANN, color=BLACK)
    _labels(page, key, f'{cname} samples  |  {short}', xlabel, log_x)


def _make_panel(key, xi, cname):
    def panel(ax, data, page):
        col, xlab, scale, short = data['xvars'][xi]
        D = data['D']
        _scatter_panel(ax, page, key, D[D['class'] == cname], col, xlab, short, cname,
                       scale, log_x=(col != 'n_ids'))
    panel.__name__ = f'panel_{key}'
    panel.__doc__ = f'{cname} samples, x variable #{xi}'
    return panel


panel_A = _make_panel('A', 0, 'Malignant')
panel_B = _make_panel('B', 0, 'Benign')
panel_C = _make_panel('C', 1, 'Malignant')
panel_D = _make_panel('D', 1, 'Benign')
panel_E = _make_panel('E', 2, 'Malignant')
panel_F = _make_panel('F', 2, 'Benign')
panel_G = _make_panel('G', 3, 'Malignant')
panel_H = _make_panel('H', 3, 'Benign')
panel_I = _make_panel('I', 4, 'Malignant')
panel_J = _make_panel('J', 4, 'Benign')

PANELS = dict(A=panel_A, B=panel_B, C=panel_C, D=panel_D, E=panel_E,
              F=panel_F, G=panel_G, H=panel_H, I=panel_I, J=panel_J)


def load():
    with contextlib.redirect_stdout(io.StringIO()):
        return nbutils.figS10_inputs(config.CACHES, verbose=False)


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    for key, fn in PANELS.items():
        fn(page.axes(*RECT[key]), data, page)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S10')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
