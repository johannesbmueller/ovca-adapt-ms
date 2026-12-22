"""Supplementary Figure S9, drawn at final size to match the curated Illustrator file.

Replica of the curated Illustrator file `manuscript/supplement/Supplementary_Figure_S06.ai`
(named for its original number; artboard = page 1,
493 x 748 pt): every axes rectangle, tick, label position, font size, marker size/alpha,
box style, shading and reference line was measured from the .ai with `utils.aispec`.
Only data-derived content (points, LOWESS curves, boxes, rho/p/n, per-group n and
medians) comes from the current caches.

Data: same as `src/figS09_covariate_vs_prediction.py` (nbutils.figS9_inputs on
config.CACHES/confounding_score_per_sample.tsv).

Writes config.FIGURES_OUT/Supplementary_Figure_S09.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS09.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils import nbutils  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S06.ai'
AI_PAGE = 1
W, H = 493.208, 748.339

BLACK = '#000000'
GREY_TXT = '#444444'
DASH_C = '#231f20'
SHADE_C, SHADE_A = '#bcbec0', 0.27
COL = {'Malignant': '#d55e00', 'Benign': '#009e73'}
BOX_FILL = {'Malignant': '#ba611b', 'Benign': '#148a6a'}   # seaborn-desaturated
BOX_EDGE = {'Malignant': '#404040', 'Benign': '#2f2f2f'}
BOX_FILL_A, BOX_LW = 0.45, 0.9
SPINE_LW, TICK_LEN = 0.8, 2.22
FS_TICK, FS_LAB, FS_ANN, FS_LET = 7.0, 9.0, 7.0, 8.9
SCAT_D, SCAT_A = 2.67, 0.55          # scatter marker diameter (pt), alpha
STRIP_D, STRIP_A = 2.23, 0.75        # strip marker diameter (pt), alpha
EDGE_W = 0.25
LOWESS_LW = 1.7
DASH = (2.96, 1.28)

# Spine boxes
RECT = {
    'A': (32.73, 18.59, 235.94, 134.73), 'B': (280.65, 18.59, 483.86, 134.73),
    'C': (32.73, 171.15, 235.94, 287.28), 'D': (280.65, 171.15, 483.86, 287.28),
    'E': (32.73, 326.70, 235.94, 442.84), 'F': (280.65, 326.70, 483.86, 442.84),
    'G': (32.73, 486.26, 235.94, 602.39), 'H': (280.65, 486.26, 483.86, 602.39),
}
# Grey "correct side of 0.5" shading, hand-placed rectangles in the .ai
SHADE = {
    'A': (32.73, 18.59, 234.85, 76.37), 'B': (280.45, 76.46, 482.57, 134.24),
    'C': (32.73, 170.91, 234.85, 228.69), 'D': (280.45, 229.50, 482.57, 287.28),
    'E': (32.73, 326.66, 234.85, 384.44), 'F': (280.45, 384.76, 482.57, 442.55),
    'G': (32.95, 486.57, 235.07, 544.35), 'H': (280.45, 545.06, 482.57, 602.84),
}
# x-limits of the scatter panels (from the tick positions in the .ai)
XLIM = {'A': (15.601, 90.401), 'B': (15.552, 91.449),
        'C': (14.841, 55.759), 'D': (15.106, 58.993)}
XTICKS = {'A': range(20, 91, 10), 'B': range(20, 91, 10),
          'C': range(15, 56, 5), 'D': range(20, 56, 5)}
# Baseline origins of titles, x labels, letters, y-label baseline x
TITLE_Y = {'A': 14.1, 'B': 14.1, 'C': 166.7, 'D': 166.7,
           'E': 319.3, 'F': 319.3, 'G': 478.8, 'H': 478.8}
XLAB_Y = {'A': 154.6, 'B': 154.6, 'C': 307.4, 'D': 307.4,
          'E': 462.7, 'F': 462.7, 'G': 622.3, 'H': 622.3}
LETTER_XY = {'A': (8.3, 15.7), 'B': (256.3, 15.7), 'C': (8.3, 168.2), 'D': (256.3, 168.2),
             'E': (8.3, 323.8), 'F': (256.3, 323.8), 'G': (8.3, 483.3), 'H': (256.3, 483.3)}
YLAB_X = {'A': 14.5, 'C': 14.5, 'E': 14.5, 'G': 14.5,
          'B': 262.4, 'D': 262.4, 'F': 262.4, 'H': 262.4}
# rho / p / n block: left x and the three baselines
STAT_XY = {'A': (38.8, (115.8, 123.4, 131.1)), 'B': (286.9, (23.9, 31.5, 39.0)),
           'C': (197.5, (178.5, 186.3, 194.1)), 'D': (430.7, (174.0, 180.8, 187.7))}
# categorical panels: per-group n (top) and median (bottom) baselines, median x-offset
N_Y = {'E': 333.3, 'F': 333.3, 'G': 492.9, 'H': 492.9}
MED_Y = {'E': 441.8, 'F': 441.8, 'G': 601.4, 'H': 601.4}
MED_DX = {'E': 2.65, 'F': 0.60, 'G': 0.65, 'H': 0.60}
CAT_LAB_Y = {'E': 451.4, 'F': 451.4, 'G': 610.9, 'H': 610.9}
# category tick-label left x (hand-placed in the .ai), relative to the axes left spine
CAT_LAB_DX = {
    'Pre': 28.07, 'Peri/surgical': 86.37, 'Post': 162.47,
    'White': 12.17, 'Black': 53.07, 'Declined': 90.27, 'Asian': 134.27,
    'Other (n<5)': 168.47,
}

_FP = FontProperties(family='Arial')


def _w(s, size):
    """Advance width of a string in Arial at `size` pt."""
    return TextPath((0, 0), s, size=size, prop=_FP).get_extents().width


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
    ax.tick_params(axis='y', pad=1.05)
    ax.tick_params(axis='x', pad=0.9)
    ax.patch.set_alpha(0)


def _shade(ax, page, key):
    x0, y0, x1, y1 = SHADE[key]
    r = Rectangle((x0 / page.w, 1 - y1 / page.h), (x1 - x0) / page.w, (y1 - y0) / page.h,
                  transform=page.fig.transFigure, facecolor=SHADE_C, alpha=SHADE_A,
                  edgecolor='none', zorder=0, clip_on=False)
    ax.add_patch(r)


def _dash(ax):
    ax.axhline(0.5, ls=(0, DASH), lw=1.0, color=DASH_C, zorder=1.5)


def _labels(page, key, title, xlabel):
    x0, _, x1, _ = RECT[key]
    _, y0, _, y1 = RECT[key]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    page.text(cx, TITLE_Y[key], title, size=FS_LAB, ha='center', color=BLACK)
    page.text(cx, XLAB_Y[key], xlabel, size=FS_LAB, ha='center', color=BLACK)
    page.text(YLAB_X[key], cy, 'Predicted P(malignant)', size=FS_LAB, ha='center',
              va='baseline', rotation=90, rotation_mode='anchor', color=BLACK)
    lx, ly = LETTER_XY[key]
    page.text(lx, ly, key, size=FS_LET, weight='bold', color=BLACK)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def _scatter_panel(ax, page, key, d, xcol, xlabel, cname):
    from scipy import stats as st
    from statsmodels.nonparametric.smoothers_lowess import lowess

    d = d[[xcol, 'p_mal']].apply(pd.to_numeric, errors='coerce').dropna()
    x, y = d[xcol].values, d['p_mal'].values
    _style_axes(ax)
    _shade(ax, page, key)
    ax.scatter(x, y, s=SCAT_D ** 2, facecolor=COL[cname], edgecolor=BLACK,
               linewidths=EDGE_W, alpha=SCAT_A, zorder=2)
    if len(d) > 15:
        lo = lowess(y, x, frac=0.7, return_sorted=True)
        ax.plot(lo[:, 0], lo[:, 1], color=BLACK, lw=LOWESS_LW, zorder=3,
                solid_capstyle='butt')
    _dash(ax)
    lo_, hi_ = XLIM[key]
    if len(x) and (x.min() < lo_ or x.max() > hi_):      # new data outside the .ai range
        pad = 0.05 * (x.max() - x.min())
        lo_, hi_ = min(lo_, x.min() - pad), max(hi_, x.max() + pad)
    ax.set_xlim(lo_, hi_)
    ax.set_xticks([t for t in XTICKS[key] if lo_ <= t <= hi_])
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks(np.round(np.arange(0, 1.01, 0.2), 1))
    ax.set_yticklabels([f'{v:.1f}' for v in np.arange(0, 1.01, 0.2)])

    rho, p = st.spearmanr(x, y)
    sx, (b1, b2, b3) = STAT_XY[key]
    for yb, s in ((b1, f'ρ = {rho:.3f}'), (b2, f'p = {p:.2g}'), (b3, f'n = {len(d)}')):
        page.text(sx, yb, s, size=FS_ANN, color=BLACK)
    short = xlabel.split(' (')[0]
    _labels(page, key, f'{cname} samples  |  {short}', xlabel)


def _box_panel(ax, page, key, d, xcol, xlabel, order, cname, seed):
    d = d[d[xcol].notna()]
    present = [o for o in order if (d[xcol] == o).sum() > 0]
    _style_axes(ax)
    _shade(ax, page, key)
    rng = np.random.default_rng(seed)
    data = [d.loc[d[xcol] == o, 'p_mal'].dropna().values for o in present]
    bp = ax.boxplot(data, positions=range(len(present)), widths=0.55, whis=1.5,
                    patch_artist=True, showfliers=False, manage_ticks=False, zorder=1.8,
                    boxprops=dict(facecolor=(0, 0, 0, 0), edgecolor=BOX_EDGE[cname],
                                  linewidth=BOX_LW),
                    whiskerprops=dict(color=BOX_EDGE[cname], linewidth=BOX_LW),
                    capprops=dict(color=BOX_EDGE[cname], linewidth=BOX_LW),
                    medianprops=dict(color=BOX_EDGE[cname], linewidth=BOX_LW))
    from matplotlib.colors import to_rgba
    for b in bp['boxes']:
        b.set_facecolor(to_rgba(BOX_FILL[cname], BOX_FILL_A))
        b.set_edgecolor(to_rgba(BOX_EDGE[cname], BOX_FILL_A))   # seaborn alpha hits the outline too
    for c in bp['caps']:                       # seaborn caps = half the box width
        xs = c.get_xdata()
        m = xs.mean()
        c.set_xdata([m - 0.1375, m + 0.1375])
    for i, v in enumerate(data):
        jx = i + rng.uniform(-0.28, 0.28, len(v))
        ax.scatter(jx, v, s=STRIP_D ** 2, facecolor=COL[cname], edgecolor=BLACK,
                   linewidths=EDGE_W, alpha=STRIP_A, zorder=2.5)
    _dash(ax)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylim(-0.12, 1.12)
    ax.set_yticks(np.round(np.arange(0, 1.01, 0.2), 1))
    ax.set_yticklabels([f'{v:.1f}' for v in np.arange(0, 1.01, 0.2)])
    ax.set_xticks([order.index(o) for o in present])
    ax.set_xticklabels([])

    x0, _, x1, _ = RECT[key]
    step = (x1 - x0) / len(order)
    for o, v in zip(present, data):
        xc = x0 + step * (order.index(o) + 0.5)
        s_n = f'n={len(v)}'
        page.text(xc + 0.195 * _w(s_n, FS_ANN), N_Y[key], s_n, size=FS_ANN, ha='center',
                  color=GREY_TXT)
        page.text(xc + MED_DX[key], MED_Y[key], f'{np.median(v):.2f}', size=FS_ANN,
                  ha='center', color=GREY_TXT)
        page.text(x0 + CAT_LAB_DX.get(o, step * (order.index(o) + 0.5) - _w(o, 7) / 2),
                  CAT_LAB_Y[key], o, size=FS_TICK, color=BLACK)
    _labels(page, key, f'{cname} samples  |  {xlabel}', xlabel)


def panel_A(ax, data, page):
    D = data['D']
    _scatter_panel(ax, page, 'A', D[D['class'] == 'Malignant'], 'Patient age',
                   'Patient age (years)', 'Malignant')


def panel_B(ax, data, page):
    D = data['D']
    _scatter_panel(ax, page, 'B', D[D['class'] == 'Benign'], 'Patient age',
                   'Patient age (years)', 'Benign')


def panel_C(ax, data, page):
    D = data['D']
    _scatter_panel(ax, page, 'C', D[D['class'] == 'Malignant'], 'Body mass index',
                   'BMI (kg/m²)', 'Malignant')


def panel_D(ax, data, page):
    D = data['D']
    _scatter_panel(ax, page, 'D', D[D['class'] == 'Benign'], 'Body mass index',
                   'BMI (kg/m²)', 'Benign')


MENO_ORDER = ['Pre', 'Peri/surgical', 'Post']
RACE_ORDER = ['White', 'Black', 'Declined', 'Asian', 'Other (n<5)']


def panel_E(ax, data, page):
    D = data['D']
    _box_panel(ax, page, 'E', D[D['class'] == 'Malignant'], 'Meno_grp',
               'Menopausal status', MENO_ORDER, 'Malignant', seed=5)


def panel_F(ax, data, page):
    D = data['D']
    _box_panel(ax, page, 'F', D[D['class'] == 'Benign'], 'Meno_grp',
               'Menopausal status', MENO_ORDER, 'Benign', seed=6)


def panel_G(ax, data, page):
    D = data['D']
    _box_panel(ax, page, 'G', D[D['class'] == 'Malignant'], 'Race_grp', 'Race',
               RACE_ORDER, 'Malignant', seed=7)


def panel_H(ax, data, page):
    D = data['D']
    _box_panel(ax, page, 'H', D[D['class'] == 'Benign'], 'Race_grp', 'Race',
               RACE_ORDER, 'Benign', seed=8)


PANELS = dict(A=panel_A, B=panel_B, C=panel_C, D=panel_D,
              E=panel_E, F=panel_F, G=panel_G, H=panel_H)


def load():
    return nbutils.figS9_inputs(config.CACHES, verbose=False)


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    for key, fn in PANELS.items():
        fn(page.axes(*RECT[key]), data, page)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S09')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
