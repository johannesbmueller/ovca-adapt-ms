"""Supplementary Figure S2, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/supplement/Supplementary_Figure_S02.ai` (artboard = page 1,
534 x 781 pt): every axes rectangle, tick, label position, font size, marker size/alpha,
box style, bracket, bar and matrix-dot style was measured from the .ai with
`utils.aispec`. Only data-derived content (points, boxes, per-cohort n, intersection
bars/labels/membership, per-cohort union bars/labels) comes from the current data.

Axis limits are the .ai's (y 352-1693 in A, 0-1638 for the intersection bars, 0-3638 for
the union bars) and only widen if new data fall outside them.

Data: same as `src/figS02_protein_ids.py` (load_discovery_data + nbutils.figS2_inputs;
needs the raw per-sample DIA-NN outputs).

Writes config.MANUSCRIPT/figures_updated/Supplementary_Figure_S02.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS02.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba, to_hex  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils.paper_utils import COHORT_COLORS  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S02.ai'
AI_PAGE = 1
W, H = 533.896, 781.479

BLACK = '#000000'
BOX_INK = '#1f1f1f'
GREY_TXT = '#444444'
VAL_TXT = '#333333'
SPINE_LW, TICK_LEN = 0.8, 2.2
FS_TICK, FS_LAB, FS_LET = 7.0, 9.0, 9.0
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
VERMILLION, BLUE = '#d55e00', '#0072b2'

# ---- panel A ---------------------------------------------------------------
RECT_A = (59.88, 26.56, 531.86, 212.88)
XLIM_A = (-0.635, 5.635)
YLIM_A = (352.1, 1693.0)
BOX_W, BOX_LW, BOX_A = 0.55, 0.9, 0.35
PT_A = 0.55
PT_D_BIG, PT_D_SMALL = 2.2, 1.6               # n <= 200 / n > 200
PT_EDGE_W = 0.25
XLAB_LEFT = {'Discovery': 94.8, 'Val1': 177.3, 'Val2': 252.6, 'Val3': 327.8,
             'Val4': 403.1, 'ValRP': 475.9}   # hand-placed labels (left origins)
XLAB_Y = 221.9
N_Y, N_DX = 31.4, -0.5
YLAB_A = (37.4, 110.85)                      # baseline x, centre y (rotated)
BRACKETS = [  # (x0, x1) in data units, colour, two text lines
    ((-0.35, 0.35), VERMILLION, ('Two-step database search',
                                 '(library-free -> project spectral library)')),
    ((0.65, 5.35), BLUE, ('Library search of each sample individually',
                          'vs the discovery spectral library')),
]
BR_Y, BR_H, BR_LW = 18.18, 4.10, 1.3
BR_TXT_Y = (9.2, 14.9)

# ---- panel B ---------------------------------------------------------------
RECT_U = (164.16, 232.43, 521.86, 351.31)     # intersection bars
YLIM_U = (0, 1638.2)
XLIM_U = (-0.7, 15.7)
BAR_W = 0.62
ROW0, ROW_STEP = 364.58, 14.27                # matrix row centres
RECT_S = (49.88, 0, 157.19, 443.05)           # union bars: x extent and bottom spine
XLIM_S = 3638.0
SET_H = 0.6
GREY_DOT, DARK_DOT = '#d9d9d9', '#333333'
D_GREY, D_DARK, MAT_LW = 3.7, 4.0, 1.4
BAND = '#f2f2f2'
YLAB_U = ((126.6, 281.75), (135.9, 282.25))
XLAB_U = (343.0, 450.2)
XLAB_S = (114.45, (470.0, 478.4))
ROWLAB_RIGHT = 49.8
LETTERS = {'A': (3.2, 10.0), 'B': (3.2, 229.2)}


def _desat(c, prop=0.75):
    import seaborn as sns
    return to_hex(sns.desaturate(c, prop))


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
    ax.tick_params(axis='both', length=TICK_LEN, width=SPINE_LW, color=BLACK,
                   labelcolor=BLACK, labelsize=FS_TICK, direction='out')
    ax.tick_params(axis='y', pad=1.3)
    ax.patch.set_alpha(0)


YTICK_DY = 0.7          # the .ai's y tick labels sit 0.7 pt higher than matplotlib's


def _nudge_yticklabels(ax, page, dy=YTICK_DY):
    from matplotlib.transforms import ScaledTranslation
    off = ScaledTranslation(0, dy / 72, page.fig.dpi_scale_trans)
    for t in ax.get_yticklabels():
        t.set_transform(t.get_transform() + off)


def _xpage(rect, xlim, x):
    x0, _, x1, _ = rect
    return x0 + (x - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)


# ---------------------------------------------------------------------------
# Panel A -- protein groups per sample
# ---------------------------------------------------------------------------
def panel_A(ax, s2, page):
    df, order = s2['df'], s2['order']
    _style(ax)
    pal = {c: COHORT_COLORS.get(c, '#888888') for c in order}
    data = [df.loc[df.cohort == c, 'n_proteins'].values for c in order]
    bp = ax.boxplot(data, positions=range(len(order)), widths=BOX_W, whis=1.5,
                    patch_artist=True, showfliers=False, manage_ticks=False, zorder=2,
                    whiskerprops=dict(color=BOX_INK, linewidth=BOX_LW),
                    capprops=dict(color=BOX_INK, linewidth=BOX_LW),
                    medianprops=dict(color=BOX_INK, linewidth=BOX_LW))
    for b, c in zip(bp['boxes'], order):
        b.set_facecolor(to_rgba(_desat(pal[c]), BOX_A))
        b.set_edgecolor(to_rgba(BOX_INK, BOX_A))
        b.set_linewidth(BOX_LW)
    for cap in bp['caps']:
        m = np.mean(cap.get_xdata())
        cap.set_xdata([m - BOX_W / 4, m + BOX_W / 4])
    rng = np.random.default_rng(0)
    for i, (c, v) in enumerate(zip(order, data)):
        big = len(v) > 200
        jitter = (rng.random(len(v)) - 0.5) * (0.34 if big else 0.26)
        d = PT_D_SMALL if big else PT_D_BIG
        ax.scatter(np.full(len(v), i) + jitter, v, s=d ** 2, color=pal[c], alpha=PT_A,
                   edgecolors=BLACK, linewidths=PT_EDGE_W, zorder=3)
    ax.set_xlim(*XLIM_A)
    lo, hi = YLIM_A
    allv = np.concatenate(data)
    lo, hi = min(lo, allv.min() - 20), max(hi, allv.max() + 20)
    ax.set_ylim(lo, hi)
    ax.set_yticks([t for t in range(400, 1601, 200) if lo <= t <= hi])
    _nudge_yticklabels(ax, page)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([])
    for i, (c, v) in enumerate(zip(order, data)):
        page.text(XLAB_LEFT.get(c, _xpage(RECT_A, XLIM_A, i)), XLAB_Y, c, size=FS_TICK,
                  color=BLACK)
        page.text(_xpage(RECT_A, XLIM_A, i) + N_DX, N_Y, f'n={len(v)}', size=FS_TICK,
                  ha='center', color=GREY_TXT)
    page.text(*YLAB_A, 'Protein groups quantified per sample', size=FS_LAB, ha='center',
              rotation=90, rotation_mode='anchor', color=BLACK)
    # search-strategy brackets (fixed artwork, drawn in page coordinates)
    for (d0, d1), col, lines in BRACKETS:
        x0, x1 = _xpage(RECT_A, XLIM_A, d0), _xpage(RECT_A, XLIM_A, d1)
        xs = np.array([x0, x0, x1, x1]) / page.w
        ys = 1 - np.array([BR_Y + BR_H, BR_Y, BR_Y, BR_Y + BR_H]) / page.h
        page.fig.add_artist(__import__('matplotlib').lines.Line2D(
            xs, ys, transform=page.fig.transFigure, color=col, lw=BR_LW,
            solid_joinstyle='miter', solid_capstyle='butt'))
        for yb, s in zip(BR_TXT_Y, lines):
            page.text((x0 + x1) / 2, yb, s, size=FS_TICK, ha='center', color=col)
    page.text(*LETTERS['A'], 'A', size=FS_LET, weight='bold', color=BLACK)


# ---------------------------------------------------------------------------
# Panel B -- UpSet: intersection bars, membership matrix, union bars
# ---------------------------------------------------------------------------
def panel_B(axes, s2, page):
    ax_u = axes
    top_int, keys, distinct = s2['top_int'], s2['keys'], s2['distinct_pg']
    pal = {c: COHORT_COLORS.get(c, '#888888') for c in keys}

    # intersection bars
    _style(ax_u)
    xs = np.arange(len(top_int))
    counts = [n for _, n in top_int]
    colors = ['#333333' if len(m) == len(keys)
              else (pal[list(m)[0]] if len(m) == 1 else '#7f7f7f') for m, _ in top_int]
    ax_u.bar(xs, counts, color=colors, width=BAR_W, edgecolor='white', lw=0.5, zorder=2)
    ax_u.set_xlim(*XLIM_U)
    top = max(YLIM_U[1], max(counts) * 1.14)
    ax_u.set_ylim(0, top)
    ax_u.set_yticks(range(0, int(top) + 1, 200))
    _nudge_yticklabels(ax_u, page)
    ax_u.set_xticks([])
    ax_u.tick_params(axis='x', length=0)
    x0, y0, x1, y1 = RECT_U
    sy = (y1 - y0) / top
    for x, n in zip(xs, counts):
        page.text(_xpage(RECT_U, XLIM_U, x), y1 - n * sy - 2.1, f'{n}', size=FS_TICK,
                  ha='center', color=BLACK)
    for (bx, cy), s in zip(YLAB_U, ('Protein groups', 'in intersection')):
        page.text(bx, cy, s, size=FS_LAB, ha='center', rotation=90, rotation_mode='anchor',
                  color=BLACK)

    # membership matrix (drawn in an axes spanning the matrix block, data = page pts)
    mx0, mx1 = RECT_U[0], RECT_U[2]
    my0, my1 = ROW0 - ROW_STEP / 2, ROW0 + ROW_STEP * (len(keys) - 0.5)
    ax_m = page.axes(mx0, my0, mx1, my1)
    ax_m.set_xlim(*XLIM_U)
    ax_m.set_ylim(len(keys) - 0.5, -0.5)
    ax_m.axis('off')
    for yi in range(0, len(keys), 2):
        ax_m.add_patch(Rectangle((XLIM_U[0], yi - 0.5), XLIM_U[1] - XLIM_U[0], 1.0,
                                 facecolor=BAND, edgecolor=BAND, lw=1.0, zorder=0))
    for xi, (members, _) in enumerate(top_int):
        ys = [yi for yi, c in enumerate(keys) if c in members]
        ax_m.scatter([xi] * len(keys), range(len(keys)), s=D_GREY ** 2, color=GREY_DOT,
                     linewidths=1.0, edgecolors=GREY_DOT, zorder=2)
        if ys:
            ax_m.plot([xi, xi], [min(ys), max(ys)], color=DARK_DOT, lw=MAT_LW, zorder=3,
                      solid_capstyle='butt')
            ax_m.scatter([xi] * len(ys), ys, s=D_DARK ** 2, color=DARK_DOT, linewidths=1.0,
                         edgecolors=DARK_DOT, zorder=4)
    page.text(*XLAB_U, f'Intersections, largest {len(top_int)} shown', size=FS_LAB,
              ha='center', color=BLACK)

    # per-cohort union bars, growing leftwards from x = 0
    sx0, _, sx1, sy_bot = RECT_S
    ax_s = page.axes(sx0, my0, sx1, sy_bot)
    set_vals = [distinct.get(c, 0) for c in keys]
    xmax = max(XLIM_S, max(set_vals) * 1.05)
    ax_s.barh(range(len(keys)), set_vals, color=[pal[c] for c in keys], alpha=0.85,
              edgecolor='white', lw=0.6, height=SET_H)
    ax_s.set_xlim(xmax, 0)
    nrows_extent = (sy_bot - my0) / ROW_STEP          # rows from top edge to the spine
    ax_s.set_ylim(-0.5 + nrows_extent, -0.5)
    for sp in ('top', 'right', 'left'):
        ax_s.spines[sp].set_visible(False)
    ax_s.spines['bottom'].set_linewidth(SPINE_LW)
    ax_s.spines['bottom'].set_color(BLACK)
    ax_s.set_yticks([])
    ticks = list(range(0, int(xmax) + 1, 500))
    ax_s.set_xticks(ticks)
    ax_s.tick_params(axis='x', length=TICK_LEN, width=SPINE_LW, color=BLACK,
                     labelbottom=False, direction='out')
    ax_s.patch.set_alpha(0)
    kx = (sx1 - sx0) / xmax
    for t in ticks:
        tx = sx1 - t * kx
        if t == 0:                                      # the .ai keeps "0" horizontal
            page.text(tx + 0.7, 451.0, '0', size=FS_TICK, ha='center', color=BLACK)
        else:
            page.text(tx + 3.6, 450.1, f'{t}', size=FS_TICK, ha='right', rotation=30,
                      rotation_mode='anchor', color=BLACK)
    for yi, (c, v) in enumerate(zip(keys, set_vals)):
        yc = ROW0 + yi * ROW_STEP
        if v:
            page.text(sx1 - v * 1.02 * kx, yc + 1.32, f'{int(v)}', size=FS_TICK,
                      ha='right', color=VAL_TXT)
        page.text(ROWLAB_RIGHT, yc + 2.12, c, size=FS_TICK, ha='right', color=BLACK)
    cx, (b1, b2) = XLAB_S
    page.text(cx, b1, 'Protein groups', size=FS_LAB, ha='center', color=BLACK)
    page.text(cx, b2, '(union per cohort)', size=FS_LAB, ha='center', color=BLACK)
    page.text(*LETTERS['B'], 'B', size=FS_LET, weight='bold', color=BLACK)


def load():
    from utils.paper_utils import load_discovery_data
    from utils import nbutils
    prot_df, meta_df, gene_dict = load_discovery_data()
    _keep = meta_df['pooled_category'].isin(['Healthy control', 'Benign adnexal mass', 'Malignant'])
    prot_df = prot_df.loc[_keep[_keep].index]          # the 1,022 analysed samples
    s2 = nbutils.figS2_inputs(prot_df, COHORTS, config.VALIDATION_DIRS)
    if s2 is None:
        raise SystemExit('raw DIA-NN per-sample outputs unavailable - see data/README.md')
    return s2


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    panel_A(page.axes(*RECT_A), data, page)
    panel_B(page.axes(*RECT_U), data, page)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S02')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
