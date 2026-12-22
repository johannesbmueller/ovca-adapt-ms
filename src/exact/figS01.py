"""Supplementary Figure S1, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/supplement/Supplementary_Figure_S01.ai` (artboard = page 1,
493 x 748 pt): every axes rectangle, tick, label position, font size, marker size/alpha,
legend and colour-bar placement was measured from the .ai with `utils.aispec`. Only
data-derived content (points, explained variance, per-month n, protein n, colour range)
comes from the current data.

Wording follows the .ai, which differs from the panel builder in two places: plates are
labelled `P01`... (metadata holds `WSR00000001`...) and acquisition time is grouped by
MONTH (`2024-03 (n=80)`), not by the full run date.

Data: same as `src/figS01_batch_qc.py` (load_discovery_data restricted to the four
diagnostic categories, n=1,022, + nbutils.figS1_pca).

Writes config.MANUSCRIPT/figures_updated/Supplementary_Figure_S01.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS01.py
"""
import os
import re
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils.paper_utils import CATEGORY_ORDER, CATEGORY_SHORT, CATEGORY_COLORS  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S01.ai'
AI_PAGE = 1
W, H = 493.208, 748.339

BLACK = '#000000'
EDGE = '#231f20'
SPINE_LW, TICK_LEN = 0.8, 1.88
FS_TICK, FS_TITLE, FS_AXLAB, FS_LEG, FS_LET = 7.0, 7.0, 9.0, 7.0, 9.0
EDGE_W = 0.25

# marker diameters (pt) and alphas (ExtGState values in the .ai)
D_CAT, A_CAT = 1.774, 0.55
D_TIME, A_TIME = 1.774, 0.60
D_PLATE, A_PLATE = 1.882, 0.60
D_PROT, A_PROT = 1.882, 0.85
D_NA, A_NA, C_NA = 1.536, 0.50, '#dddddd'
BATCH_ORDER = ['B1', 'B2', 'B3']
BATCH_MARKERS = {'B1': 'o', 'B2': '^', 'B3': 's'}

COLX = [(22.26, 149.95), (186.04, 313.73), (349.82, 477.51)]
COLX_CB = [(22.26, 141.52), (186.04, 305.30), (349.82, 469.09)]   # row 3 (colour bars)
ROWY = [(50.99, 173.65), (210.74, 333.41), (370.49, 493.16)]
CBAR = [(144.07, 373.09, 149.95, 490.56), (307.86, 373.09, 313.73, 490.56),
        (471.64, 373.09, 477.51, 490.56)]
RECT = {}
for r, letters in enumerate(('ABC', 'DEF', 'GHI')):
    for c, k in enumerate(letters):
        x0, x1 = (COLX_CB if r == 2 else COLX)[c]
        RECT[k] = (x0, ROWY[r][0], x1, ROWY[r][1])

LETTER_XY = {k: (COLX[c][0] - 15.36, (7.6, 206.3, 366.1)[r])
             for r, letters in enumerate(('ABC', 'DEF', 'GHI'))
             for c, k in enumerate(letters)}
LETTER_X_ADJ = {'G': 1.0, 'H': 1.0, 'I': 1.0}          # G-I letters sit 1 pt further right
# title baseline origin (left x, y)
TITLE_XY = {'A': (42.6, 8.2), 'B': (207.7, 8.2), 'C': (365.4, 8.2),
            'D': (35.1, 207.0), 'E': (200.2, 207.0), 'F': (349.0, 207.0),
            'G': (35.1, 366.7), 'H': (197.1, 366.7), 'I': (359.8, 366.7)}
TITLE_C2 = (377.0, 16.6)                                  # second line of title C
# axis labels: x label centre x and baseline y; y label baseline x and centre y
XLAB = {'A': 93.7, 'B': 257.5, 'C': 421.3, 'D': 93.7, 'E': 257.5, 'F': 421.3,
        'G': 89.5, 'H': 253.3, 'I': 417.1}
XLAB_Y = (191.9, 351.7, 511.4)
YLAB_X = (12.6, 176.4, 340.2)
YLAB_CY = (104.95, 265.75, 425.55)
YTICK_CX = (16.43, 180.21, 343.99)                        # y tick labels are centred
CB_LAB_X = (140.7, 305.3, 468.3)                          # colour-bar label baseline x
CB_LAB_CY = (426.5, 427.05, 425.5)
XTICK_BASE = (181.9, 341.6, 501.4)               # x tick-label baselines per row
CB_TICK_DY = 0.4                                 # colour-bar labels sit 0.4 pt higher

# legends (marker centre x, text left x, row centres / baselines)
CAT_LEG = {'cols': [(56.45, 60.2), (92.45, 96.2)], 'rows': [32.39, 40.70],
           'base': [34.3, 42.6], 'd': 2.66}
TIME_LEG = {'cols': [(195.31, 198.8), (256.70, 260.2)], 'rows': [32.39, 40.70],
            'base': [34.3, 42.6], 'd': 2.49}
BATCH_LEG = {'x': 361.66, 'tx': 365.4, 'rows': [31.87, 38.19, 44.51],
             'base': [34.2, 40.5, 46.9], 'size': 3.76, 'title': (348.1, 28.5)}
PLATE_LEG = {'cols': [(399.70, 402.7), (418.92, 421.6), (438.94, 441.8), (457.90, 460.8)],
             'rows': [32.885, 38.625, 44.555, 50.275], 'base': [34.8, 40.5, 46.4, 52.1],
             'd': 2.51, 'title': (428.1, 27.4)}


def plate_label(p):
    """`WSR00000001` -> `P01` (the .ai wording)."""
    m = re.search(r'(\d+)$', str(p))
    return f'P{int(m.group(1)):02d}' if m else str(p)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fig_xy(page, x, y):
    return x / page.w, 1 - y / page.h


def _marker(page, x, y, d, color, alpha, marker='o', edge=True):
    fx, fy = _fig_xy(page, x, y)
    page.fig.add_artist(plt.Line2D(
        [fx], [fy], transform=page.fig.transFigure, marker=marker, linestyle='none',
        markersize=d, markerfacecolor=color, alpha=alpha,
        markeredgecolor=EDGE if edge else 'none', markeredgewidth=EDGE_W if edge else 0))


def _style_axes(ax, row, col):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
    ax.tick_params(axis='both', length=TICK_LEN, width=SPINE_LW, color=BLACK,
                   labelcolor=BLACK, labelsize=FS_TICK, direction='out')
    ax.tick_params(axis='x', pad=1.4)
    x0 = RECT['ABC'[col]][0]
    ax.tick_params(axis='y', pad=(x0 - TICK_LEN) - YTICK_CX[col])
    for t in ax.get_yticklabels():
        t.set_horizontalalignment('center')
    ax.patch.set_alpha(0)


def _w(s, size=FS_TICK):
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    return TextPath((0, 0), s, size=size, prop=FontProperties(family='Arial')).get_extents().width


def _fixed_ticks(lo, hi):
    loc = MaxNLocator(nbins='auto', steps=[1, 2, 2.5, 5, 10])
    return [t for t in loc.tick_values(lo, hi) if lo - 1e-9 <= t <= hi + 1e-9]


def _finish(ax, page, key, ve, title):
    row = 'ABCDEFGHI'.index(key) // 3
    col = 'ABCDEFGHI'.index(key) % 3
    ax.autoscale_view()
    x0l, x1l = ax.get_xlim()
    ax.set_xlim(x0l, x1l)
    ax.set_ylim(*ax.get_ylim())
    xt = _fixed_ticks(x0l, x1l)
    ax.set_xticks(xt)
    ax.set_yticks(_fixed_ticks(*ax.get_ylim()))
    _style_axes(ax, row, col)
    for t in ax.get_yticklabels():
        t.set_horizontalalignment('center')
    # x tick labels drawn on the page: the .ai centres them slightly right of the tick,
    # by an amount that grows with the label width (measured: '0' 0, '10' 0.5, '-10' 1.3)
    ax.set_xticklabels([])
    rx0, _, rx1, _ = RECT[key]
    for t in xt:
        lab = f'{t:g}'.replace('-', '\u2212')
        px = rx0 + (t - x0l) / (x1l - x0l) * (rx1 - rx0)
        page.text(px + 0.13 * (_w(lab) - 3.9), XTICK_BASE[row], lab, size=FS_TICK,
                  ha='center', color=BLACK)
    page.text(XLAB[key], XLAB_Y[row], f'PC1 ({ve[0]:.1f} %)', size=FS_AXLAB, ha='center',
              color=BLACK)
    page.text(YLAB_X[col], YLAB_CY[row], f'PC2 ({ve[1]:.1f}%)', size=FS_AXLAB,
              ha='center', rotation=90, rotation_mode='anchor', color=BLACK)
    tx, ty = TITLE_XY[key]
    if isinstance(title, tuple):
        page.text(tx, ty, title[0], size=FS_TITLE, color=BLACK)
        page.text(*TITLE_C2, title[1], size=FS_TITLE, color=BLACK)
    else:
        page.text(tx, ty, title, size=FS_TITLE, color=BLACK)
    lx, ly = LETTER_XY[key]
    page.text(lx + LETTER_X_ADJ.get(key, 0), ly, key, size=FS_LET, weight='bold',
              color=BLACK)


def _scatter(ax, x, y, color, d, alpha, marker='o', zorder=2, **kw):
    ax.scatter(x, y, s=d ** 2, marker=marker, c=color, alpha=alpha, edgecolors=EDGE,
               linewidths=EDGE_W, zorder=zorder, **kw)


def _month(d):
    return str(d)[:7]


# ---------------------------------------------------------------------------
# Panel bodies
# ---------------------------------------------------------------------------
def _by_category(ax, pca, page, key, which, title, legend):
    df, ve = pca.pc[which], pca.var[which]
    for cat in CATEGORY_ORDER:
        m = df['Sample category'] == cat
        _scatter(ax, df.loc[m, 'PC1'], df.loc[m, 'PC2'], CATEGORY_COLORS[cat], D_CAT, A_CAT)
    if legend:
        L = CAT_LEG
        for i, cat in enumerate(CATEGORY_ORDER):
            c, r = divmod(i, 2)
            mx, tx = L['cols'][c]
            _marker(page, mx, L['rows'][r], L['d'], CATEGORY_COLORS[cat], A_CAT)
            page.text(tx, L['base'][r], CATEGORY_SHORT[cat], size=FS_LEG, color=BLACK)
    _finish(ax, page, key, ve, title)


def _time_groups(pca):
    months = sorted({_month(d) for d in pca.acq_dates})
    cmap = plt.get_cmap('viridis', max(len(months), 1))
    return months, {m: cmap(i) for i, m in enumerate(months)}


def _by_time(ax, pca, page, key, which, title, legend):
    df, ve = pca.pc[which], pca.var[which]
    months, colors = _time_groups(pca)
    mon = df['__acq'].map(lambda d: _month(d) if isinstance(d, str) else None)
    for m_ in months:
        m = mon == m_
        _scatter(ax, df.loc[m, 'PC1'], df.loc[m, 'PC2'], [colors[m_]], D_TIME, A_TIME)
    if legend:
        L = TIME_LEG
        for i, m_ in enumerate(months[:4]):
            c, r = divmod(i, 2)
            mx, tx = L['cols'][c]
            _marker(page, mx, L['rows'][r], L['d'], colors[m_], A_TIME)
            page.text(tx, L['base'][r], f'{m_} (n={int((mon == m_).sum())})', size=FS_LEG,
                      color=BLACK)
    _finish(ax, page, key, ve, title)


def _by_plate(ax, pca, page, key, which, title, legend):
    df, ve = pca.pc[which], pca.var[which]
    for b in BATCH_ORDER:
        for p in pca.plates:
            m = (df[pca.plate_col].astype(str) == p) & (df['__combat_batch'] == b)
            if m.any():
                _scatter(ax, df.loc[m, 'PC1'], df.loc[m, 'PC2'], [pca.plate_colors[p]],
                         D_PLATE, A_PLATE, marker=BATCH_MARKERS[b])
    if legend:
        L = BATCH_LEG
        page.text(*L['title'], 'ComBat batch', size=FS_LEG, color=BLACK)
        for i, b in enumerate(BATCH_ORDER):
            # the .ai batch symbols: 3.76 pt wide, solid #444444, no outline
            _marker(page, L['x'], L['rows'][i], L['size'], '#444444', 1.0, marker=BATCH_MARKERS[b],
                    edge=False)
            page.text(L['tx'], L['base'][i], b, size=FS_LEG, color=BLACK)
        P = PLATE_LEG
        page.text(*P['title'], 'Plate', size=FS_LEG, color=BLACK)
        for i, p in enumerate(pca.plates):
            c, r = divmod(i, 4)
            if c >= len(P['cols']):
                break
            mx, tx = P['cols'][c]
            _marker(page, mx, P['rows'][r], P['d'], pca.plate_colors[p], 1.0)   # opaque in the .ai
            page.text(tx, P['base'][r], plate_label(p), size=FS_LEG, color=BLACK)
    _finish(ax, page, key, ve, title)


def _by_protein(ax, pca, page, key, gene):
    col_i = 'GHI'.index(key)
    df, ve = pca.pc['corrected'], pca.var['corrected']
    col = pca.gene_to_col.get(gene)
    v = pca.expression[col].reindex(df.index)
    ok = v.notna()
    _scatter(ax, df.loc[~ok, 'PC1'], df.loc[~ok, 'PC2'], C_NA, D_NA, A_NA, zorder=1)
    ax.scatter(df.loc[ok, 'PC1'], df.loc[ok, 'PC2'], c=v[ok].values, cmap='viridis',
               s=D_PROT ** 2, alpha=A_PROT, edgecolors=EDGE, linewidths=EDGE_W, zorder=2)
    sc = ax.collections[-1]
    cax = page.axes(*CBAR[col_i])
    cb = page.fig.colorbar(sc, cax=cax)
    cb.outline.set_linewidth(SPINE_LW)
    cb.outline.set_edgecolor(BLACK)
    cax.tick_params(length=TICK_LEN, width=SPINE_LW, color=BLACK, labelsize=FS_TICK,
                    labelcolor=BLACK, pad=1.25)
    vmin, vmax = sc.get_clim()
    cb.set_ticks(_fixed_ticks(vmin, vmax))
    from matplotlib.transforms import ScaledTranslation
    off = ScaledTranslation(0, CB_TICK_DY / 72, page.fig.dpi_scale_trans)
    for t in cax.get_yticklabels():
        t.set_transform(t.get_transform() + off)
    page.text(CB_LAB_X[col_i], CB_LAB_CY[col_i], f'{gene} (log10)', size=FS_TICK, ha='center',
              rotation=90, rotation_mode='anchor', color=BLACK)
    _finish(ax, page, key, ve, f'ComBat-corrected — {gene} (n={int(ok.sum())})')


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def panel_A(ax, pca, page):
    _by_category(ax, pca, page, 'A', 'uncorrected', 'Uncorrected — Sample category', True)


def panel_B(ax, pca, page):
    _by_time(ax, pca, page, 'B', 'uncorrected', 'Uncorrected — Acquisition time', True)


def panel_C(ax, pca, page):
    _by_plate(ax, pca, page, 'C', 'uncorrected',
              ('Uncorrected — Plate (colour) / ', 'ComBat batch (symbol)'), True)


def panel_D(ax, pca, page):
    _by_category(ax, pca, page, 'D', 'corrected', 'ComBat-corrected — Sample category',
                 False)


def panel_E(ax, pca, page):
    _by_time(ax, pca, page, 'E', 'corrected', 'ComBat-corrected — Acquisition time', False)


def panel_F(ax, pca, page):
    _by_plate(ax, pca, page, 'F', 'corrected', 'ComBat-corrected — Plate / ComBat batch',
              False)


def panel_G(ax, pca, page):
    _by_protein(ax, pca, page, 'G', 'CRP')


def panel_H(ax, pca, page):
    _by_protein(ax, pca, page, 'H', 'FGG')


def panel_I(ax, pca, page):
    _by_protein(ax, pca, page, 'I', 'CD96')


PANELS = dict(A=panel_A, B=panel_B, C=panel_C, D=panel_D, E=panel_E, F=panel_F,
              G=panel_G, H=panel_H, I=panel_I)


def load():
    from utils.paper_utils import load_discovery_data
    from utils import nbutils
    prot_df, meta_df, gene_dict = load_discovery_data()
    # analysis set only: the four diagnostic categories (n=1,022 of 1,061 measured);
    # high-risk / excluded / surveillance runs are never analysed and are left out here
    keep = meta_df['Sample category'].isin(CATEGORY_ORDER)
    prot_df, meta_df = prot_df.loc[keep], meta_df.loc[keep]
    return nbutils.figS1_pca(prot_df, meta_df, gene_dict, config.DISCOVERY_PROT_UNCORRECTED,
                             verbose=False)


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    for key, fn in PANELS.items():
        fn(page.axes(*RECT[key]), data, page)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S01')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
