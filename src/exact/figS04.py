"""Supplementary Figure S4, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/supplement/Supplementary_Figure_S04.ai` (artboard = page 0,
534 x 781 pt). Axes rectangles, ticks, tick-label positions, fonts, marker sizes and
outlines, opacities, line widths/dashes, legends and panel letters were measured from the
.ai with `utils.aispec`. Only data-derived content changes (points, boxes, curves, network
layout, gene labels, n / q / r values).

  A  volcano, epithelial benign vs malignant
  B  volcano, non-epithelial benign vs malignant
  C  fold-change comparison of the two contrasts
  D  CD276 across the four biological subgroups
  E  co-expression network of the metadata-significant proteins, coloured by dominant
     metadata parameter, Louvain modules shaded and labelled with the cached enrichment
  F  malignancy significance, crude vs covariate-adjusted
  G  malignancy vs largest covariate partial eta-squared (+ swarm by dominant covariate)
  H  LUM vs BMI      I  CPN2 vs BMI      J  VCAM1 vs age   (bootstrap LOWESS bands)

Data: as `src/figS04_covariate_structure.py` (discovery tables, VolcanoPlotter,
nbutils.metadata_significance / coexpression_graph, config.DISCOVERY_CACHES/figure3_confounding.tsv,
the module enrichment cached under a name keyed to the module membership
(panels_suppl.module_cache_path; STRING is queried once for a new module set)).
Restricted to the four diagnostic categories (n=1,022).

Panel E: the spring layout of the current data is rotated/reflected/scaled onto the .ai
layout by a Procrustes fit of the module centroids, so the hand-placed module labels of the
.ai stay next to their modules.

Writes config.MANUSCRIPT/figures_updated/Supplementary_Figure_S04.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS04.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

from utils import exactfig as xf  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S04.ai'
AI_PAGE = 0
W, H = 533.858, 781.484

BLACK = '#000000'
EDGE_C, EDGE_W = '#231f20', 0.25          # dot outline added in Illustrator
GREY = '#808080'
ANN_C = '#444444'
MINUS = '−'
SPINE_LW, TICK_W, TICK_LEN, TICK_LEN_HJ = 0.8, 0.8, 2.0, 1.6
FS_TICK, FS_LAB, FS_LET, FS_GENE = 7.0, 9.0, 9.0, 7.0

SIG_COL = {'q < 0.01': '#d55e00', 'q < 0.05': '#e69f00', 'n.s.': '#cccccc'}
BIO_ORDER = ['Epithelial benign', 'Epithelial malignant',
             'Non-epithelial benign', 'Non-epithelial malignant']
BIO_COL = {'Epithelial benign': '#009e73', 'Epithelial malignant': '#d55e00',
           'Non-epithelial benign': '#56b4e9', 'Non-epithelial malignant': '#e69f00'}
BIO_BOX = {'Epithelial benign': '#148a6a', 'Epithelial malignant': '#ba611b',   # seaborn-
           'Non-epithelial benign': '#68afd7', 'Non-epithelial malignant': '#c9941d'}  # desat.
COV_COL = {'Age': '#0072b2', 'BMI': '#d55e00', 'Race': '#009e73', 'Menopause': '#cc79a7'}
PARAM_COL = {'Sample category': '#0072b2', 'Race': '#d55e00', 'Menopausal status': '#009e73',
             'Patient age': '#cc79a7', 'Body mass index': '#e69f00'}
PARAM_LABEL = {'Sample category': 'Diagnosis', 'Race': 'Race',
               'Menopausal status': 'Menopause', 'Patient age': 'Age', 'Body mass index': 'BMI'}
MODULE_PAL = ['#0072b2', '#e69f00', '#009e73', '#cc79a7', '#56b4e9', '#d55e00', '#000000',
              '#999999']
MAL_C, BEN_C = '#d55e00', '#009e73'
# panel C (co-author request: distinct colours, not two near-identical oranges that also
# clash with the q-value colours of A/B): sky blue / reddish purple / vermillion
FC_C_COL = {'epi': '#56b4e9', 'ne': '#cc79a7', 'both': '#d55e00'}

CAT_COVARIATES = ['Sample category', 'Race', 'Menopausal status']
CONT_COVARIATES = ['Patient age', 'Body mass index']
LOWESS_PANELS = [('LUM', 'Body mass index', 'BMI', 'H', 0),
                 ('CPN2', 'Body mass index', 'BMI', 'I', 1),
                 ('VCAM1', 'Patient age', 'Age', 'J', 2)]

# Spine boxes
RECT = {
    'A': (25.23, 15.42, 167.36, 143.47), 'B': (182.72, 15.42, 324.85, 143.47),
    'C': (25.23, 172.24, 167.36, 300.30), 'D': (182.72, 172.24, 324.85, 300.30),
    'F': (25.22, 335.66, 159.68, 470.12), 'G': (183.12, 335.69, 317.58, 470.15),
    'G2': (320.90, 335.69, 386.19, 470.15),
    'H': (418.39, 212.14, 531.90, 285.78), 'I': (418.39, 306.26, 531.90, 379.90),
    'J': (418.39, 400.38, 531.90, 474.01),
    'E': (330.0, 0.0, 534.0, 200.0),          # network canvas (no axes drawn)
}
# Axis limits / ticks of the .ai (kept unless new data fall outside)
LIM = {
    'A': ((-0.6008, 0.4219), (-0.631, 13.262)),
    'B': ((-0.6933, 0.6123), (-0.263, 5.521)),
    'C': ((-0.767, 0.767), (-0.767, 0.767)),
    'D': ((-0.5, 3.5), (3.565, 4.508)),
    'H': ((18.159, 53.70), (5.2502, 5.9855)),
    'I': ((18.159, 53.70), (4.8101, 5.7440)),
    'J': ((19.156, 81.748), (4.518, 5.0903)),
}
TICKS = {
    'A': (np.arange(-0.6, 0.41, 0.2), np.arange(0, 13, 2)),
    'B': (np.arange(-0.6, 0.61, 0.2), np.arange(0, 6, 1)),
    'C': (np.arange(-0.6, 0.61, 0.2), np.arange(-0.6, 0.61, 0.2)),
    'H': (np.arange(20, 51, 5), np.arange(5.3, 5.91, 0.1)),
    'I': (np.arange(20, 51, 5), np.arange(5.0, 5.61, 0.2)),
    'J': (np.arange(20, 81, 10), np.arange(4.6, 5.01, 0.1)),
}
# Tick-label placement: x-label baseline (page y), y-label right edge (page x) for
# positive / negative labels, and y-label baseline offset below the tick
TL = {
    'A': dict(xb=151.7, yr=22.2, yrn=22.2, ydy=2.45, mdx=0.96),
    'B': dict(xb=151.7, yr=179.0, yrn=179.0, ydy=2.45, mdx=0.96),
    'C': dict(xb=309.0, yr=21.1, yrn=22.5, ydy=1.72, xdx=-0.4, mdx=0.7),
    'D': dict(xb=None, yr=179.6, yrn=179.6, ydy=1.66),
    'F': dict(xb=478.9, yr=21.5, yrn=21.5, ydy=2.70),
    'G': dict(xb=478.9, yr=179.3, yrn=179.3, ydy=1.65, xdx=2.27),
    'H': dict(xb=292.9, yr=415.4, yrn=415.4, ydy=2.30),
    'I': dict(xb=387.0, yr=415.4, yrn=415.4, ydy=2.37),
    'J': dict(xb=481.2, yr=415.4, yrn=415.4, ydy=2.34),
}
LETTER_XY = {'A': (3.5, 7.9), 'B': (171.0, 7.9), 'C': (3.5, 164.7), 'D': (169.0, 165.7),
             'E': (341.6, 7.9), 'F': (7.0, 332.9), 'G': (166.3, 332.9),
             'H': (406.8, 210.5), 'I': (406.8, 304.6), 'J': (406.8, 398.7)}

# Volcano legend (A, B): marker centre x, text x, baselines; marker diameter
VOL_LEG = {'A': (119.40, 122.4, (20.6, 27.2, 33.8)), 'B': (268.33, 271.3, (21.5, 28.2, 34.8))}
VOL_LEG_D = 1.31
VOL_D, VOL_A = 1.6, 0.6
FC_NS_D, FC_SIG_D, FC_BOTH_D = 1.89, 2.11, 2.3
D_STRIP_D, D_STRIP_A, D_BOX_A = 1.67, 0.4, 0.7
F_D, F_A = 2.3, 0.6
G_D, G_A, G_STRIP_D, G_STRIP_A = 2.5, 0.6, 1.61, 0.65
NODE_SCALE = 0.537                         # node diameter = NODE_SCALE * sqrt(6 + 4 deg)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load():
    from utils.paper_utils import load_discovery_data, VolcanoPlotter, CATEGORY_ORDER
    from utils import nbutils
    from utils.panels_suppl import boot_lowess_ci, module_cache_path

    prot_df, meta_df, gene_dict = load_discovery_data()
    # analysis set only (n=1,022): high-risk / excluded / surveillance runs never enter
    keep = meta_df['Sample category'].isin(CATEGORY_ORDER)
    prot_df, meta_df = prot_df.loc[keep], meta_df.loc[keep].copy()
    X = prot_df.apply(pd.to_numeric, errors='coerce')
    nbutils.assign_bio_groups(meta_df)
    vp_epi = VolcanoPlotter(prot_df, meta_df, category_col='bio_group', gene_dict=gene_dict)
    res_epi = vp_epi.run('Epithelial benign', 'Epithelial malignant')
    vp_ne = VolcanoPlotter(prot_df, meta_df, category_col='bio_group', gene_dict=gene_dict)
    res_ne = vp_ne.run('Non-epithelial benign', 'Non-epithelial malignant')

    # D
    pg = nbutils.find_col(X, gene_dict, 'CD276')
    idx = prot_df.index.intersection(meta_df.index)
    box = pd.DataFrame({'value': X.loc[idx, pg], 'group': meta_df.loc[idx, 'bio_group']}).dropna()
    box = box[box['group'].isin(BIO_ORDER)]
    q_epi = res_epi.set_index('Protein').loc[pg, 'qValue']
    q_ne = res_ne.set_index('Protein').loc[pg, 'qValue']

    # E
    qmap = nbutils.metadata_significance(X, meta_df, CAT_COVARIATES, CONT_COVARIATES)
    expr, dom = nbutils.significant_gene_matrix(X, gene_dict, qmap, q=0.01)
    G, comms, pos = nbutils.coexpression_graph(expr, corr_thresh=0.55, resolution=0.3,
                                               min_community=10, seed=42)
    terms = nbutils.module_enrichment(comms, module_cache_path(comms))

    # F, G
    conf = pd.read_csv(config.DISCOVERY_CACHES / 'figure3_confounding.tsv', sep='\t')

    # H-J
    malignancy = meta_df['pooled_category'].map(
        lambda x: 'malignant' if x == 'Malignant'
        else ('benign' if x == 'Benign adnexal mass' else None))
    races = {'White': 'White', 'Black or African American': 'Black'}
    lowess = {}
    for gene, cov_col, xlabel, letter, seed in LOWESS_PANELS:
        col = nbutils.find_col(X, gene_dict, gene)
        d = pd.DataFrame({'x': pd.to_numeric(meta_df[cov_col], errors='coerce'),
                          'y': X[col], 'race': meta_df['Race'], 'mal': malignancy}).dropna()
        d = d[d['race'].isin(races)]
        d['race'] = d['race'].map(races)
        curves = []
        for rc, ml in (('White', 'benign'), ('White', 'malignant'),
                       ('Black', 'benign'), ('Black', 'malignant')):
            sub = d[(d['race'] == rc) & (d['mal'] == ml)]
            if len(sub) < 8:
                continue
            xv, yv = sub['x'].to_numpy(), sub['y'].to_numpy()
            grid = np.linspace(np.percentile(xv, 5), np.percentile(xv, 95), 200)
            cen, lo, hi = boot_lowess_ci(xv, yv, grid, frac=0.75, nboot=300, seed=seed)
            curves.append(dict(race=rc, mal=ml, n=len(sub), grid=grid, cen=cen, lo=lo, hi=hi))
        lowess[letter] = dict(gene=gene, xlabel=xlabel, curves=curves)

    return dict(res_epi=res_epi, res_ne=res_ne, box=box, q_epi=q_epi, q_ne=q_ne,
                G=G, comms=comms, pos=pos, dom=dom, qmap=list(qmap), terms=terms,
                conf=conf, lowess=lowess)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _style(ax, tick_len=TICK_LEN):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
    ax.tick_params(axis='both', which='major', length=tick_len, width=TICK_W, color=BLACK,
                   direction='out', labelleft=False, labelbottom=False)
    ax.patch.set_alpha(0)


def _widen(lo, hi, dmin, dmax, frac=0.05):
    """Keep the .ai limits unless the data fall outside them."""
    if dmin < lo or dmax > hi:
        span = max(dmax, hi) - min(dmin, lo)
        if dmin < lo:
            lo = dmin - frac * span
        if dmax > hi:
            hi = dmax + frac * span
    return lo, hi


def _ext_ticks(ticks, lo, hi):
    """The .ai's tick list, extended with the same step to cover (lo, hi)."""
    t = np.asarray(ticks, float)
    step = t[1] - t[0]
    a = t[0] - step * np.floor((t[0] - lo) / step + 1e-9)
    b = t[-1] + step * np.floor((hi - t[-1]) / step + 1e-9)
    out = np.arange(a, b + step / 2, step)
    return np.round(out[(out >= lo - 1e-9) & (out <= hi + 1e-9)], 6)


def _fmt(v, nd):
    s = f'{abs(v):.{nd}f}'
    return (MINUS + s) if v < -1e-12 else s


def _xpage(key, x, lims):
    x0, _, x1, _ = RECT[key]
    lo, hi = lims
    return x0 + (x - lo) / (hi - lo) * (x1 - x0)


def _ypage(key, y, lims):
    _, y0, _, y1 = RECT[key]
    lo, hi = lims
    return y1 - (y - lo) / (hi - lo) * (y1 - y0)


def _tick_labels(page, key, xt, yt, xlim, ylim, xnd, ynd):
    tl = TL[key]
    if tl['xb'] is not None:
        for v in xt:
            dx = tl.get('xdx', 0.0) + (tl.get('mdx', 0.0) if v < -1e-12 else 0.0)
            page.text(_xpage(key, v, xlim) + dx, tl['xb'], _fmt(v, xnd), size=FS_TICK,
                      ha='center', color=BLACK)
    for v in yt:
        right = tl['yrn'] if v < -1e-12 else tl['yr']
        page.text(right, _ypage(key, v, ylim) + tl['ydy'], _fmt(v, ynd), size=FS_TICK,
                  ha='right', color=BLACK)


def _letter(page, k):
    page.text(*LETTER_XY[k], k, size=FS_LET, weight='bold', color=BLACK)


def _vlabel(page, x, y, s, size=FS_LAB, **kw):
    """Rotated (bottom-to-top) text with its baseline origin at (x, y)."""
    page.text(x, y, s, size=size, rotation=90, rotation_mode='anchor', color=BLACK, **kw)


def _dot(ax, x, y, d, color, alpha, **kw):
    return ax.scatter(x, y, s=d ** 2, facecolor=color, edgecolor=EDGE_C, linewidths=EDGE_W,
                      alpha=alpha, **kw)


def _page_dot(page, x, y, d, color, alpha=1.0):
    page.fig.add_artist(Line2D([x / page.w], [1 - y / page.h], transform=page.fig.transFigure,
                               ls='none', marker='o', markersize=d, markerfacecolor=color,
                               markeredgecolor=EDGE_C, markeredgewidth=EDGE_W, alpha=alpha))


def _page_line(page, x0, x1, y, color, lw, ls='-'):
    page.fig.add_artist(Line2D([x0 / page.w, x1 / page.w], [1 - y / page.h] * 2,
                               transform=page.fig.transFigure, color=color, lw=lw, ls=ls,
                               solid_capstyle='butt', dash_capstyle='butt'))


# page areas the gene labels must keep clear of (the legends drawn in page coordinates)
LABEL_AVOID = {'A': [(117.5, 12.5, 176.0, 36.5)], 'B': [(266.5, 13.5, 318.0, 37.5)],
               'C': [(26.0, 166.5, 92.0, 199.0)], 'G': [(217.0, 326.0, 272.0, 366.5)]}


def _text_w(s, italic):
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(family='Arial', style='italic' if italic else 'normal')
    return TextPath((0, 0), s, size=FS_GENE, prop=fp).get_extents().width + 0.6


def _place_labels(page, key, px, py, genes, italic=True, first=('left', 'right')):
    """Greedy label placement in page points.

    Each label goes to the first free spot of a ring of candidates around its point (left
    of it first, as the .ai's labels are), never over another label, a legend or outside
    the spine box. No leader lines, as in the .ai.
    """
    x0, y0, x1, y1 = RECT[key]
    placed = [tuple(b) for b in LABEL_AVOID.get(key, [])]
    pts = list(zip(px, py))
    asc, desc = 5.1, 1.5                       # 7-pt Arial cap height / descender

    def free(b):
        if b[0] < x0 + 0.5 or b[2] > x1 or b[1] < y0 - 3 or b[3] > y1 - 0.5:
            return False
        for q in placed:
            if b[0] < q[2] + 0.4 and b[2] > q[0] - 0.4 and b[1] < q[3] + 0.3 and b[3] > q[1] - 0.3:
                return False
        for (qx, qy) in pts:                    # never cover a labelled point
            if b[0] - 0.8 < qx < b[2] + 0.8 and b[1] - 0.8 < qy < b[3] + 0.8:
                return False
        return True

    for (x, y), g in zip(pts, genes):
        w = _text_w(g, italic)
        cands = []
        for ring in range(0, 7):
            d = 1.6 + 2.6 * ring
            base = {'left': (x - d - w, y + 2.0), 'right': (x + d, y + 2.0),
                    'aboveleft': (x - w + 0.5 - 0.6 * ring, y - d - 0.3),
                    'aboveright': (x - 0.5 + 0.6 * ring, y - d - 0.3),
                    'belowleft': (x - w + 0.5, y + d + asc), 'belowright': (x - 0.5, y + d + asc)}
            order = list(first) + [k for k in ('aboveleft', 'aboveright', 'left', 'right',
                                               'belowleft', 'belowright') if k not in first]
            cands += [base[k] for k in order]
        for (tx, tb) in cands:
            b = (tx, tb - asc, tx + w, tb + desc)
            if free(b):
                break
        else:
            tx, tb = cands[0]
            b = (tx, tb - asc, tx + w, tb + desc)
        placed.append(b)
        page.text(tx, tb, g, size=FS_GENE, style='italic' if italic else 'normal',
                  color=BLACK, zorder=5)


def _gene_labels(ax, page, key, xs, ys, genes, xlim, ylim, italic=True):
    px = [_xpage(key, v, xlim) for v in xs]
    py = [_ypage(key, v, ylim) for v in ys]
    _place_labels(page, key, px, py, list(genes), italic)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def _volcano(ax, page, key, res, title, ylab_x):
    df = res.copy()
    df['nlp'] = -np.log10(df['pValue'].clip(lower=1e-300))
    _style(ax)
    for sig in ('q < 0.01', 'q < 0.05', 'n.s.'):
        m = df['Significance'] == sig
        _dot(ax, df.loc[m, 'FoldChange'], df.loc[m, 'nlp'], VOL_D, SIG_COL[sig], VOL_A,
             zorder=2)
    ax.axhline(-np.log10(0.05), ls='--', lw=0.5, color=GREY, alpha=0.5, zorder=1)
    ax.axvline(0, ls='-', lw=0.4, color=GREY, alpha=0.4, zorder=1)
    (xl, xh), (yl, yh) = LIM[key]
    xlim = _widen(xl, xh, df['FoldChange'].min(), df['FoldChange'].max())
    ylim = _widen(yl, yh, df['nlp'].min(), df['nlp'].max())
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    xt = _ext_ticks(TICKS[key][0], *xlim)
    yt = _ext_ticks(TICKS[key][1], *ylim)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    _tick_labels(page, key, xt, yt, xlim, ylim, 1, 0)

    top = df.nsmallest(8, 'pValue')
    _gene_labels(ax, page, key, top['FoldChange'], top['nlp'], top['Gene'], xlim, ylim)

    mx, tx, bases = VOL_LEG[key]
    for (sig, col), yb in zip(SIG_COL.items(), bases):
        n = int((df['Significance'] == sig).sum())
        _page_dot(page, mx, yb - 1.83, VOL_LEG_D, col, VOL_A)
        page.text(tx, yb, f'{sig} (n={n})', size=FS_TICK, color=BLACK)
    x0, _, x1, _ = RECT[key]
    page.text({'A': 74.7, 'B': 226.7}[key], 11.4, title, size=FS_LAB, color=BLACK)
    page.text({'A': 68.8, 'B': 223.4}[key], {'A': 159.1, 'B': 159.4}[key],
              'log10 fold-change', size=FS_LAB, color=BLACK)
    _vlabel(page, ylab_x, 108.0, '-log10 p-value')
    _letter(page, key)


def panel_A(ax, data, page):
    _volcano(ax, page, 'A', data['res_epi'], 'Epithelial (B vs M)', 8.7)


def panel_B(ax, data, page):
    _volcano(ax, page, 'B', data['res_ne'], 'Non-epithelial (B vs M)', 172.1)


def panel_C(ax, data, page):
    from scipy import stats
    r1 = data['res_epi'].set_index('Protein')
    r2 = data['res_ne'].set_index('Protein')
    common = r1.index.intersection(r2.index)
    df = pd.DataFrame({'FC1': r1.loc[common, 'FoldChange'], 'FC2': r2.loc[common, 'FoldChange'],
                       'Gene': r1.loc[common, 'Gene'], 'q1': r1.loc[common, 'qValue'],
                       'q2': r2.loc[common, 'qValue']})
    s1, s2 = df['q1'] < 0.05, df['q2'] < 0.05
    both, epi, ne = s1 & s2, s1 & ~s2, s2 & ~s1
    ns = ~s1 & ~s2
    _style(ax)
    _dot(ax, df.loc[ns, 'FC1'], df.loc[ns, 'FC2'], FC_NS_D, '#cccccc', 0.5, zorder=2)
    _dot(ax, df.loc[epi, 'FC1'], df.loc[epi, 'FC2'], FC_SIG_D, FC_C_COL['epi'], 0.7, zorder=3)
    if ne.any():
        _dot(ax, df.loc[ne, 'FC1'], df.loc[ne, 'FC2'], FC_BOTH_D, FC_C_COL['ne'], 0.9,
             zorder=4)
    if both.any():
        _dot(ax, df.loc[both, 'FC1'], df.loc[both, 'FC2'], FC_BOTH_D, FC_C_COL['both'], 0.9,
             zorder=5)
    lim = max(df['FC1'].abs().max(), df['FC2'].abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], '--', color=BLACK, lw=0.5, alpha=0.4, zorder=1)
    ax.axhline(0, ls='--', lw=0.5, color=GREY, alpha=0.3, zorder=1)
    ax.axvline(0, ls='--', lw=0.5, color=GREY, alpha=0.3, zorder=1)
    (lo, hi), _ = LIM['C']
    lo, hi = _widen(lo, hi, -lim * 1.1, lim * 1.1, frac=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    xt = _ext_ticks(TICKS['C'][0], lo, hi)
    ax.set_xticks(xt)
    ax.set_yticks(xt)
    _tick_labels(page, 'C', xt, xt, (lo, hi), (lo, hi), 1, 1)

    df['m'] = df[['FC1', 'FC2']].abs().max(axis=1)
    top = df.nlargest(10, 'm')
    _gene_labels(ax, page, 'C', top['FC1'], top['FC2'], top['Gene'], (lo, hi), (lo, hi))

    r, _ = stats.pearsonr(df['FC1'], df['FC2'])
    page.text(32.8, 175.0, f'r = {r:.2f};  q < 0.05 in:', size=FS_TICK, color=BLACK)
    entries = [('n.s.', '#cccccc', FC_NS_D, 0.5, ns.sum()),
               ('Epi. only', FC_C_COL['epi'], FC_SIG_D, 0.7, epi.sum()),
               ('Non-epi. only', FC_C_COL['ne'], FC_BOTH_D, 0.9, ne.sum()),
               ('Both', FC_C_COL['both'], FC_BOTH_D, 0.9, both.sum())]
    yb = 182.2
    for lab, col, d, a, n in entries:
        if not n:
            continue
        _page_dot(page, 28.78, yb - 1.1, d, col, a)
        page.text(32.8, yb, f'{lab} ({n})', size=FS_TICK, color=BLACK)
        yb += 7.2
    page.text(29.0, 316.5, 'Fold change (Epithelial (B vs M))', size=FS_LAB, color=BLACK)
    _vlabel(page, 8.7, 315.5, 'Fold change (Non-epithelial (B vs M))')
    _letter(page, 'C')


def panel_D(ax, data, page):
    d = data['box']
    _style(ax)
    rng = np.random.default_rng(4)
    vals = [d.loc[d['group'] == g, 'value'].to_numpy() for g in BIO_ORDER]
    for i, (g, v) in enumerate(zip(BIO_ORDER, vals)):
        _dot(ax, i + rng.uniform(-0.2, 0.2, len(v)), v, D_STRIP_D, BIO_COL[g], D_STRIP_A,
             zorder=1)
    edge = to_rgba('#2f2f2f', D_BOX_A)
    bp = ax.boxplot(vals, positions=range(4), widths=0.55, whis=1.5, patch_artist=True,
                    showfliers=False, manage_ticks=False, zorder=2,
                    boxprops=dict(linewidth=0.8, edgecolor=edge),
                    whiskerprops=dict(color='#2f2f2f', linewidth=0.8),
                    capprops=dict(color='#2f2f2f', linewidth=0.8),
                    medianprops=dict(color='#2f2f2f', linewidth=0.8))
    for b, g in zip(bp['boxes'], BIO_ORDER):
        b.set_facecolor(to_rgba(BIO_BOX[g], D_BOX_A))
    for c in bp['caps']:
        m = np.mean(c.get_xdata())
        c.set_xdata([m - 0.1375, m + 0.1375])
    (xl, xh), (yl, yh) = LIM['D']
    allv = np.concatenate(vals)
    ylim = _widen(yl, yh, allv.min(), allv.max())
    ax.set_xlim(xl, xh)
    ax.set_ylim(*ylim)
    yt = _ext_ticks(np.arange(3.6, 4.41, 0.2), *ylim)
    ax.set_xticks(range(4))
    ax.set_yticks(yt)
    _tick_labels(page, 'D', [], yt, (xl, xh), ylim, 1, 1)
    for (l1, x1), (l2, x2) in [(('Epithelial', 186.3), ('Benign', 189.6)),
                               (('Epithelial', 222.1), ('Malignant', 221.1)),
                               (('Non-Epi', 258.9), ('Benign', 260.7)),
                               (('Non-Epi', 294.4), ('Malignant', 291.9))]:
        page.text(x1, 307.5, l1, size=FS_TICK, color=BLACK)
        page.text(x2, 315.9, l2, size=FS_TICK, color=BLACK)
    page.text(185.6, 177.2, f"Epi q={data['q_epi']:.1e}", size=FS_TICK, color=BLACK)
    page.text(185.6, 184.8, f"Non-epi q={data['q_ne']:.1e}", size=FS_TICK, color=BLACK)
    page.text(245.6, 173.8, 'CD276', size=FS_LAB, color=BLACK)
    _vlabel(page, 167.9, 265.0, 'log10 intensity')
    _letter(page, 'D')


# --- E: network ------------------------------------------------------------
# Module hull centroids in the .ai (vertex means), used to orient the new layout
E_CENTROID = {0: (452.89, 122.66), 1: (407.49, 50.33), 2: (466.18, 77.72), 3: (487.44, 165.67)}
# Label boxes (stroke rectangle) and text origins of the .ai, per module index
E_LABEL = {0: ((367.12, 178.78, 441.20, 190.37), [(368.8, 187.2)]),
           1: ((411.73, 11.46, 481.07, 23.02), [(413.4, 19.8)]),
           2: ((456.91, 38.50, 529.67, 61.16), [(458.6, 47.5), (458.6, 58.3)]),
           3: ((452.28, 181.14, 532.21, 193.20), [(454.0, 190.0)])}
E_LEG_X, E_LEG_Y0, E_LEG_DY, E_LEG_D, E_LEG_TX, E_LEG_TY0 = 331.31, 200.99, 12.40, 8.72, 341.8, 203.4
E_NODE_BOX = (352.07, 15.58, 524.11, 187.17)   # extent of the .ai's nodes
E_SMALL = 15                                # modules this small get a leader line
# display names for long enrichment terms (the term itself is unchanged in the cache)
E_TERM_SHORT = {'Dengue 2 interactions with complement and coagulation cascades':
                'Complement and coagulation'}


def _procrustes(src, dst, w):
    """Similarity transform (rotation/reflection, scale, shift) mapping src onto dst."""
    w = np.asarray(w, float) / np.sum(w)
    ms, md = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    A, B = src - ms, dst - md
    U, S, Vt = np.linalg.svd((B * w[:, None]).T @ A)
    R = U @ Vt
    s = S.sum() / (w * (A ** 2).sum(1)).sum()
    return lambda P: (s * (np.asarray(P) - ms) @ R.T) + md


def _wrap(s, width_pt):
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(family='Arial')
    if TextPath((0, 0), s, size=FS_LAB, prop=fp).get_extents().width <= width_pt:
        return [s]
    words = s.split(' ')
    for k in range(len(words) - 1, 0, -1):
        a = ' '.join(words[:k])
        if TextPath((0, 0), a, size=FS_LAB, prop=fp).get_extents().width <= width_pt:
            return [a + ' ', ' '.join(words[k:])]
    return [s]


def panel_E(ax, data, page):
    from scipy.spatial import ConvexHull
    G, comms, pos, dom = data['G'], data['comms'], data['pos'], data['dom']
    x0, y0, x1, y1 = RECT['E']
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis('off')

    nodes = list(G.nodes)
    P = np.array([pos[n] for n in nodes])
    k = [i for i in range(len(comms)) if i in E_CENTROID]
    src = np.array([np.mean([pos[n] for n in comms[i]], axis=0) for i in k])
    dst = np.array([E_CENTROID[i] for i in k])
    T = _procrustes(src, dst, [len(comms[i]) for i in k])
    Q = T(P)
    # keep the oriented layout inside the .ai's node area (uniform scale, centred)
    rad = NODE_SCALE * np.sqrt(6 + 4 * np.array([G.degree(n) for n in nodes])) / 2
    lo_, hi_ = (Q - rad[:, None]).min(0), (Q + rad[:, None]).max(0)
    bx0, by0, bx1, by1 = E_NODE_BOX
    sc = min(1.0, (bx1 - bx0) / (hi_[0] - lo_[0]), (by1 - by0) / (hi_[1] - lo_[1]))
    c_new, c_box = (lo_ + hi_) / 2, np.array([(bx0 + bx1) / 2, (by0 + by1) / 2])
    shift = np.clip(c_new, c_box - ((bx1 - bx0) - sc * (hi_[0] - lo_[0])) / 2 * np.array([1, 0])
                    - ((by1 - by0) - sc * (hi_[1] - lo_[1])) / 2 * np.array([0, 1]),
                    c_box + ((bx1 - bx0) - sc * (hi_[0] - lo_[0])) / 2 * np.array([1, 0])
                    + ((by1 - by0) - sc * (hi_[1] - lo_[1])) / 2 * np.array([0, 1]))
    Q = (Q - c_new) * sc + shift
    qpos = dict(zip(nodes, Q))

    for ci, com in enumerate(comms):
        pts = np.array([qpos[n] for n in com])
        mc = MODULE_PAL[ci % len(MODULE_PAL)]
        if len(pts) >= 3:
            try:
                h = ConvexHull(pts)
                # small modules get a stronger shade so they stay visible (the old open
                # rectangle around them read as a stray square on top of M3)
                ax.add_patch(Polygon(pts[h.vertices], closed=True, facecolor=mc,
                                     alpha=0.22 if len(com) < E_SMALL else 0.09,
                                     edgecolor='none', zorder=0))
            except Exception:
                pass

    w = np.array([G[u][v]['weight'] for u, v in G.edges])
    segs = [[qpos[u], qpos[v]] for u, v in G.edges]
    ax.add_collection(LineCollection(segs, linewidths=w / w.max() * 2.2, colors='#999999',
                                     alpha=0.13, zorder=1))
    deg = np.array([G.degree(n) for n in nodes])
    ax.scatter(Q[:, 0], Q[:, 1], s=NODE_SCALE ** 2 * (6 + 4 * deg),
               c=[PARAM_COL[dom[n]] for n in nodes], alpha=0.9, edgecolors=EDGE_C,
               linewidths=EDGE_W, zorder=2, clip_on=False)

    for ci in range(len(comms)):
        if ci not in E_LABEL:
            continue
        (bx0, by0, bx1, by1), origins = E_LABEL[ci]
        term = data['terms'].get(str(ci), '').split(': ')[-1]
        term = E_TERM_SHORT.get(term, term)[:26]
        lines = _wrap(f'M{ci}: {term}', bx1 - bx0 - 2.0)
        mc = MODULE_PAL[ci % len(MODULE_PAL)]
        ox, oy = origins[0]
        if len(lines) != len(origins):               # text changed: size the box to it
            by1 = by0 + 11.6 + 10.8 * (len(lines) - 1)
        page.fig.add_artist(Rectangle((bx0 / page.w, 1 - by1 / page.h), (bx1 - bx0) / page.w,
                                      (by1 - by0) / page.h, transform=page.fig.transFigure,
                                      facecolor=(1, 1, 1, 0.9), edgecolor=mc, lw=0.9,
                                      zorder=6))
        for j, s in enumerate(lines):
            page.text(ox, oy + 10.8 * j, s, size=FS_LAB, color=BLACK, zorder=7)
        if len(comms[ci]) < E_SMALL:
            # small module: thin leader from its label to the module (replaces the open
            # square that used to sit on top of it)
            cx, cy = np.mean([qpos[n] for n in comms[ci]], axis=0)
            lx = min(max(cx, bx0), bx1)
            ly = by0 if cy < by0 else by1
            ax.plot([lx, cx], [ly, cy], color=mc, lw=0.6, zorder=5, clip_on=False)

    for i, p in enumerate(data['qmap']):
        _page_dot(page, E_LEG_X, E_LEG_Y0 + E_LEG_DY * i, E_LEG_D, PARAM_COL[p])
        page.text(E_LEG_TX, E_LEG_TY0 + E_LEG_DY * i, PARAM_LABEL.get(p, p), size=FS_LAB,
                  color=BLACK)
    _letter(page, 'E')


# --- F, G ------------------------------------------------------------------
def panel_F(ax, data, page):
    conf = data['conf']
    _style(ax)
    x = -np.log10(conf['crude_p'].clip(1e-30))
    y = -np.log10(conf['adj_p_malignancy'].clip(1e-30))
    lost = (conf['adj_p_malignancy'] >= 0.05).to_numpy()
    _dot(ax, x[~lost], y[~lost], F_D, '#0072b2', F_A, zorder=2)
    _dot(ax, x[lost], y[lost], F_D, '#d55e00', F_A, zorder=2)
    mx = max(24.04, max(x.max(), y.max()) * 1.05)
    ax.plot([0, mx], [0, mx], '--', color=BLACK, lw=0.8, alpha=0.6, zorder=3)
    ax.axhline(-np.log10(0.05), color=GREY, ls=':', lw=0.8, zorder=1)
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    t = _ext_ticks(np.arange(0, 21, 5), 0, mx)
    ax.set_xticks(t)
    ax.set_yticks(t)
    _tick_labels(page, 'F', t, t, (0, mx), (0, mx), 0, 0)
    page.text(36.7, 487.8, '-log10 crude p (malignancy)', size=FS_LAB, color=BLACK)
    _vlabel(page, 8.7, 464.4, '-log10 adjusted p (malignancy)')
    _letter(page, 'F')


G2_XLIM = (-0.4403, 3.4397)
G2_BOX_W = 0.6595


def panel_G(ax, data, page):
    conf = data['conf']
    _style(ax)
    for name, col in COV_COL.items():
        sub = conf[conf['top_covariate'] == name]
        _dot(ax, sub['eta2_malignancy'], sub['top_cov_eta2'], G_D, col, G_A, zorder=2)
    lim = max(0.2763, max(conf['eta2_malignancy'].max(), conf['top_cov_eta2'].max()) * 1.05)
    ax.plot([0, lim], [0, lim], '--', color=BLACK, lw=0.8, alpha=0.6, zorder=3)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    t = _ext_ticks(np.arange(0, 0.251, 0.05), 0, lim)
    ax.set_xticks(t)
    ax.set_yticks(t)
    _tick_labels(page, 'G', t, t, (0, lim), (0, lim), 2, 2)

    dominated = conf[conf['top_cov_eta2'] > conf['eta2_malignancy']]
    top = dominated.nlargest(7, 'top_cov_eta2')
    # the builder labels upper-right of the point (2-pt offset), upright font
    _place_labels(page, 'G', [_xpage('G', v, (0, lim)) for v in top['eta2_malignancy']],
                  [_ypage('G', v, (0, lim)) for v in top['top_cov_eta2']],
                  list(top['gene']), italic=False, first=('aboveright', 'right'))

    page.text(218.9, 334.1, 'Dominant covariate', size=FS_TICK, color=BLACK)
    for i, (name, col) in enumerate(COV_COL.items()):
        _page_dot(page, 227.08, 339.65 + 7.643 * i, G_D, col, G_A)
        page.text(232.7, 340.9 + 7.633 * i, name, size=FS_TICK, color=BLACK)
    page.text(222.6, 487.8, 'Malignancy partial η²', size=FS_LAB, color=BLACK)
    _vlabel(page, 163.7, 456.2, 'Largest covariate partial η²')
    _letter(page, 'G')
    return lim


def panel_G2(ax, data, page, lim):
    """The swarm beside G: largest covariate eta-squared by dominant covariate."""
    conf = data['conf']
    order = [c for c in COV_COL if (conf['top_covariate'] == c).any()]
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_linewidth(SPINE_LW)
    ax.spines['bottom'].set_color(BLACK)
    ax.tick_params(axis='x', length=TICK_LEN, width=TICK_W, color=BLACK, labelbottom=False)
    ax.tick_params(axis='y', left=False, labelleft=False)
    ax.patch.set_alpha(0)
    rng = np.random.default_rng(3)
    vals = []
    for i, name in enumerate(order):
        v = conf.loc[conf['top_covariate'] == name, 'top_cov_eta2'].to_numpy()
        vals.append(v)
        _dot(ax, i + rng.uniform(-0.3, 0.3, len(v)), v, G_STRIP_D, COV_COL[name], G_STRIP_A,
             zorder=1)
    ax.boxplot(vals, positions=range(len(order)), widths=G2_BOX_W, whis=1.5,
               patch_artist=True, showfliers=False, showcaps=False, manage_ticks=False,
               zorder=2, boxprops=dict(facecolor='none', edgecolor=BLACK, linewidth=0.9),
               whiskerprops=dict(color=BLACK, linewidth=0.9),
               medianprops=dict(color=BLACK, linewidth=1.3))
    ax.set_xlim(*G2_XLIM)
    ax.set_ylim(0, lim)
    ax.set_xticks(range(len(order)))
    # category names rotated 30 deg, origins as in the .ai; n= rotated 90 deg, grey
    lab_xy = {'Age': (320.7, 483.6), 'BMI': (337.5, 483.6), 'Race': (352.1, 485.6),
              'Menopause': (352.2, 495.7)}
    x0, _, x1, _ = RECT['G2']
    for i, name in enumerate(order):
        cx = x0 + (i - G2_XLIM[0]) / (G2_XLIM[1] - G2_XLIM[0]) * (x1 - x0)
        if name in lab_xy and order == list(COV_COL)[:len(order)]:
            lx, ly = lab_xy[name]
        else:
            lx, ly = cx - 7.6, 483.6
        page.text(lx, ly, name, size=FS_TICK, rotation=30, rotation_mode='anchor', color=BLACK)
        page.text(cx - 0.1, 358.9, f'n={len(vals[i])}', size=FS_LAB, rotation=90,
                  rotation_mode='anchor', color=ANN_C)


# --- H-J ---------------------------------------------------------------------
LOW_LEG = {'H': ((465.94, 476.96), 213.18, 478.5),
           'I': ((472.11, 480.96), 356.66, 482.5),
           'J': ((423.34, 432.20), 401.42, 433.7)}
LOW_LEG_DY, LOW_TXT_DY = 6.565, 2.12
LOW_YLAB_Y = {'H': 274.7, 'I': 371.3, 'J': 469.0}
LOW_XLAB_Y = {'H': 299.3, 'I': 393.4, 'J': 487.5}
DASH = (0, (3 / 1.8, 3 / 1.8))


def _lowess_panel(ax, data, page, key):
    L = data['lowess'][key]
    _style(ax, TICK_LEN_HJ)
    for c in L['curves']:
        col = BEN_C if c['mal'] == 'benign' else MAL_C
        ls = '-' if c['race'] == 'White' else DASH
        ax.fill_between(c['grid'], c['lo'], c['hi'], facecolor=col, edgecolor=BLACK,
                        linewidth=0.25, alpha=0.15, zorder=1)
        ax.plot(c['grid'], c['cen'], color=col, ls=ls, lw=1.8, zorder=2,
                solid_capstyle='butt', dash_capstyle='butt')
    (xl, xh), (yl, yh) = LIM[key]
    xs = np.concatenate([c['grid'] for c in L['curves']])
    ys = np.concatenate([np.r_[c['lo'], c['hi']] for c in L['curves']])
    xlim = _widen(xl, xh, xs.min(), xs.max())
    ylim = _widen(yl, yh, np.nanmin(ys), np.nanmax(ys))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    xt = _ext_ticks(TICKS[key][0], *xlim)
    yt = _ext_ticks(TICKS[key][1], *ylim)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    _tick_labels(page, key, xt, yt, xlim, ylim, 0, 1)

    (hx0, hx1), hy, tx = LOW_LEG[key]
    for i, c in enumerate(L['curves']):
        col = BEN_C if c['mal'] == 'benign' else MAL_C
        y = hy + LOW_LEG_DY * i
        _page_line(page, hx0, hx1, y, col, 1.8, '-' if c['race'] == 'White' else DASH)
        page.text(tx, y + LOW_TXT_DY, f"{c['race'][0]}·{c['mal'][:3]} (n={c['n']})",
                  size=FS_TICK, color=BLACK)
    page.text(468.9, LOW_XLAB_Y[key], L['xlabel'], size=FS_TICK, color=BLACK)
    _vlabel(page, 402.6, LOW_YLAB_Y[key], f"{L['gene']} (log10)")
    _letter(page, key)


def panel_H(ax, data, page):
    _lowess_panel(ax, data, page, 'H')


def panel_I(ax, data, page):
    _lowess_panel(ax, data, page, 'I')


def panel_J(ax, data, page):
    _lowess_panel(ax, data, page, 'J')


PANELS = dict(A=panel_A, B=panel_B, C=panel_C, D=panel_D, E=panel_E, F=panel_F,
              H=panel_H, I=panel_I, J=panel_J)


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    for key, fn in PANELS.items():
        fn(page.axes(*RECT[key]), data, page)
    lim = panel_G(page.axes(*RECT['G']), data, page)
    panel_G2(page.axes(*RECT['G2']), data, page, lim)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S04')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
