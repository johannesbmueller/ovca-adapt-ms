"""Figure 2, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/figures/Figure2.ai` (artboard = page 2, 533.9 x 781.5 pt): every
axes rectangle, tick, label position, font size, marker size/outline/alpha, reference
line, box style, colour bar and legend was measured from the .ai with `utils.aispec`
(alphas from the ExtGState values matched to the marker forms).

  A    ANOVA heatmap (mean per-category z-score, Ward dendrogram + 5-cluster bar)
  B    volcano Benign vs Malignant, on its side, sharing D's y axis
  C    volcano Benign vs MetToOv, flipped, hanging below D and sharing D's x axis
  D    fold change of the two contrasts against each other
  E-H  marker boxplots (TGFBI, WFDC2, LRG1, MUC16)

Only data-derived content changes: heatmap, dendrogram, cluster bar, n per category,
protein count, points, legend counts, r, boxes. Axis limits are those of the .ai unless
the new data fall outside them. Gene labels (which genes, where) were hand-placed in
the .ai; here the most significant proteins on EACH side of the volcanoes (plus MUC16/CA-125
and OVGP1 wherever they fall) are picked and adjustText places them.

Data: same as `src/fig02_discovery_proteome.py` (paper_utils.load_discovery_data,
AnovaPlotter, VolcanoPlotter).

Writes config.MANUSCRIPT/figures_updated/Figure2.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/fig2.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib as mpl  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils.panels import volcano_label_rows  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.MANUSCRIPT / 'figures' / 'Figure2.ai'
AI_PAGE = 2
W, H = 533.858, 781.484

BLACK = '#000000'
INK = '#231f20'
GREY = '#808080'
SPINE_LW, TICK_LEN = 0.8, 3.41
FS_TICK, FS_LAB, FS_LEG, FS_LET = 7.0, 9.0, 7.0, 9.0
FS_GENE, FS_GENE_C = 7.0, 7.52
EDGE_W = 0.25
DASH = (1.85, 0.8)

SIG_COL = {'q < 0.01': '#d55e00', 'q < 0.05': '#e69f00', 'n.s.': '#cccccc'}
FC_COL = {'n.s.': '#cccccc', 'Sig. Benign vs Malignant': '#e69f00',
          'Sig. Benign vs MetToOv': '#cc79a7', 'Sig. both': '#d55e00'}
CATS = ['Healthy control', 'Benign adnexal mass', 'Malignant/ borderline adnexal mass',
        'Extraovarian malignancy']
SHORT = ['Healthy', 'Benign', 'Malignant', 'MetToOv']
CAT_COL = ['#0072b2', '#009e73', '#d55e00', '#cc79a7']
BOX_FILL = ['#166c9c', '#148a6a', '#ba611b', '#c283a6']     # seaborn-desaturated
BOX_EDGE, BOX_A, BOX_LW = '#2f2f2f', 0.7, 0.8
CLUSTER_COL = ['#66c2a5', '#8da0cb', '#a6d854', '#e5c494', '#b3b3b3']  # Set2 resampled(5)

PT_D, PT_A_VOL, PT_A_FC = 2.78, 0.6, 0.55      # volcano / FC scatter dots
LEG_D_VOL, LEG_D_FC = 2.22, 2.03               # legend dots
STRIP_D, STRIP_A, JITTER = 2.27, 0.4, 0.25

# --- panel A ---
DEND = (42.98, 2.89, 489.96, 30.77)       # dendrogram: top = highest merge, bottom = leaves
CBAR_Y = (32.08, 43.29)                   # cluster bar
HEAT = (42.98, 44.50, 489.96, 202.72)     # heatmap image
CAX = (494.53, 44.59, 502.90, 202.72)     # colour bar
CLUSTER_NUM_Y = 41.2
ROW_LAB_X = 39.1
ROW_LAB_Y = [(63.5, 72.1), (103.0, 111.6), (142.5, 151.1), (182.1, 190.6)]
HEAT_XLAB = (275.65, 213.0)               # centre x, baseline
ZLAB = (530.9, 139.8)

# --- B / C / D composite ---
RECT = {
    'D': (43.40, 245.04, 292.11, 401.44),
    'B': (303.69, 245.04, 510.77, 401.44),
    'C': (43.49, 411.48, 291.82, 591.17),
    'E': (344.56, 418.33, 413.15, 486.22), 'F': (455.67, 418.33, 524.25, 486.22),
    'G': (343.78, 521.59, 412.36, 589.48), 'H': (454.88, 521.59, 523.46, 589.48),
}
FC_X_LIM = (-1.04505, 0.54610)            # D / C x (FC Benign vs MetToOv)
FC_Y_LIM = (0.50026, -0.50026)            # D / B y (FC Benign vs Malignant); inverted (bottom, top)
B_X_LIM = (-1.073, 22.54)                 # -log10 p (B)
C_Y_LIM = (27.234, -1.297)                # -log10 p (C); inverted (bottom, top)
BOX_YLIM = {'E': (3.809, 5.620), 'F': (3.0032, 4.2861), 'G': (5.2075, 7.4189),
            'H': (2.5338, 5.3444)}
BOX_YSTEP = {'E': 0.5, 'F': 0.5, 'G': 0.5, 'H': 1.0}
BOX_YFMT = {'E': '{:.1f}', 'F': '{:.1f}', 'G': '{:.1f}', 'H': '{:.0f}'}

LETTER_XY = {'A': (9.9, 11.7), 'D': (9.9, 229.1), 'B': (300.2, 229.1), 'C': (9.9, 421.1),
             'E': (317.1, 420.0), 'F': (426.1, 420.0), 'G': (316.3, 523.4),
             'H': (425.3, 523.4)}
# axis labels: (x, y) baseline origin; rot 90 = reads upwards, -90 = downwards
LABELS = [
    ('FC (Benign vs MetToOv)', 157.0, 229.1, 0),
    ('FC (Benign vs Malignant)', 21.1, 374.5, 90),
    ('-log10 p-value', 378.4, 226.5, 0),
    ('Benign vs Malignant', 516.0, 280.6, -90),
    ('-log10 p-value', 21.1, 530.1, 90),
    ('Benign vs MetToOv', 167.5, 604.0, 0),
    ('-log10 intensity', 324.9, 482.5, 90), ('-log10 intensity', 437.0, 483.8, 90),
    ('-log10 intensity', 324.9, 588.3, 90), ('-log10 intensity', 437.0, 592.9, 90),
]
BOX_TITLE_XY = {'E': (367.1, 413.8), 'F': (464.3, 413.8), 'G': (367.7, 517.0),
                'H': (458.5, 517.0)}
# rotated (30 deg) category labels: baseline origin of Healthy, Benign, Malignant, MetToOv
CAT_LAB_XY = {
    'E': [(338.4, 504.0), (357.3, 503.2), (369.2, 506.7), (387.1, 505.7)],
    'F': [(449.6, 504.0), (468.5, 503.2), (480.4, 506.7), (498.4, 505.7)],
    'G': [(336.9, 607.7), (355.9, 606.9), (367.7, 610.4), (385.7, 609.4)],
    'H': [(448.1, 607.7), (467.1, 606.9), (478.9, 610.4), (496.9, 609.4)],
}
# legends: dot x, text x, text baselines
LEG_B = (456.26, 461.4, (251.8, 259.6, 267.5))
LEG_C = (48.95, 54.0, (570.4, 578.3, 586.2))
LEG_D = (48.85, 54.0, (366.6, 375.1, 383.0, 390.9, 398.8))   # first line = r
LEG_DOT_DY = -1.33                     # dot centre relative to the text baseline

# tick-label pads (pt) tuned against the .ai
PAD_X_TOP, PAD_Y, PAD_BOX_Y, PAD_BOX_X, PAD_CBAR = 1.35, 1.35, 3.1, 1.0, 2.8
PAD_Y_EXTRA = {'C': 0.4, 'H': 1.3}          # hand-nudged label columns in the .ai

MARKERS = [('TGFBI', 'TGFBI'), ('WFDC2', 'WFDC2 (HE4)'),
           ('LRG1', 'LRG1'), ('MUC16', 'MUC16 (CA-125)')]
# volcano labels: (n benign-up, n malignant/MetToOv-up), plus MUC16 (CA-125) and OVGP1
TOP_B, TOP_C, TOP_D = (6, 6), (7, 7), 10
FORCE_B = {'MUC16': 'MUC16 (CA-125)', 'OVGP1': 'OVGP1'}   # labelled wherever they fall
FORCE_C = {'MUC16': 'MUC16 (CA-125)'}


def _minus(s):
    return s.replace('-', '−')


# ---------------------------------------------------------------------------
# Shared drawing helpers
# ---------------------------------------------------------------------------
def _style(ax, top=False):
    """Left + bottom (or left + top) spines, outward 3.4 pt ticks, 0.8 pt black."""
    for s in ('top', 'right', 'bottom', 'left'):
        ax.spines[s].set_visible(s == 'left' or s == ('top' if top else 'bottom'))
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
        ax.spines[s].set_capstyle('projecting')
    ax.tick_params(axis='both', which='major', length=TICK_LEN, width=SPINE_LW,
                   color=BLACK, labelcolor=BLACK, labelsize=FS_TICK, direction='out')
    ax.tick_params(which='minor', length=0)
    if top:
        ax.xaxis.set_ticks_position('top')
        ax.tick_params(axis='x', pad=PAD_X_TOP)
    ax.tick_params(axis='y', pad=PAD_Y)
    ax.patch.set_alpha(0)


def _ticks(axis, values, fmt, lo, hi, special=None):
    v = [t for t in values if min(lo, hi) - 1e-9 <= t <= max(lo, hi) + 1e-9]
    axis.set_major_locator(FixedLocator(v))
    special = special or {}
    axis.set_major_formatter(FuncFormatter(
        lambda x, _: special.get(round(x, 6), _minus(fmt.format(x + 0.0)))))


def _extend(lim, vals, pad_frac=0.05):
    """Keep the .ai limits unless the data fall outside (then pad 5 % of the range)."""
    lo, hi = min(lim), max(lim)
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    rng = vals.max() - vals.min()
    if vals.min() < lo:
        lo = vals.min() - pad_frac * rng
    if vals.max() > hi:
        hi = vals.max() + pad_frac * rng
    return (lo, hi) if lim[0] <= lim[1] else (hi, lo)


def _dots(ax, x, y, color, d, alpha, z=2):
    ax.scatter(x, y, s=d ** 2, facecolor=color, edgecolor=INK, linewidths=EDGE_W,
               alpha=alpha, zorder=z)


def _gene_labels(ax, rows, xcol, ycol, size, avoid=None, ring=(), manual=None):
    """Italic gene labels next to their points (positions were hand-set in the .ai).

    `avoid`: artists (e.g. the legend texts) the labels must not be pushed onto.
    """
    from adjustText import adjust_text
    from matplotlib import patheffects as pe
    from matplotlib.transforms import Bbox
    halo = [pe.withStroke(linewidth=1.6, foreground='white')]   # readable over the dots
    # `manual`: label -> (x, y, ha) in data units, placed by hand with a leader line
    # (for a forced label whose point sits inside the dense n.s. cloud)
    manual = manual or {}
    for _, r in rows[rows['Gene'].isin(list(manual))].iterrows():
        tx, ty, ha = manual[r['Gene']]
        ax.annotate(r['Gene'], (r[xcol], r[ycol]), xytext=(tx, ty), fontsize=size,
                    fontstyle='italic', color=BLACK, ha=ha, va='center', zorder=6,
                    path_effects=halo,
                    arrowprops=dict(arrowstyle='-', color=GREY, lw=0.3, shrinkA=1,
                                    shrinkB=3))
    rows_all, rows = rows, rows[~rows['Gene'].isin(list(manual))]
    texts = [ax.text(r[xcol], r[ycol], r['Gene'], fontsize=size, fontstyle='italic',
                     color=BLACK, zorder=6, path_effects=halo) for _, r in rows.iterrows()]
    # forced labels (e.g. CA-125) may sit in the n.s. cloud: ring their point
    rr = rows_all[rows_all['Gene'].isin(ring)]
    if len(rr):
        ax.scatter(rr[xcol], rr[ycol], s=(PT_D * 2.2) ** 2, facecolor='none',
                   edgecolor=BLACK, linewidths=0.7, zorder=5)
    if texts:
        objects = None
        if avoid:
            ax.figure.canvas.draw()
            dot = 9 * ax.figure.dpi / 72            # legend dot sits left of its text
            objects = [Bbox.from_extents(b.x0 - dot, b.y0, b.x1, b.y1)
                       for b in (a.get_window_extent() for a in avoid)]
        adjust_text(texts, x=rows[xcol].values, y=rows[ycol].values, ax=ax,
                    objects=objects,
                    expand=(1.2, 1.5), force_text=(0.4, 0.8), ensure_inside_axes=True,
                    iter_lim=2000,
                    arrowprops=dict(arrowstyle='-', color=GREY, lw=0.3),
                    min_arrow_len=9)
    return texts


def _legend(ov, spec, entries, d, alpha):
    dot_x, txt_x, ys = spec
    out = []
    for (label, color), yb in zip(entries, ys[-len(entries):]):
        if color is not None:
            _dots(ov, [dot_x], [yb + LEG_DOT_DY], color, d, alpha, z=5)
        out.append(ov.text(txt_x, yb, label, fontsize=FS_LEG, color=BLACK, ha='left',
                           va='baseline'))
    return out


def _mlog(p):
    return -np.log10(np.clip(p.astype(float), 1e-300, None))


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def panel_A(ax, data, page):
    """Heatmap with dendrogram, cluster bar, row labels and colour bar."""
    from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
    z = data['mean_expr'].apply(lambda x: (x - x.mean()) / x.std(), axis=1).dropna()
    Z = linkage(z.values, method='ward', metric='euclidean')
    clusters = fcluster(Z, t=5, criterion='maxclust')
    n = len(z)

    # dendrogram: leaves at 5 + 10 i, highest merge at the top of its box
    axd = page.axes(*DEND)
    dn = dendrogram(Z, orientation='top', ax=axd, no_labels=True, color_threshold=0,
                    above_threshold_color=GREY)
    axd.set_xlim(0, 10 * n)
    axd.set_ylim(0, Z[:, 2].max())
    for coll in axd.collections:
        coll.set_linewidth(1.2)
        coll.set_color(GREY)
        coll.set_clip_on(False)
        coll.set_capstyle('projecting')
    axd.set_axis_off()

    # cluster bar (one rectangle per protein, edge in the same colour as in the .ai)
    order = clusters[dn['leaves']]
    axc = page.axes(HEAT[0], CBAR_Y[0], HEAT[2], CBAR_Y[1])
    for i, c in enumerate(order):
        axc.add_patch(Rectangle((i, 0), 1, 1, facecolor=CLUSTER_COL[(c - 1) % 5],
                                edgecolor=CLUSTER_COL[(c - 1) % 5], lw=1.0))
    axc.set_xlim(0, n)
    axc.set_ylim(0, 1)
    axc.set_axis_off()
    for cl in range(1, 6):
        idx = np.where(order == cl)[0]
        if len(idx):
            xc = HEAT[0] + (HEAT[2] - HEAT[0]) * ((idx[0] + idx[-1]) / 2 + 0.5) / n
            page.text(xc, CLUSTER_NUM_Y, str(cl), size=9, weight='bold', ha='center',
                      color=INK)

    # heatmap
    zt = z.iloc[dn['leaves']][CATS].T.values
    im = ax.imshow(zt, aspect='auto', cmap='RdBu_r', vmin=-2, vmax=2,
                   interpolation='none', extent=(0, n, 4, 0))
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
    ax.set_xticks([])
    ax.set_yticks([])
    counts = data['counts']
    for (y1, y2), cat, short in zip(ROW_LAB_Y, CATS, SHORT):
        page.text(ROW_LAB_X, y1, short, size=FS_LAB, ha='right', color=BLACK)
        page.text(ROW_LAB_X, y2, f'(n={int(counts.get(cat, 0))})', size=FS_LAB,
                  ha='right', color=BLACK)
    page.text(HEAT_XLAB[0], HEAT_XLAB[1], f'{n} proteins (ANOVA q < 0.01)', size=FS_LAB,
              ha='center', color=BLACK)

    # colour bar
    cax = page.axes(*CAX)
    cb = page.fig.colorbar(im, cax=cax, orientation='vertical')
    cb.outline.set_linewidth(SPINE_LW)
    cb.outline.set_edgecolor(BLACK)
    cb.set_ticks(np.arange(-2, 2.01, 0.5))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: _minus(f'{x:.1f}')))
    cb.ax.tick_params(length=TICK_LEN, width=SPINE_LW, color=BLACK, labelsize=FS_TICK,
                      labelcolor=BLACK, pad=PAD_CBAR)
    cb.ax.minorticks_off()
    page.text(ZLAB[0], ZLAB[1], 'Z-score', size=FS_LAB, rotation=90,
              rotation_mode='anchor', color=BLACK)
    return clusters


def _fc_limits(data):
    m, rm, re_ = data['merged'], data['res_mam'], data['res_eom']
    xlim = _extend(FC_X_LIM, np.r_[m['FC_EOM'], re_['FoldChange']])
    ylim = _extend(FC_Y_LIM, np.r_[m['FC_MAM'], rm['FoldChange']])
    return xlim, ylim


def panel_D(ax, data, page, ov):
    m = data['merged']
    xlim, ylim = _fc_limits(data)
    _style(ax, top=True)
    for cat in FC_COL:
        s = m['sig_cat'] == cat
        _dots(ax, m.loc[s, 'FC_EOM'], m.loc[s, 'FC_MAM'], FC_COL[cat], PT_D, PT_A_FC,
              z=2 if cat == 'n.s.' else 3)
    lim = 5
    ax.plot([-lim, lim], [-lim, lim], ls=(0, DASH), lw=0.5, color=BLACK, alpha=0.3,
            zorder=1, dash_capstyle='butt')
    ax.axhline(0, lw=0.3, color=GREY, alpha=0.3, zorder=1)
    ax.axvline(0, lw=0.3, color=GREY, alpha=0.3, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _ticks(ax.xaxis, np.arange(-1.5, 1.51, 0.25), '{:.2f}', *xlim)
    _ticks(ax.yaxis, np.arange(-1.0, 1.01, 0.25), '{:.2f}', *ylim, special={0.5: '0.5'})
    top = m.reindex(m[['FC_MAM', 'FC_EOM']].abs().max(axis=1).nlargest(TOP_D).index)
    _gene_labels(ax, top, 'FC_EOM', 'FC_MAM', FS_GENE)
    entries = [(f'{c} ({int((m["sig_cat"] == c).sum())})', FC_COL[c]) for c in FC_COL]
    _legend(ov, LEG_D, entries, LEG_D_FC, PT_A_FC)
    ov.text(LEG_D[1], LEG_D[2][0], f'r = {data["r"]:.3f}', fontsize=FS_LEG, color=BLACK,
            ha='left', va='baseline')


def panel_B(ax, data, page, ov):
    d = data['res_mam'].copy()
    d['mlp'] = _mlog(d['pValue'])
    _, ylim = _fc_limits(data)
    xlim = _extend(B_X_LIM, d['mlp'])
    _style(ax, top=True)
    for sig, col in SIG_COL.items():
        s = d['Significance'] == sig
        _dots(ax, d.loc[s, 'mlp'], d.loc[s, 'FoldChange'], col, PT_D, PT_A_VOL)
    ax.axvline(-np.log10(0.05), ls=(0, DASH), lw=0.5, color=GREY, alpha=0.5, zorder=1,
               dash_capstyle='butt')
    ax.axhline(0, lw=0.4, color=GREY, alpha=0.4, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _ticks(ax.xaxis, np.arange(0, 60, 5), '{:.0f}', *xlim)
    _ticks(ax.yaxis, np.arange(-1.0, 1.01, 0.25), '{:.2f}', *ylim)
    ax.tick_params(axis='y', labelleft=False)
    entries = [(f'{s} (n={int((d["Significance"] == s).sum())})', c) for s, c in SIG_COL.items()]
    leg = _legend(ov, LEG_B, entries, LEG_D_VOL, PT_A_VOL)
    _gene_labels(ax, volcano_label_rows(d, *TOP_B, force=FORCE_B), 'mlp', 'FoldChange', FS_GENE, avoid=leg,
                 ring=list(FORCE_B.values()))


def panel_C(ax, data, page, ov):
    d = data['res_eom'].copy()
    d['mlp'] = _mlog(d['pValue'])
    xlim, _ = _fc_limits(data)
    ylim = _extend(C_Y_LIM, d['mlp'])
    _style(ax, top=True)
    for sig, col in SIG_COL.items():
        s = d['Significance'] == sig
        _dots(ax, d.loc[s, 'FoldChange'], d.loc[s, 'mlp'], col, PT_D, PT_A_VOL)
    ax.axhline(-np.log10(0.05), ls=(0, DASH), lw=0.5, color=GREY, alpha=0.5, zorder=1,
               dash_capstyle='butt')
    ax.axvline(0, lw=0.4, color=GREY, alpha=0.4, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _ticks(ax.xaxis, np.arange(-1.5, 1.51, 0.25), '{:.2f}', *xlim)
    _ticks(ax.yaxis, np.arange(0, 60, 5), '{:.0f}', *ylim)
    ax.tick_params(axis='x', labeltop=False, labelbottom=False)
    ax.tick_params(axis='y', pad=PAD_Y + PAD_Y_EXTRA['C'])
    entries = [(f'{s} (n={int((d["Significance"] == s).sum())})', c) for s, c in SIG_COL.items()]
    leg = _legend(ov, LEG_C, entries, LEG_D_VOL, PT_A_VOL)
    _gene_labels(ax, volcano_label_rows(d, *TOP_C, force=FORCE_C), 'FoldChange', 'mlp', FS_GENE_C, avoid=leg,
                 manual={'MUC16 (CA-125)': (-0.47, 0.9, 'right')},
                 ring=list(FORCE_C.values()))


def _box_panel(ax, page, key, df, title, seed):
    _style(ax)
    ax.tick_params(axis='y', pad=PAD_BOX_Y + PAD_Y_EXTRA.get(key, 0))
    ax.tick_params(axis='x', pad=PAD_BOX_X, labelbottom=False)
    vals = [df.loc[df['category'] == c, 'value'].values for c in CATS]
    rng = np.random.default_rng(seed)
    for i, v in enumerate(vals):
        if len(v):
            _dots(ax, i + rng.uniform(-JITTER, JITTER, len(v)), v, CAT_COL[i], STRIP_D,
                  STRIP_A, z=1)
    keep = [i for i, v in enumerate(vals) if len(v)]
    bp = ax.boxplot([vals[i] for i in keep], positions=keep, widths=0.5, whis=1.5,
                    patch_artist=True, showfliers=False, manage_ticks=False,
                    capwidths=0.25, zorder=2,
                    boxprops=dict(linewidth=BOX_LW),
                    whiskerprops=dict(color=BOX_EDGE, linewidth=BOX_LW,
                                      solid_capstyle='butt'),
                    capprops=dict(color=BOX_EDGE, linewidth=BOX_LW, solid_capstyle='butt'),
                    medianprops=dict(color=BOX_EDGE, linewidth=BOX_LW,
                                     solid_capstyle='butt'))
    for b, i in zip(bp['boxes'], keep):
        b.set_facecolor(mpl.colors.to_rgba(BOX_FILL[i], BOX_A))
        b.set_edgecolor(mpl.colors.to_rgba(BOX_EDGE, BOX_A))
        b.set_joinstyle('miter')
    ylim = _extend(BOX_YLIM[key], np.concatenate([v for v in vals if len(v)]))
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(4))
    st = BOX_YSTEP[key]
    _ticks(ax.yaxis, np.arange(np.floor(ylim[0] / st) * st, ylim[1] + st, st),
           BOX_YFMT[key], *ylim)
    for (x, y), s in zip(CAT_LAB_XY[key], SHORT):
        page.text(x, y, s, size=FS_TICK, rotation=30, rotation_mode='anchor', color=BLACK)
    tx, ty = BOX_TITLE_XY[key]
    page.text(tx, ty, title, size=FS_LAB, style='italic', color=BLACK)


def _box(key, gene_i, seed):
    def fn(ax, data, page):
        gene, label = MARKERS[gene_i]
        if gene in data['box']:
            _box_panel(ax, page, key, data['box'][gene], label, seed)
        else:
            ax.set_axis_off()
    return fn


panel_E = _box('E', 0, 11)
panel_F = _box('F', 1, 12)
panel_G = _box('G', 2, 13)
panel_H = _box('H', 3, 14)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load():
    """Same inputs and statistics as src/fig02_discovery_proteome.py."""
    from scipy import stats
    from utils.paper_utils import (load_discovery_data, AnovaPlotter, VolcanoPlotter,
                                   CATEGORY_ORDER)
    prot_df, meta_df, gene_dict = load_discovery_data()
    gene_to_pg = {}
    for pg, gene in gene_dict.items():
        if pg in prot_df.columns:
            gene_to_pg.setdefault(gene, pg)
    anova = AnovaPlotter(prot_df, meta_df, category_col='Sample category', gene_dict=gene_dict)
    anova.run(categories=CATEGORY_ORDER, q_threshold=0.01)
    v_mam = VolcanoPlotter(prot_df, meta_df, category_col='Sample category', gene_dict=gene_dict)
    res_mam = v_mam.run('Benign adnexal mass', 'Malignant/ borderline adnexal mass')
    v_eom = VolcanoPlotter(prot_df, meta_df, category_col='Sample category', gene_dict=gene_dict)
    res_eom = v_eom.run('Benign adnexal mass', 'Extraovarian malignancy')

    # fold-change comparison, as panels.fig2_fc_scatter
    r1, r2 = res_mam.set_index('Protein'), res_eom.set_index('Protein')
    common = r1.index.intersection(r2.index)
    merged = pd.DataFrame({
        'FC_MAM': r1.loc[common, 'FoldChange'], 'FC_EOM': r2.loc[common, 'FoldChange'],
        'Gene': r1.loc[common, 'Gene'],
        'q_MAM': r1.loc[common, 'qValue'], 'q_EOM': r2.loc[common, 'qValue']})
    s1, s2 = merged['q_MAM'] < 0.05, merged['q_EOM'] < 0.05
    merged['sig_cat'] = 'n.s.'
    merged.loc[s1 & ~s2, 'sig_cat'] = 'Sig. Benign vs Malignant'
    merged.loc[~s1 & s2, 'sig_cat'] = 'Sig. Benign vs MetToOv'
    merged.loc[s1 & s2, 'sig_cat'] = 'Sig. both'
    r_val, _ = stats.pearsonr(merged['FC_MAM'], merged['FC_EOM'])

    box = {}
    for gene, _ in MARKERS:
        if gene in gene_to_pg:
            box[gene] = pd.DataFrame({
                'value': pd.to_numeric(prot_df[gene_to_pg[gene]], errors='coerce'),
                'category': meta_df.loc[prot_df.index, 'Sample category']}).dropna()
    return dict(mean_expr=anova.mean_expr_, counts=meta_df['Sample category'].value_counts(),
                res_mam=res_mam, res_eom=res_eom, merged=merged, r=r_val, box=box)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    mpl.rcParams['lines.scale_dashes'] = False
    np.random.seed(0)                       # adjustText jitter -> reproducible labels
    # page-coordinate overlay for legends (top-left origin, points)
    ov = page.axes(0, 0, W, H)
    ov.set_xlim(0, W)
    ov.set_ylim(H, 0)
    ov.set_axis_off()
    ov.set_zorder(10)

    panel_A(page.axes(*HEAT), data, page)
    panel_D(page.axes(*RECT['D']), data, page, ov)
    panel_B(page.axes(*RECT['B']), data, page, ov)
    panel_C(page.axes(*RECT['C']), data, page, ov)
    for key, fn in (('E', panel_E), ('F', panel_F), ('G', panel_G), ('H', panel_H)):
        fn(page.axes(*RECT[key]), data, page)

    for s, x, y, rot in LABELS:
        page.text(x, y, s, size=FS_LAB, rotation=rot, rotation_mode='anchor', color=BLACK)
    for k, (x, y) in LETTER_XY.items():
        page.text(x, y, k, size=FS_LET, weight='bold', color=BLACK)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Figure2')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
