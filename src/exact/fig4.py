"""Figure 5 (O-RADS integration), drawn at final size to match the curated Illustrator file.

The module keeps its old name: this was Figure 4 until the case-mix figure was placed before
it on 2026-12-22. Replica of the curated Illustrator file `manuscript/figures/Figure4.ai`
(named for its earlier number; final artboard = page index 3, 533.9 x 781.5
pt). Every axes rectangle, tick (position, length, width), tick-label and axis-label
position, font size, marker diameter/outline, bar/histogram style, reference line (width,
dash, alpha), legend glyph and annotation position was measured from the .ai with
`utils.aispec`. Only data-derived content (curves, points, bars, histograms, n=, AUC,
specificities, thresholds, referral counts, delta-AUC values) comes from the current
caches, through the same loaders `src/fig04_orads_integration.py` uses:

  nbutils.fig4_inputs            A, B, E  (and the O-RADS subset for C, D)
  nbutils.fig4_clinical_inputs   C, D
  nbutils.fig4_epithelial_inputs F, G     (paper analysis only)

OVCA_VARIANT="noMtO" | "covfilt" behaves like fig04_orads_integration.py: noMtO reads the
noMtO caches, every variant writes Figure5_<suffix>, and panels F/G are left empty in the
variants (there is no histology-resolved cache for them).

Deliberate deviation from the .ai: in panel F the "1.0" x tick (and its label) sat 3.2 pt
right of x = 1.0 in the curated file (at x = 1.02, where the hand-extended spine ends).
It is drawn at the true x = 1.0 here; set F_TICK1_AT_SPINE_END = True to copy the artwork.

Writes config.FIGURES_OUT/Figure5[_suffix].{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/fig4.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.font_manager import FontProperties, findfont  # noqa: E402
from matplotlib.ft2font import FT2Font  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils import nbutils  # noqa: E402
from utils.paper_utils import CA125_COL, ORADS_REFER_FROM  # noqa: E402
from utils.panels import _ORADS_Y, _ORADS_BAND  # noqa: E402
from utils.variant_utils import VARIANTS  # noqa: E402

warnings.filterwarnings('ignore')

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.FIGURES / 'Figure4.ai'
AI_PAGE = 3
W, H = 533.858, 781.484

K = '#000000'                 # text, spines, ticks are pure black in this file
EDGE = '#231f20'              # marker / bar outlines, ROC diagonal
EDGE_W = 0.25
ERR = '#333333'               # CI whiskers
MAL, BEN = '#d55e00', '#009e73'
GREY_DOT = '#808080'          # dotted 0.5 references
FS, FS_LAB, FS_LET = 7.0, 9.0, 9.0
DASH_07 = (2.59, 1.12)        # '--' at 0.7 pt
DASH_DIAG = (2.22, 0.96)      # ROC chance line, 1.0 pt
DOT_06 = (0.6, 0.99)          # ':' at 0.6 pt
ROC_LW = 1.6
F_TICK1_AT_SPINE_END = False

# Spine boxes (x0, y0, x1, y1)
RECT = {
    'A': (31.54, 22.62, 191.73, 182.81),
    'B_hl': (215.94, 29.17, 248.87, 182.97),
    'B_sl': (250.31, 29.17, 318.00, 182.97),
    'B_hr': (319.44, 29.17, 352.37, 182.97),
    'C_hl': (374.21, 32.06, 407.27, 183.26),
    'C_sl': (407.60, 32.06, 475.54, 183.26),
    'C_hr': (475.63, 32.06, 508.84, 183.26),
    'D': (32.02, 218.86, 162.31, 279.38),
    'E': (31.99, 325.50, 164.87, 386.03),
    'F': (193.41, 224.53, 359.69, 386.05),
    'G': (415.18, 216.54, 515.44, 385.51),
}
LETTERS = {'A': (4.0, 13.7), 'B': (197.0, 13.7), 'C': (351.0, 13.7), 'D': (4.0, 214.2),
           'E': (4.7, 296.5), 'F': (169.8, 214.2), 'G': (362.3, 214.2)}

# E: x tick labels, 45 deg, absolute baseline origins of each line (dx from the tick, y)
E_XLAB = [
    [('Proteomics', -19.98, 416.9), ('+ O-RADS', -15.28, 420.6)],
    [('O-RADS only', -22.15, 420.7)],
    [('Proteomic', -18.6, 416.9), ('ROMA-like', -15.4, 420.6)],   # was 'Proxy-ROMA (prot.)' (co-author request 2026-12-30)
    [('Clinical', -9.31, 407.8), ('CA-125', -6.21, 413.1)],
    [('Proteome', -14.89, 413.3), ('CA125+HE4', -11.69, 418.6)],
]
# G: y tick labels as typeset in the .ai, keyed by method name in the epithelial summary
G_YLAB = {
    'ADAPT-MS proteomics': ['ADAPT-MS ', 'proteomics'],
    'Proteomics + O-RADS': ['Proteomics ', '+ O-RADS'],
    'O-RADS only': ['O-RADS only'],
    'Proxy-ROMA (prot.)': ['Proteomic ', 'ROMA-like'],
    'Clinical CA-125': ['Clinical CA-125'],
    'Proteome CA125+HE4': ['Proteome', 'CA125+HE4'],
}


# ---------------------------------------------------------------------------
# Text helpers: Illustrator positions text by its baseline origin and advance width
# ---------------------------------------------------------------------------
_FONTS = {}


def _font(bold):
    if bold not in _FONTS:
        _FONTS[bold] = FT2Font(findfont(FontProperties(family='Arial',
                                                       weight='bold' if bold else 'normal')))
    return _FONTS[bold]


def adv(s, size=FS, bold=False):
    """Advance width of `s` in points (Arial metrics, no kerning, as Illustrator sets it)."""
    f = _font(bold)
    f.set_size(size, 72)
    return sum(f.load_char(ord(c)).linearHoriAdvance / 65536 for c in s)


def T(page, x, y, s, size=FS, bold=False, ha='left', rot=0, color=K):
    """Text whose baseline ORIGIN is computed like Illustrator's point text.

    (x, y) is the anchor in page points; `ha` says whether it is the start, centre or end
    of the baseline. `rot` in degrees, counter-clockwise (90 = reading upwards).
    """
    w = adv(s, size, bold)
    shift = {'left': 0.0, 'center': w / 2, 'right': w}[ha]
    t = np.deg2rad(rot)
    ox, oy = x - shift * np.cos(t), y + shift * np.sin(t)
    return page.fig.text(ox / page.w, 1 - oy / page.h, s, fontsize=size,
                         fontweight='bold' if bold else 'normal', color=color,
                         ha='left', va='baseline', rotation=rot, rotation_mode='anchor')


def to_page(page, ax, x, y):
    """Data coordinates of `ax` -> page points (top-left origin)."""
    px, py = ax.transData.transform((x, y))
    dpi = page.fig.dpi
    return px / dpi * 72, page.h - py / dpi * 72


def style_axes(ax, lw, spines=('left', 'bottom')):
    for k, sp in ax.spines.items():
        sp.set_visible(k in spines)
        sp.set_linewidth(lw)
        sp.set_color(K)
        sp.set_capstyle('projecting')
    ax.patch.set_visible(False)
    ax.tick_params(colors=K, direction='out', labelleft=False, labelbottom=False,
                   labelright=False, labeltop=False)


def overlay(page):
    """A transparent axes covering the page, data coords = page points (legend glyphs)."""
    ov = page.fig.add_axes([0, 0, 1, 1], zorder=50)
    ov.set_xlim(0, page.w)
    ov.set_ylim(page.h, 0)
    ov.axis('off')
    return ov


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def variant_info(variant=None):
    v = (os.environ.get('OVCA_VARIANT', '') if variant is None else variant).strip()
    suffix = VARIANTS[v]['suffix'] if v in VARIANTS else ''
    return suffix, (f'Figure5_{suffix}' if suffix else 'Figure5')   # Figure 4 before 2026-12-22


def load_data(variant=None):
    suffix, _ = variant_info(variant)
    f5 = nbutils.fig4_inputs(config.CACHES, config.ALIGNED_METADATA, COHORTS, CA125_COL,
                             suffix='noMtO' if suffix == 'noMtO' else '')
    data = dict(f5=f5, clin=nbutils.fig4_clinical_inputs(f5['mm_o']), epi=None,
                suffix=suffix)
    if not suffix:
        data['epi'] = nbutils.fig4_epithelial_inputs(config.CACHES)
    return data


# ---------------------------------------------------------------------------
# Shared drawing pieces
# ---------------------------------------------------------------------------
def _roc(ax, y, s):
    from sklearn.metrics import roc_auc_score, roc_curve
    d = pd.DataFrame({'y': y, 's': s}).dropna()
    fpr, tpr, _ = roc_curve(d['y'], d['s'])
    return fpr, tpr, roc_auc_score(d['y'], d['s'])


def _roc_panel(page, ax, specs, frame, geo):
    """ROC panel in the style of A and F. specs: [(label, y, score, colour)]."""
    x0, y0, x1, y1 = frame
    style_axes(ax, 1.0)
    ax.set_xlim(*geo['xlim'])
    ax.set_ylim(*geo['ylim'])
    ax.plot([0, 1], [0, 1], color=EDGE, lw=1.0, dashes=DASH_DIAG, dash_capstyle='butt',
            zorder=1)
    ov = page.ov
    for i, (label, y, s, col) in enumerate(specs):
        fpr, tpr, a = _roc(ax, y, s)
        ax.plot(fpr, tpr, color=col, lw=ROC_LW, solid_capstyle='projecting',
                solid_joinstyle='miter', zorder=2, clip_on=False)
        ly = geo['leg_y'][i]
        ov.plot(geo['leg_x'], [ly, ly], color=col, lw=ROC_LW, solid_capstyle='round')
        T(page, geo['leg_tx'], geo['leg_ty'][i], f'{label} ({a:.3f})', geo['fs'])
    xt = geo['xticks']
    ax.set_xticks(xt)
    ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    ax.tick_params(axis='x', length=geo['xtl'], width=1.0)
    ax.tick_params(axis='y', length=geo['ytl'], width=1.0)
    for v, lab in zip(xt, geo['xticklabels']):
        T(page, to_page(page, ax, v, 0)[0] + geo.get('xlab_dx', 0), geo['xlab_base'], lab,
          geo['fs'], ha='center')
    for v in [0, .2, .4, .6, .8, 1.0]:
        T(page, geo['ylab_right'], to_page(page, ax, 0, v)[1] + geo['ylab_dy'], f'{v:.1f}',
          geo['fs'], ha='right')


def _bottom_spine_ticks(ax, lo, hi, tick_len, lw=1.0):
    ax.spines['bottom'].set_bounds(lo, hi)
    ax.set_xticks([lo, hi])
    ax.tick_params(axis='x', length=tick_len, width=lw)


def _hist_side(ax, values_by_class, bins, mx, side, alpha=0.6):
    """Mirrored P(malignant) histogram (B, C): all 20 bins drawn, 0.95 bin height."""
    h = bins[1] - bins[0]
    ce = 0.5 * (bins[:-1] + bins[1:])
    sgn = -1 if side == 'left' else 1
    for v, c in values_by_class:
        cnt, _ = np.histogram(v, bins=bins)
        ax.barh(ce, sgn * cnt, height=h * 0.95, color=c, alpha=alpha, edgecolor=EDGE,
                linewidth=EDGE_W)


def _dot_legend(page, cx, cys, tx, tys, d=4.71):
    for cy, ty, col, lab in zip(cys, tys, (MAL, BEN), ('Malignant', 'Benign')):
        page.ov.plot([cx], [cy], 'o', ms=d, mfc=col, mec=EDGE, mew=EDGE_W)
        T(page, tx, ty, lab)


def _slopes(ax, d, ycol_l, ycol_r, ms):
    for _, r in d.iterrows():
        ax.plot([0, 1], [r[ycol_l], r[ycol_r]], color=MAL if r['y_mal'] == 1 else BEN,
                lw=0.5, alpha=0.5, zorder=1, solid_capstyle='butt')
    cols = [MAL if v == 1 else BEN for v in d['y_mal']]
    for x, c_ in ((0, ycol_l), (1, ycol_r)):
        ax.scatter(np.full(len(d), x), d[c_], s=ms ** 2, c=cols, edgecolors=EDGE,
                   linewidths=EDGE_W, zorder=2, clip_on=False)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def panel_A(page, ax, data):
    """ROC on the O-RADS subset."""
    f5 = data['f5']
    mm, col = f5['mm_o'], f5['colors']
    specs = [('Proteomics', mm['y_mal'], mm['p_mal_prot_only'], MAL),
             ('Proteomics + ORADS', mm['y_mal'], mm['p_mal_prot_plus_orads'], BEN),
             ('ORADS only', mm['y_mal'], mm['p_oradso'], col['oradso'].lower())]
    geo = dict(xlim=(-0.02, 1.0), ylim=(-0.02, 1.0), fs=FS, xtl=3.0, ytl=3.0,
               xticks=[0, .2, .4, .6, .8, 1.0],
               xticklabels=['0.0', '0.2', '0.4', '0.6', '0.8', '1.0'],
               xlab_base=194.3, ylab_right=26.93, ylab_dy=2.53,
               leg_x=[89.15, 97.55], leg_y=[156.76, 165.40, 174.04],
               leg_tx=100.5, leg_ty=[158.9, 167.5, 176.1])
    _roc_panel(page, ax, specs, RECT['A'], geo)
    T(page, 114.7, 17.5, f'O-RADS subset (n={len(mm)})', FS_LAB, ha='center')
    T(page, 80.7, 205.5, 'False positive rate', FS_LAB)
    T(page, 12.7, 131.9, 'True positive rate', FS_LAB, rot=90)


def panel_B(page, axes, data):
    """Per-sample shift proteomics -> proteomics + O-RADS, mirrored histograms."""
    a_hl, a_sl, a_hr = axes
    left, right = 'p_mal_prot_only', 'p_mal_prot_plus_orads'
    d = data['f5']['mm_o'].dropna(subset=[left, right]).sort_values(left)
    bins = np.linspace(0, 1, 21)
    g = {k: d.loc[d['y_mal'] == v, c].values
         for k, v, c in (('Lm', 1, left), ('Lb', 0, left), ('Rm', 1, right), ('Rb', 0, right))}
    mx = max([np.histogram(v, bins=bins)[0].max() if len(v) else 0 for v in g.values()] + [1])

    for a in axes:
        a.set_ylim(-0.02, 1.02)
        a.axhline(0.5, color=K, lw=0.7, alpha=0.6, dashes=DASH_07, dash_capstyle='butt',
                  zorder=3)
    # left histogram + the P(malignant) axis
    style_axes(a_hl, 1.0)
    _hist_side(a_hl, [(g['Lm'], MAL), (g['Lb'], BEN)], bins, mx, 'left')
    a_hl.set_xlim(-mx * 1.05, 0)
    _bottom_spine_ticks(a_hl, -mx, 0, 1.88)
    a_hl.set_yticks([0, .2, .4, .6, .8, 1.0])
    a_hl.tick_params(axis='y', length=2.82, width=1.0)
    # slopes
    style_axes(a_sl, 1.0, spines=('bottom',))
    a_sl.set_xlim(-0.1, 1.1)
    _slopes(a_sl, d, left, right, 2.66)
    _bottom_spine_ticks(a_sl, 0, 1, 2.82)
    a_sl.tick_params(axis='y', left=False)
    # right histogram
    style_axes(a_hr, 1.0, spines=('bottom',))
    _hist_side(a_hr, [(g['Rm'], MAL), (g['Rb'], BEN)], bins, mx, 'right')
    a_hr.set_xlim(0, mx * 1.05)
    _bottom_spine_ticks(a_hr, 0, mx, 1.88)
    a_hr.tick_params(axis='y', left=False)

    for v in [0, .2, .4, .6, .8, 1.0]:
        T(page, 212.4, to_page(page, a_hl, 0, v)[1] + 2.39, f'{v:.1f}', ha='right')
    T(page, 218.25, 192.2, str(int(mx)), ha='center')
    T(page, 351.55, 192.2, str(int(mx)), ha='center')
    T(page, 239.5, 193.6, 'Proteomics')
    T(page, 291.2, 193.6, 'Proteomics')
    T(page, 293.1, 200.3, '+ O-RADS')
    T(page, 201.3, 127.4, 'P (malignant)', FS_LAB, rot=90)
    _dot_legend(page, 273.26, (18.515, 26.575), 280.0, (20.4, 28.4))


def panel_C(page, axes, data):
    """Clinical O-RADS rule (4-5 referred) -> proteomics + O-RADS at matched sensitivity."""
    a_hl, a_sl, a_hr = axes
    clin = data['clin']
    d = clin['data'].copy()
    thr = clin['thr']['comb']
    right = 'p_mal_prot_plus_orads'
    d = d.sort_values(['orads_int', right])
    d['y_left'] = np.nan
    for k, g in d.groupby('orads_int'):
        c = _ORADS_Y[int(k)]
        off = np.linspace(-_ORADS_BAND, _ORADS_BAND, len(g)) if len(g) > 1 else np.zeros(1)
        d.loc[g.index, 'y_left'] = c + off
    cats = sorted(d['orads_int'].unique())
    bins = np.linspace(0, 1, 21)
    mx = 1
    for k in cats:
        g = d[d['orads_int'] == k]
        mx = max(mx, int((g['y_mal'] == 1).sum()), int((g['y_mal'] == 0).sum()))
    mx = max(mx, max(np.histogram(d.loc[d['y_mal'] == v, right], bins=bins)[0].max()
                     for v in (0, 1)))
    for a in axes:
        a.set_ylim(-0.02, 1.02)

    # left: counts per O-RADS category, malignant above / benign below the category
    style_axes(a_hl, 1.0)
    for k in cats:
        g = d[d['orads_int'] == k]
        for v, c, off in ((1, MAL, +0.5), (0, BEN, -0.5)):
            a_hl.barh(_ORADS_Y[int(k)] + off * _ORADS_BAND, -int((g['y_mal'] == v).sum()),
                      height=_ORADS_BAND * 0.95, color=c, alpha=0.6, edgecolor=EDGE,
                      linewidth=EDGE_W)
    a_hl.set_xlim(-mx * 1.05, 0)
    _bottom_spine_ticks(a_hl, -mx, 0, 1.88)
    a_hl.set_yticks([_ORADS_Y[int(k)] for k in cats])
    a_hl.tick_params(axis='y', length=3.0, width=0.8)
    a_hl.plot([-mx * 1.05 * (1 - 1.0 / (407.27 - 374.21)), 0], [0.5, 0.5], color=K, lw=0.7,
              alpha=0.6, dashes=DASH_07, dash_capstyle='butt')

    # middle: slopes, plus the hand-drawn decision connector of the .ai (0.5 on the
    # O-RADS side, S-curve, threshold on the model side) and the dotted 0.5 on the right
    style_axes(a_sl, 1.0, spines=('bottom',))
    a_sl.set_xlim(-0.1, 1.1)
    _slopes(a_sl, d, 'y_left', right, 2.83)
    _bottom_spine_ticks(a_sl, 0, 1, 3.0)
    a_sl.tick_params(axis='y', left=False)
    verts = [(-0.0558, 0.5), (0.2366, 0.5), (0.5247, 0.5), (0.5000, thr), (0.7634, thr),
             (1.0558, thr)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.LINETO]
    a_sl.add_patch(PathPatch(MPath(verts, codes), fill=False, edgecolor=K, lw=0.7,
                             alpha=0.6, linestyle=(0, DASH_07), capstyle='butt', zorder=3,
                             clip_on=False))
    a_sl.plot([0.7634, 1.0558], [0.5, 0.5], color=GREY_DOT, lw=0.6, alpha=0.7,
              dashes=DOT_06, dash_capstyle='butt', zorder=3, clip_on=False)

    # right: P(malignant) histogram with its axis on the right
    style_axes(a_hr, 1.0, spines=('bottom', 'right'))
    for v, c in ((1, MAL), (0, BEN)):
        cnt, e = np.histogram(d.loc[d['y_mal'] == v, right], bins=bins)
        a_hr.barh(0.5 * (e[:-1] + e[1:]), cnt, height=(e[1] - e[0]) * 0.95, color=c,
                  alpha=0.6, edgecolor=EDGE, linewidth=EDGE_W)
    a_hr.set_xlim(0, 1.05 * mx * (508.84 - 475.63) / (407.27 - 374.21))  # left's pt/count
    _bottom_spine_ticks(a_hr, 0, mx, 1.94)
    a_hr.spines['right'].set_bounds(-0.018, 1.04)
    a_hr.yaxis.tick_right()
    a_hr.set_yticks([0, .2, .4, .6, .8, 1.0])
    a_hr.tick_params(axis='y', length=3.0, width=0.8, left=False, right=True)
    a_hr.axhline(thr, xmin=(475.87 - 475.63) / (508.84 - 475.63), color=K, lw=0.7,
                 alpha=0.6, dashes=DASH_07, dash_capstyle='butt')
    a_hr.axhline(0.5, xmin=(475.87 - 475.63) / (508.84 - 475.63), color=GREY_DOT, lw=0.6,
                 alpha=0.7, dashes=DOT_06, dash_capstyle='butt')

    # text
    for k in cats:
        T(page, 369.0, to_page(page, a_hl, 0, _ORADS_Y[int(k)])[1] + 2.52, str(int(k)),
          ha='right')
    for v in [0, .2, .4, .6, .8, 1.0]:
        T(page, 514.4, to_page(page, a_hr, 0, v)[1] + 2.13, f'{v:.1f}')
    T(page, 375.6, 192.2, str(int(mx)), ha='center')
    T(page, 506.6, 192.2, str(int(mx)), ha='center')
    T(page, 394.7, 193.6, 'O-RADS')
    T(page, 458.6, 193.6, 'Proteomics')
    T(page, 460.5, 200.3, '+ O-RADS')
    T(page, 362.4, 139.7, 'O-RADS category', 8.0, rot=90)
    T(page, 531.6, 130.4, 'P(malignant)', 8.0, rot=90)
    o, c_ = clin['ops']['orads'], clin['ops']['comb']
    nm, nb = int(d['y_mal'].sum()), int((d['y_mal'] == 0).sum())
    # vertical referral counts: anchored at their top end, as placed in the .ai
    T(page, 380.7, 32.9, f"{o['malignant_referred']}/{nm} mal, {o['benign_referred']}/{nb} ben",
      rot=90, ha='right')
    T(page, 506.3, 32.9,
      f"{c_['malignant_referred']}/{nm} mal, {c_['benign_referred']}/{nb} ben",
      rot=90, ha='right')
    # legend
    _dot_legend(page, 374.37, (18.515, 26.575), 381.1, (20.4, 28.4))
    page.ov.plot([422.64, 429.24], [18.51, 18.51], color=K, lw=0.7,
                 dashes=DASH_07, dash_capstyle='butt')
    page.ov.plot([422.49, 429.09], [26.57, 26.57], color=GREY_DOT, lw=0.6,
                 dashes=DOT_06, dash_capstyle='butt')
    T(page, 432.0, 20.4, f'decision (t={thr:.2f}, sens-matched)')
    T(page, 431.8, 28.4, '0.5')


def panel_D(page, ax, data):
    """Specificity at the sensitivity of the O-RADS >= 4 rule."""
    clin, col = data['clin'], data['f5']['colors']
    t = clin['table'].set_index('key')
    order = [('orads', [f'O-RADS ≥{ORADS_REFER_FROM}'], col['oradso']),
             ('prot', ['Proteomics'], col['prot']),
             ('comb', ['Proteomics', '+ O-RADS'], col['orads'])]
    nb = int(t.loc['orads', 'benign_referred'] + t.loc['orads', 'benign_spared'])
    style_axes(ax, 0.8)
    ax.set_xlim(-0.4410, 2.4410)
    ax.set_ylim(0, 1.0)
    for i, (k, lab, c) in enumerate(order):
        r = t.loc[k]
        ax.bar(i, r['specificity'], 0.62, color=c.lower(), edgecolor=EDGE, lw=EDGE_W)
        ax.plot([i, i], [r['spec_lo'], r['spec_hi']], color=ERR, lw=0.8,
                solid_capstyle='butt', clip_on=False)
        cx, top = to_page(page, ax, i, r['spec_hi'])
        T(page, cx, top - 2.14, f"{r['specificity']:.2f}", 6.0, ha='center')
        for s, yb in zip((f"{int(r['benign_referred'])}/{nb}", 'benign', 'referred'),
                         (265.7, 271.0, 276.3)):
            T(page, cx, yb, s, 5.0, bold=True, ha='center', color='#ffffff')
        for j, s in enumerate(lab):
            T(page, cx, 288.9 + 7.4 * j, s, ha='center')
    ax.set_xticks(range(3))
    ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    ax.tick_params(length=3.0, width=0.8)
    # the .ai's labels are spaced slightly wider than the ticks; use their baselines
    for v, yb in zip([0, .2, .4, .6, .8, 1.0], (281.9, 269.7, 257.5, 245.4, 233.2, 221.0)):
        T(page, 25.53, yb, f'{v:.1f}', ha='right')
    T(page, 11.2, 267.1, 'Specificity', 8.0, rot=90)
    page.ov.plot([35.04, 41.64], [215.04, 215.04], color=ERR, lw=0.8, solid_capstyle='butt')
    T(page, 44.4, 217.0, '95% CI (bootstrap)', 5.5)


def panel_E(page, ax, data):
    """Matched 1:1 AUC bars: proteomics vs each comparator on its own subset."""
    f5 = data['f5']
    bd_all, col = f5['bar_data'], f5['colors']
    w = 0.38
    style_axes(ax, 1.0)
    ax.set_xlim(-0.6182, 4.6174)
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color=GREY_DOT, lw=0.6, alpha=0.6, dashes=DOT_06, dash_capstyle='butt',
               zorder=0.5)
    for k, bd in enumerate(bd_all):
        for xx, v, lo, hi, c in ((k - w / 2, bd['ap'], bd['ap_lo'], bd['ap_hi'], col['prot']),
                                 (k + w / 2, bd['am'], bd['am_lo'], bd['am_hi'], bd['color'])):
            ax.bar(xx, v, w, color=c.lower(), edgecolor=EDGE, lw=EDGE_W, zorder=1)
            ax.plot([xx, xx], [lo, hi], color=ERR, lw=1.0, solid_capstyle='butt', zorder=2)
            cx = to_page(page, ax, xx, 0)[0]
            T(page, cx + 2.45, 326.8, f'{v:.2f}', rot=90)
        cx = to_page(page, ax, k + w / 2, 0)[0]
        T(page, cx + 1.8, 383.6, f"n={bd['n']}", rot=90, color='#ffffff')
        tx = to_page(page, ax, k, 0)[0]
        for s, dx, yb in E_XLAB[k]:
            T(page, tx + dx, yb, s, rot=45)
    ax.set_xticks(range(len(bd_all)))
    ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    ax.tick_params(axis='x', length=2.82, width=1.0)
    ax.tick_params(axis='y', length=3.45, width=1.0)
    for v, yb in zip([0, .2, .4, .6, .8, 1.0], (388.4, 376.2, 364.0, 351.8, 339.5, 327.3)):
        T(page, 26.93, yb, f'{v:.1f}', ha='right')
    T(page, 12.9, 412.8, 'AUC-ROC (matched subset)', FS_LAB, rot=90)
    for x0, c, tx, s in ((29.08, col['prot'], 40.3, 'ADAPT-MS proteomics'),
                         (115.34, '#999999', 126.5, 'Comparator')):
        page.ov.add_patch(Rectangle((x0, 305.37), 4.09, 3.83, facecolor=c.lower(),
                                    edgecolor=EDGE, lw=EDGE_W))
        T(page, tx, 310.2, s)


def panel_F(page, ax, data):
    """ROC on the epithelial + O-RADS subset."""
    epi = data['epi']
    eo = epi['epi_or']
    specs = [(lab, eo['y_mal'], eo[c], col.lower()) for lab, c, col in epi['roc_specs']]
    x1 = 1.02 if F_TICK1_AT_SPINE_END else 1.0
    geo = dict(xlim=(-0.02, 1.02), ylim=(-0.02, 1.0), fs=FS, xtl=2.75, ytl=2.78,
               xticks=[0, .2, .4, .6, .8, x1],
               xticklabels=['0.0', '0.2', '0.4', '0.6', '0.8', '1.0'],
               xlab_base=396.6, xlab_dx=0.4, ylab_right=189.2, ylab_dy=2.32,
               leg_x=[252.4, 260.19], leg_y=[362.14, 370.07, 378.0],
               leg_tx=263.0, leg_ty=[364.1, 372.0, 379.9])
    _roc_panel(page, ax, specs, RECT['F'], geo)
    T(page, 274.55, 215.0, f'Epithelial + O-RADS (n={len(eo)})', FS_LAB, ha='center')
    T(page, 246.5, 406.9, 'False positive rate', FS_LAB)
    T(page, 177.2, 332.0, 'True positive rate', FS_LAB, rot=90)


def panel_G(page, ax, data):
    """Per-method AUC gain from restricting the malignant set to epithelial lineage."""
    order = data['epi']['summary'].sort_values('delta').reset_index(drop=True)
    n = len(order)
    style_axes(ax, 1.0)
    lo = min(0.0, np.floor(float(order['delta'].min()) / 0.02) * 0.02)
    hi = max(0.06, np.ceil(float(order['delta'].max()) / 0.02) * 0.02)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.58, -0.58 + (385.51 - 216.54) / 27.43)
    y = np.arange(n)
    ax.barh(y, order['delta'], height=0.6, color=[c.lower() for c in order['color']],
            edgecolor=EDGE, lw=EDGE_W)
    xt = np.round(np.arange(lo, hi + 1e-9, 0.02), 2)
    ax.set_xticks(xt)
    ax.set_yticks(y)
    ax.tick_params(axis='x', length=2.83, width=1.0)
    ax.tick_params(axis='y', length=2.83, width=1.0, left=True)
    for v in xt:
        T(page, to_page(page, ax, v, 0)[0], 396.6, f'{v:.2f}', ha='center')
    for i, r in order.iterrows():
        bx, by = to_page(page, ax, r['delta'], i)
        if r['delta'] >= 0:
            T(page, bx + 3.5, by + 1.45, f"{r['delta']:+.3f}")
        else:
            T(page, bx - 3.5, by + 1.45, f"{r['delta']:+.3f}", ha='right')
        lines = G_YLAB.get(r['method'], [r['method']])
        bw = max(adv(s) for s in lines)
        b0 = by + 2.35 - (len(lines) - 1) * 3.75
        for j, s in enumerate(lines):
            T(page, 411.0 - bw / 2, b0 + 8.4 * j, s, ha='center')
    T(page, 394.2, 215.0, 'Gain from restricting to epithelial', FS_LAB)
    T(page, 422.0, 406.9, 'ΔAUC (epithelial only - ', FS_LAB)
    T(page, 441.7, 417.7, 'all malignant)', FS_LAB)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def build(variant=None, data=None):
    if data is None:
        data = load_data(variant)
    page = xf.Page(W, H)
    page.ov = overlay(page)
    ax = {k: page.axes(*r) for k, r in RECT.items()
          if data['epi'] is not None or k not in ('F', 'G')}

    panel_A(page, ax['A'], data)
    panel_B(page, (ax['B_hl'], ax['B_sl'], ax['B_hr']), data)
    panel_C(page, (ax['C_hl'], ax['C_sl'], ax['C_hr']), data)
    panel_D(page, ax['D'], data)
    panel_E(page, ax['E'], data)
    letters = ['A', 'B', 'C', 'D', 'E']
    if data['epi'] is not None:
        panel_F(page, ax['F'], data)
        panel_G(page, ax['G'], data)
        letters += ['F', 'G']
    for k in letters:
        T(page, *LETTERS[k], k, FS_LET, bold=True)
    return page


def main(variant=None):
    _, fig = variant_info(variant)
    page = build(variant)
    stem = page.save(config.FIGURES_OUT / fig)
    print(f'wrote {stem}.pdf / .png')
    return stem


if __name__ == '__main__':
    main()
