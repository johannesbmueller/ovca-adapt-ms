"""Supplementary Figure S8, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/supplement/Supplementary_Figure_S08.ai` (artboard = page 1,
493 x 748 pt): every axes rectangle, tick, label position, font size, marker size/edge/
alpha, line width/dash and legend slot was measured from the .ai with `utils.aispec`.
Only data-derived content (confusion counts, ranked proteins, ROC curves, AUCs/CIs, n,
CA-125 scatter and its r/p/n) comes from the current caches.

Panels
  A  confusion matrix per validation cohort at P(malignant) >= 0.5
  B  every measurable protein ranked by pooled-validation AUC (dot size = completeness)
  C  ROC, MUC16 (CA-125 protein)
  D  ROC, WFDC2 (HE4 protein)
  E  ROC, CFHR3 -- the protein the .ai shows; its rank is now read from the data
     ("CFHR3 (rank N)"), since the top-ranked protein changed with the new metadata
  F  forest: ADAPT-MS vs WFDC2 vs MUC16, per cohort
  G  clinical serum CA-125 against proteomic MUC16

Data: same as `src/figS08_single_protein.py` (nbutils.figS8_inputs).

Writes config.MANUSCRIPT/figures_updated/Supplementary_Figure_S08.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS08.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.font_manager import FontProperties, findfont  # noqa: E402
from matplotlib.ft2font import FT2Font  # noqa: E402
from matplotlib._text_helpers import layout as _layout  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils import nbutils  # noqa: E402
from utils import panels_suppl as suppl  # noqa: E402
from utils.paper_utils import CA125_COL, COHORT_COLORS, METHOD_COLORS  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S08.ai'
AI_PAGE = 1
W, H = 493.208, 748.339
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

BLACK = '#000000'
INK = '#231f20'
GREY_LBL = '#6d6e71'           # top-three labels in B
CONN_GREY = '#555555'
EDGE_W = 0.25                  # dot / diamond outline (#231f20)
SPINE_LW = 0.8
TICK_LEN = 1.98
FS, FS_LAB, FS_LET = 7.0, 9.0, 7.92
SCALE = 0.661                  # the original matplotlib panels were shrunk by this factor
CC = {c: COHORT_COLORS[c] for c in COHORTS}
ADAPT_C = METHOD_COLORS['proteomics']
WFDC2_C, MUC16_C = suppl.WFDC2_COLOR, suppl.MUC16_COLOR

LETTER_XY = {'A': (11.4, 14.0), 'B': (11.4, 101.4), 'C': (11.4, 278.3),
             'D': (185.5, 278.3), 'E': (345.7, 278.3), 'F': (11.8, 432.8),
             'G': (342.5, 432.8)}

# A -- five heatmaps (no spines)
A_X0 = [35.6, 130.7, 225.79, 320.89, 415.98]
A_Y0, A_SIDE = 20.36, 52.43
A_TICK = 3.09
A_TITLE_Y, A_XT_Y, A_YT_X = 17.3, 83.9, 27.7
A_TRUE_XY = (18.2, 45.95)
A_PRED_XY = (253.1, 94.5)
A_ANN_DY = (-1.77, 4.83)       # baselines of the two annotation lines vs cell centre

# B -- protein rank
B_RECT = (36.47, 125.02, 476.45, 241.78)
B_XLIM = (-69.67, 1484.75)
B_YLIM = (0.0081, 0.9309)
B_SHADE = (0.3, 0.5)
B_SHADE_A = 0.05
B_DOT_A, B_POOL_A = 0.30, 0.55
B_XT_Y = 250.4
B_YT_R = 33.5
B_XLAB = (266.1, 258.8)
B_YLAB = (18.3, 178.25)
B_LEG = dict(col_x=(371.74, 401.22), lab_x=(376.4, 405.8), row_y=(98.28, 106.82, 115.36),
             lab_y=(100.9, 109.4, 118.0), d_coh=3.96, d_pool=4.62)
B_SIZE_LEG = dict(title=(40.3, 210.2), x=58.04, y=(216.6, 225.55, 234.5),
                  lab_x=63.2, lab_y=(219.1, 228.1, 237.0))
# annotation slots: label origin, curve start P0 and its handle P1 (absolute), and the
# curve end P3 / its handle P2 relative to the OLD dot centre (moved with the new dot)
B_SLOTS = [
    dict(org=(75.2, 102.5), p0=(73.8, 100.34), p1=(69.86, 99.29),
         p2=(61.69, 133.0), p3=(57.75, 131.95), c=(56.47, 131.61)),
    dict(org=(76.7, 109.8), p0=(75.18, 107.52), p1=(70.47, 106.19),
         p2=(65.81, 135.73), p3=(57.91, 134.04), c=(56.75, 133.39)),
    dict(org=(79.1, 116.7), p0=(77.32, 114.64), p1=(71.1, 113.4),
         p2=(67.13, 137.45), p3=(58.04, 135.44), c=(57.04, 134.58)),
]
B_MARK_SLOTS = {
    'HE4': dict(org=(83.5, 124.3), p0=(82.42, 122.07), p1=(77.51, 121.7),
                p2=(64.74, 146.45), p3=(61.62, 147.96), c=(60.43, 148.54)),
    'CA-125': dict(org=(88.1, 131.2), p0=(87.14, 128.78), p1=(81.18, 128.06),
                   p2=(67.0, 150.51), p3=(63.88, 152.02), c=(62.7, 152.6)),
}
B_LBL_GAP = 3.2

# C/D/E -- ROC
ROC_RECT = {'C': (39.02, 291.81, 153.49, 406.28), 'D': (199.23, 291.81, 313.70, 406.28),
            'E': (359.44, 291.81, 473.91, 406.28)}
ROC_TITLE_CX = {'C': 105.7, 'D': 264.85, 'E': 415.7}
ROC_TITLE_Y = (273.1, 280.8, 289.2)
ROC_XLAB_DX, ROC_XLAB_Y = 4.75, 423.3
ROC_YLAB_X = {'C': 22.5, 'D': 182.8, 'E': 343.0}
ROC_YLAB_CY = 343.0
ROC_XT_Y = 415.0
ROC_YT_R = {'C': 36.0, 'D': 196.2, 'E': 356.5}
# legend: cohort handle x0, label x, row step; pooled handle x0, label x
ROC_LEG = {'C': dict(hx=79.6, lx=86.6, px=55.6, plx=62.6, step=6.77),
           'D': dict(hx=239.81, lx=246.8, px=209.81, plx=216.8, step=6.77),
           'E': dict(hx=392.08, lx=399.1, px=372.08, plx=379.1, step=8.55)}
ROC_POOL_Y, ROC_POOL_BASE = 399.82, 402.1
ROC_HANDLE_L = 5.17
ROC_LW, ROC_POOL_LW = 1.3, 2.0
ROC_DIAG = dict(lw=0.6, dash=(2.22, 0.96), alpha=0.4)

# F -- forest
F_RECT = (68.47, 439.3, 316.24, 553.77)
F_XLIM = (0.4358, 1.10)
F_TITLE = (189.0, 435.3)
F_XLAB = (187.6, 575.7)
F_YT_R, F_YT_DY = 65.1, 2.15
F_VAL_X, F_VAL_DY = 278.5, 0.9
F_XT_Y = 562.4
F_DIAM, F_LEG_DIAM = 3.73, 4.67
F_CI_LW = 1.2
F_REF = dict(lw=0.5, dash=(1.85, 0.8), alpha=0.5, color='#808080')
F_LEG = dict(x=73.27, y=(523.38, 530.96, 538.6), lab_x=77.9, lab_y=(524.7, 532.3, 539.9))

# G -- CA-125 scatter
G_RECT = (356.89, 439.3, 476.45, 553.77)
G_XLIM = (2.7403, 5.9083)
G_YLIM = (0.8446, 4.2657)
G_TITLE = (418.9, 435.3)
G_XLAB = (419.1, 575.7)
G_YLAB = (341.3, 498.1)
G_XT_Y = 562.4
G_YT_R = 353.9
G_DOT_D, G_DOT_A = 2.29, 0.6
G_FIT = dict(lw=0.8, dash=(2.96, 1.28), alpha=0.5)
G_STAT_X, G_STAT_Y = 362.9, (448.3, 454.2, 461.1)
G_LEG = dict(x=437.65, lab_x=442.1, last_base=550.6, step=6.57, dy=-1.98)

YT_DY = 2.6          # tick-label baseline below the tick (y axes)
# x tick labels: bbox centre minus tick position, measured per panel
B_XT_DX = {1: -0.34, 2: -0.17, 3: 0.0, 4: 0.64}
ROC_XT_DX, FG_XT_DX = 0.63, -0.34
A_XT_DX, A_ANN_DX, A_YT_DY, A_TITLE_DX = 0.56, 0.7, -0.72, -0.27

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_FT = None


def adv(s, size=FS):
    """Advance width (pt) of a string in Arial, kerned as matplotlib lays it out."""
    global _FT
    if _FT is None:
        _FT = FT2Font(findfont(FontProperties(family='Arial')))
        _FT.set_size(100, 72)
    w = 0.0
    for it in _layout(s, _FT):
        w = it.x + it.ft_object.load_glyph(it.glyph_idx).linearHoriAdvance / 65536
    return w * size / 100


def text_l(page, x, y, s, size=FS, color=BLACK, **kw):
    return page.text(x, y, s, size=size, color=color, **kw)


def text_c(page, cx, y, s, size=FS, color=BLACK, **kw):
    """Centred on the advance box (as the .ai bbox), baseline y."""
    return page.text(cx - adv(s, size) / 2, y, s, size=size, color=color, **kw)


def text_r(page, rx, y, s, size=FS, color=BLACK, **kw):
    return page.text(rx - adv(s, size), y, s, size=size, color=color, **kw)


def text_v(page, x, cy, s, size=FS_LAB, color=BLACK):
    """Rotated (bottom-to-top) label: baseline at x, centred at cy."""
    return page.text(x, cy, s, size=size, ha='center', va='baseline', rotation=90,
                     rotation_mode='anchor', color=color)


def letter(page, k):
    x, y = LETTER_XY[k]
    page.text(x, y, k, size=FS_LET, weight='bold', color=BLACK)


def pline(page, x0, y0, x1, y1, **kw):
    """Line in page points (top-left origin)."""
    ln = Line2D([x0 / page.w, x1 / page.w], [1 - y0 / page.h, 1 - y1 / page.h],
                transform=page.fig.transFigure, **kw)
    page.fig.add_artist(ln)
    return ln


def pdot(page, x, y, d, face, edge=INK, lw=EDGE_W, alpha=1.0, marker='o'):
    """Marker of diameter d (pt) at page point."""
    ln = Line2D([x / page.w], [1 - y / page.h], transform=page.fig.transFigure,
                marker=marker, ls='none', ms=d, markerfacecolor=face,
                markeredgecolor=edge, markeredgewidth=lw, alpha=alpha)
    page.fig.add_artist(ln)
    return ln


class Map:
    """Data <-> page conversion for one axes rectangle."""

    def __init__(self, rect, xlim, ylim):
        self.x0, self.y0, self.x1, self.y1 = rect
        self.xlim, self.ylim = xlim, ylim

    def px(self, v):
        lo, hi = self.xlim
        return self.x0 + (v - lo) / (hi - lo) * (self.x1 - self.x0)

    def py(self, v):
        lo, hi = self.ylim
        return self.y1 - (v - lo) / (hi - lo) * (self.y1 - self.y0)


def style_axes(ax, tick_len=TICK_LEN):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
        ax.spines[s].set_capstyle('butt')
    ax.tick_params(axis='both', which='major', length=tick_len, width=SPINE_LW,
                   color=BLACK, direction='out', labelbottom=False, labelleft=False)
    ax.patch.set_alpha(0)


def tick_labels(page, m, xticks=None, xfmt=None, x_base=None,
                yticks=None, yfmt=None, y_right=None, y_dy=YT_DY, x_dx=0.0):
    """Tick labels drawn as page text: x labels advance-centred on the tick + x_dx (a
    number or a function of the label string), y labels right-aligned at y_right."""
    if xticks is not None:
        for t in xticks:
            s = xfmt(t)
            dx = x_dx(s) if callable(x_dx) else x_dx
            text_c(page, m.px(t) + dx, x_base, s)
    if yticks is not None:
        for t in yticks:
            text_r(page, y_right, m.py(t) + y_dy, yfmt(t))


def _lim(lim, vals, pad):
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    lo, hi = lim
    if len(vals) and vals.min() < lo:
        lo = vals.min() - pad
    if len(vals) and vals.max() > hi:
        hi = vals.max() + pad
    return lo, hi


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def panel_A(axes, data, page):
    """Confusion matrices (axes = list of five)."""
    import matplotlib as mpl
    from seaborn.utils import relative_luminance
    from sklearn.metrics import confusion_matrix
    cmap = mpl.colormaps['Blues']
    for i, (c, ax) in enumerate(zip(COHORTS, axes)):
        _, y, p = data['val'][c]
        cm = confusion_matrix(y, (p >= 0.5).astype(int), labels=[0, 1])
        cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        x0 = A_X0[i]
        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        for s in ax.spines.values():
            s.set_visible(False)
        for r in range(2):
            for k in range(2):
                col = cmap(cmn[r, k])
                ax.add_patch(Rectangle((k, r), 1, 1, facecolor=col, edgecolor='none'))
                tc = '#262626' if relative_luminance(col) > .408 else '#ffffff'
                cx = x0 + (k + 0.5) * A_SIDE / 2
                cy = A_Y0 + (r + 0.5) * A_SIDE / 2
                text_c(page, cx + A_ANN_DX, cy + A_ANN_DY[0], f'{cmn[r, k]:.2f}', color=tc)
                text_c(page, cx + A_ANN_DX, cy + A_ANN_DY[1], f'({cm[r, k]})', color=tc)
        ax.set_xticks([0.5, 1.5])
        ax.set_yticks([0.5, 1.5])
        ax.tick_params(length=A_TICK, width=SPINE_LW, color=BLACK, direction='out',
                       labelbottom=False, labelleft=False)
        for j, lab in enumerate(('Ben', 'Mal')):
            t = x0 + (j + 0.5) * A_SIDE / 2
            text_c(page, t + A_XT_DX, A_XT_Y, lab)
            page.text(A_YT_X + (x0 - A_X0[0]), A_Y0 + (j + 0.5) * A_SIDE / 2 + A_YT_DY, lab,
                      size=FS, ha='center', va='baseline', rotation=90,
                      rotation_mode='anchor', color=BLACK)
        text_c(page, x0 + A_SIDE / 2 + A_TITLE_DX, A_TITLE_Y, c)
    text_v(page, A_TRUE_XY[0], A_TRUE_XY[1], 'True')
    page.text(A_PRED_XY[0], A_PRED_XY[1], 'Predicted', size=FS_LAB, ha='center',
              color=BLACK)
    letter(page, 'A')


def _bezier(page, p0, p1, p2, p3, color, lw):
    verts = [(x / page.w, 1 - y / page.h) for x, y in (p0, p1, p2, p3)]
    pp = PathPatch(MPath(verts, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]),
                   transform=page.fig.transFigure, facecolor='none', edgecolor=color,
                   lw=lw, capstyle='butt')
    page.fig.add_artist(pp)


def _rank_d(compl):
    """Pooled-dot diameter (pt) for a completeness fraction."""
    return SCALE * np.sqrt(4 + np.asarray(compl) * 130)


def panel_B(ax, data, page):
    rank = data['rank']
    K = len(rank)
    xr = np.arange(1, K + 1)
    aucs = [rank['val_auc_overall'].values] + [rank[f'auc_{c}'].values for c in COHORTS
                                               if f'auc_{c}' in rank.columns]
    allv = np.concatenate(aucs)
    ylim = _lim(B_YLIM, allv, 0.03)
    xlim = _lim(B_XLIM, [1, K], 0.05 * K)
    m = Map(B_RECT, xlim, ylim)
    style_axes(ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axhspan(*B_SHADE, color='#d55e00', alpha=B_SHADE_A, lw=0, zorder=0)
    ax.axhline(0.5, color='#808080', ls=(0, (0.8, 1.32)), lw=0.8, zorder=1)
    for c in COHORTS:
        if f'auc_{c}' in rank.columns:
            ax.scatter(xr, rank[f'auc_{c}'].values, s=(2 * SCALE) ** 2, facecolor=CC[c],
                       edgecolor=INK, linewidths=EDGE_W, alpha=B_DOT_A, zorder=2)
    ax.scatter(xr, rank['val_auc_overall'].values,
               s=_rank_d(rank['completeness'].values) ** 2, facecolor='#222222',
               edgecolor='none', alpha=B_POOL_A, zorder=5)
    xt = [t for t in range(0, 1401, 200) if xlim[0] <= t <= xlim[1]]
    yt = [t for t in np.round(np.arange(0.2, 1.01, 0.2), 1) if ylim[0] <= t <= ylim[1]]
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    tick_labels(page, m, xt, lambda t: f'{t}', B_XT_Y, yt, lambda t: f'{t:.1f}', B_YT_R,
                x_dx=lambda s: B_XT_DX.get(len(s), 0.0))

    def label(slot, i, gene, k, auc, compl, color, conn_color, conn_lw, txt_color):
        cx_new, cy_new = m.px(i + 1), m.py(auc)
        ox, oy = slot['c']
        p3 = (cx_new + slot['p3'][0] - ox, cy_new + slot['p3'][1] - oy)
        p2 = (p3[0] + slot['p2'][0] - slot['p3'][0], p3[1] + slot['p2'][1] - slot['p3'][1])
        _bezier(page, slot['p0'], slot['p1'], p2, p3, conn_color, conn_lw)
        s1 = f'{gene}  #{k}'
        x, y = slot['org']
        text_l(page, x, y, s1, color=txt_color)
        text_l(page, x + adv(s1) + B_LBL_GAP, y, f'AUC {auc:.2f}, {compl:.0%} measured',
               color=txt_color)

    for i in range(min(3, K)):
        r = rank.loc[i]
        label(B_SLOTS[i], i, r['Gene'], i + 1, r['val_auc_overall'], r['completeness'],
              None, CONN_GREY, 0.7, GREY_LBL)
    for g, pid, col in [('HE4', suppl.WFDC2, WFDC2_C), ('CA-125', suppl.MUC16, MUC16_C)]:
        ix = rank.index[rank['Protein'] == pid]
        if not len(ix):
            continue
        i = ix[0]
        yv, cpl = rank.loc[i, 'val_auc_overall'], rank.loc[i, 'completeness']
        ax.scatter([i + 1], [yv], s=_rank_d(cpl) ** 2, facecolor=col, edgecolor=BLACK,
                   linewidths=0.9, zorder=7)
        label(B_MARK_SLOTS[g], i, g, i + 1, yv, cpl, col, col, 0.6, INK)

    # legends
    L = B_LEG
    entries = [(c, CC[c]) for c in COHORTS] + [('Pooled', '#222222')]
    for j, (lab, col) in enumerate(entries):
        ci, ri = divmod(j, 3)
        d = L['d_pool'] if lab == 'Pooled' else L['d_coh']
        pdot(page, L['col_x'][ci], L['row_y'][ri], d, col)
        text_l(page, L['lab_x'][ci], L['lab_y'][ri], lab)
    S = B_SIZE_LEG
    text_l(page, *S['title'], 'dot size = completeness')
    for f, yy, ly in zip((0.1, 0.5, 0.9), S['y'], S['lab_y']):
        pdot(page, S['x'], yy, SCALE * np.sqrt(4 + f * 130) / 1.6, '#222222', edge='none',
             lw=0)
        text_l(page, S['lab_x'], ly, f'{f:.0%}')
    page.text(B_XLAB[0], B_XLAB[1], 'Protein rank (by pooled-validation AUC)', size=FS_LAB,
              ha='center', color=BLACK)
    text_v(page, B_YLAB[0], B_YLAB[1], 'Benign-vs-malignant AUC')
    letter(page, 'B')
    return dict(K=K, ylim=ylim)


def _roc_panel(ax, data, page, key, pid, name):
    from sklearn.metrics import roc_auc_score, roc_curve
    val, boot, sgn = data['val'], data['boot'], data['sign_of'](pid)
    m = Map(ROC_RECT[key], (-0.02, 1.02), (-0.02, 1.02))
    style_axes(ax)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.plot([0, 1], [0, 1], color=BLACK, lw=ROC_DIAG['lw'], ls=(0, ROC_DIAG['dash']),
            alpha=ROC_DIAG['alpha'], zorder=1)
    rows, ys, ss = [], [], []
    for c in COHORTS:
        vp, y, _ = val[c]
        if pid not in vp.columns:
            continue
        xx = vp[pid].values
        ok = np.isfinite(xx)
        if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
            continue
        a = roc_auc_score(y[ok], sgn * xx[ok])
        f, t, _ = roc_curve(y[ok], sgn * xx[ok])
        ax.plot(f, t, color=CC[c], lw=ROC_LW, zorder=2, solid_joinstyle='miter')
        rows.append((CC[c], f'{c} ({a:.2f}, n={int(ok.sum())})'))
        ys.append(y[ok])
        ss.append(sgn * xx[ok])
    out = {}
    if ys:
        Y, S = np.concatenate(ys), np.concatenate(ss)
        ap, lo, hi, n = boot(Y, S)
        f, t, _ = roc_curve(Y, S)
        ax.plot(f, t, color=BLACK, lw=ROC_POOL_LW, zorder=3, solid_joinstyle='miter')
        cov = n / sum(len(val[c][1]) for c in COHORTS)
        out = dict(auc=ap, lo=lo, hi=hi, n=n, cov=cov)
        L = ROC_LEG[key]
        pline(page, L['px'], ROC_POOL_Y, L['px'] + ROC_HANDLE_L, ROC_POOL_Y, color=BLACK,
              lw=ROC_POOL_LW, solid_capstyle='projecting')
        text_l(page, L['plx'], ROC_POOL_BASE, f'Pooled ({ap:.2f} [{lo:.2f}-{hi:.2f}], n={n})')
        for j, (col, lab) in enumerate(rows[::-1]):
            base = ROC_POOL_BASE - L['step'] * (j + 1)
            yy = ROC_POOL_Y - L['step'] * (j + 1)
            pline(page, L['hx'], yy, L['hx'] + ROC_HANDLE_L, yy, color=col, lw=ROC_LW,
                  solid_capstyle='projecting')
            text_l(page, L['lx'], base, lab)
        cx = ROC_TITLE_CX[key]
        for yb, s in zip(ROC_TITLE_Y, (name, f'pooled AUC {ap:.3f}',
                                       f'measured in {cov:.0%} of samples')):
            text_c(page, cx, yb, s)
    ticks = np.round(np.arange(0, 1.01, 0.2), 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    tick_labels(page, m, ticks, lambda t: f'{t:.1f}', ROC_XT_Y, ticks, lambda t: f'{t:.1f}',
                ROC_YT_R[key], x_dx=ROC_XT_DX)
    x0, _, x1, _ = ROC_RECT[key]
    page.text((x0 + x1) / 2 + ROC_XLAB_DX, ROC_XLAB_Y, '1 - specificity', size=FS_LAB,
              ha='center', color=BLACK)
    text_v(page, ROC_YLAB_X[key], ROC_YLAB_CY, 'sensitivity')
    letter(page, key)
    return out


def panel_C(ax, data, page):
    return _roc_panel(ax, data, page, 'C', suppl.MUC16, 'MUC16 (CA-125 protein)')


def panel_D(ax, data, page):
    return _roc_panel(ax, data, page, 'D', suppl.WFDC2, 'WFDC2 (HE4 protein)')


def panel_E(ax, data, page):
    # The .ai shows CFHR3 as "rank 1"; with the current data its rank is different, so the
    # number is read from the ranking instead of being hard-coded.
    rank = data['rank']
    ix = rank.index[rank['Protein'] == suppl.CFHR3]
    rk = int(ix[0]) + 1 if len(ix) else None
    name = f'CFHR3 (rank {rk})' if rk else 'CFHR3'
    out = _roc_panel(ax, data, page, 'E', suppl.CFHR3, name)
    out['rank'] = rk
    return out


def panel_F(ax, data, page):
    val, boot, sign_of = data['val'], data['boot'], data['sign_of']
    rows = []
    for c in COHORTS:
        vp, y, p = val[c]
        a, lo, hi, n = boot(y, p)
        rows.append((f'{c} ADAPT-MS', a, lo, hi, n, ADAPT_C))
        for nm, pid, col in [('WFDC2', suppl.WFDC2, WFDC2_C), ('MUC16', suppl.MUC16, MUC16_C)]:
            if pid not in vp.columns:
                continue
            xx = vp[pid].values
            ok = np.isfinite(xx)
            a, lo, hi, n = boot(y[ok], sign_of(pid) * xx[ok])
            if np.isfinite(a):
                rows.append((f'{c} {nm}', a, lo, hi, n, col))
    N = len(rows)
    ys = np.arange(N)[::-1]
    xlim = _lim(F_XLIM, [r[2] for r in rows] + [r[3] for r in rows], 0.01)
    ylim = (-0.7, N - 1 + 0.7)
    m = Map(F_RECT, xlim, ylim)
    style_axes(ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axvline(0.5, color=F_REF['color'], lw=F_REF['lw'], ls=(0, F_REF['dash']),
               alpha=F_REF['alpha'], zorder=1)
    # value column at its .ai position, nudged right only if a CI would run into it
    val_x = max(F_VAL_X, m.px(max(r[3] for r in rows)) + 2.0)
    for yy, (lab, a, lo, hi, n, col) in zip(ys, rows):
        ax.plot([lo, hi], [yy, yy], '-', color=col, lw=F_CI_LW, zorder=4,
                solid_capstyle='butt')
        ax.plot([a], [yy], 'D', ms=F_DIAM / np.sqrt(2), markerfacecolor=col,
                markeredgecolor=INK, markeredgewidth=EDGE_W, zorder=5)
        text_l(page, val_x, m.py(yy) + F_VAL_DY, f'{a:.2f} (n={n})')
        text_r(page, F_YT_R, m.py(yy) + F_YT_DY, lab)
    ax.set_yticks(ys)
    xt = [t for t in np.round(np.arange(0.4, 1.11, 0.1), 1) if xlim[0] <= t <= xlim[1] + 1e-9]
    ax.set_xticks(xt)
    tick_labels(page, m, xt, lambda t: f'{t:.1f}', F_XT_Y, x_dx=FG_XT_DX)
    for (lab, col), yy, ly in zip([('ADAPT-MS', ADAPT_C), ('WFDC2 (HE4)', WFDC2_C),
                                   ('MUC16 (CA-125)', MUC16_C)], F_LEG['y'], F_LEG['lab_y']):
        pdot(page, F_LEG['x'], yy, F_LEG_DIAM / np.sqrt(2), col, marker='D')
        text_l(page, F_LEG['lab_x'], ly, lab)
    text_c(page, F_TITLE[0], F_TITLE[1], 'ADAPT-MS vs single proteins, per cohort')
    page.text(F_XLAB[0], F_XLAB[1], 'AUC (95% bootstrap CI)', size=FS_LAB, ha='center',
              color=BLACK)
    letter(page, 'F')
    return dict(rows=[(r[0], round(r[1], 3), r[4]) for r in rows], xlim=xlim, val_x=val_x)


def panel_G(ax, data, page):
    from scipy.stats import pearsonr
    val, meta = data['val'], data['meta']
    pts = []
    for c in COHORTS:
        if CA125_COL not in meta[c].columns or suppl.MUC16 not in val[c][0].columns:
            continue
        ca = pd.to_numeric(meta[c][CA125_COL], errors='coerce').dropna()
        mu = val[c][0][suppl.MUC16].dropna()
        idx = ca.index.intersection(mu.index)
        if len(idx) < 5:
            continue
        xv = mu.loc[idx].values
        yv = np.log10(ca.loc[idx].values + 1)
        ok = np.isfinite(xv) & np.isfinite(yv)
        pts.append((c, xv[ok], yv[ok]))
    xs = np.concatenate([p[1] for p in pts]) if pts else np.array([])
    ysv = np.concatenate([p[2] for p in pts]) if pts else np.array([])
    xlim = _lim(G_XLIM, xs, 0.1)
    ylim = _lim(G_YLIM, ysv, 0.1)
    m = Map(G_RECT, xlim, ylim)
    style_axes(ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    for c, xv, yv in pts:
        ax.scatter(xv, yv, s=G_DOT_D ** 2, facecolor=CC[c], edgecolor=INK,
                   linewidths=EDGE_W, alpha=G_DOT_A, zorder=2)
    out = {}
    if len(xs) > 5:
        r, pv = pearsonr(xs, ysv)
        z = np.polyfit(xs, ysv, 1)
        xl = np.linspace(xs.min(), xs.max(), 100)
        ax.plot(xl, np.polyval(z, xl), color=BLACK, lw=G_FIT['lw'], ls=(0, G_FIT['dash']),
                alpha=G_FIT['alpha'], zorder=3)
        for yb, s in zip(G_STAT_Y, (f'r = {r:.3f}', f'p = {pv:.1e}', f'n = {len(xs)}')):
            text_l(page, G_STAT_X, yb, s)
        out = dict(r=r, p=pv, n=len(xs))
    L = G_LEG
    for j, (c, xv, _) in enumerate(pts):
        base = L['last_base'] - L['step'] * (len(pts) - 1 - j)
        pdot(page, L['x'], base + L['dy'], G_DOT_D, CC[c], alpha=G_DOT_A)
        text_l(page, L['lab_x'], base, f'{c} (n={len(xv)})')
    xt = [t for t in np.arange(2.5, 6.01, 0.5) if xlim[0] <= t <= xlim[1]]
    yt = [t for t in np.arange(0.5, 4.51, 0.5) if ylim[0] <= t <= ylim[1]]
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    tick_labels(page, m, xt, lambda t: f'{t:.1f}', G_XT_Y, yt, lambda t: f'{t:.1f}', G_YT_R,
                x_dx=FG_XT_DX)
    text_c(page, G_TITLE[0], G_TITLE[1], 'Serum CA-125 vs proteomic MUC16')
    page.text(G_XLAB[0], G_XLAB[1], 'Proteomic MUC16 (log10)', size=FS_LAB, ha='center',
              color=BLACK)
    text_v(page, G_YLAB[0], G_YLAB[1], 'Clinical CA-125 (log10 U/mL+1)')
    letter(page, 'G')
    out['cohorts'] = [(c, len(x)) for c, x, _ in pts]
    out['xlim'], out['ylim'] = xlim, ylim
    return out


# ---------------------------------------------------------------------------
def load():
    return nbutils.figS8_inputs(config.CACHES, COHORTS, verbose=False)


def build(data=None, verbose=True):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    info = {}
    panel_A([page.axes(x0, A_Y0, x0 + A_SIDE, A_Y0 + A_SIDE) for x0 in A_X0], data, page)
    info['B'] = panel_B(page.axes(*B_RECT), data, page)
    for k, fn in (('C', panel_C), ('D', panel_D), ('E', panel_E)):
        info[k] = fn(page.axes(*ROC_RECT[k]), data, page)
    info['F'] = panel_F(page.axes(*F_RECT), data, page)
    info['G'] = panel_G(page.axes(*G_RECT), data, page)
    if verbose:
        for k, v in info.items():
            print(k, v)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S08')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
