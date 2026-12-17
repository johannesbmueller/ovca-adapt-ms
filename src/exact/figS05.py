"""Supplementary Figure S5, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/supplement/Supplementary_Figure_S05.ai` (artboard = page 1,
493 x 748 pt). Every axes rectangle, tick, label position, font size, marker size/alpha,
grid, legend and reference line was measured from the .ai with `utils.aispec`. Only the
data-derived content (metric curves, best-topn annotation, pooled ROC curves and their
AUCs) comes from the current caches.

Layout as in the .ai: metric rows A/B AUC, C/D sensitivity, E/F specificity, G/H PPV,
I/J NPV (left = Basic, right = Sequential), one shared cohort legend under the grid, and
the pooled ROC per feature count in K (Basic) and L (Sequential).

Data: the per-topn sweep pickles `config.CACHES/ADAPT_MS_V2_topn{n}_{mode}_results.pkl`
(the same values `nbutils.figS5_topn` computes). They are read from config.CACHES
directly: `nbutils.figS5_topn` routes through `prediction_source()`, which prefers
`results/predictions/` and there falls back to a stale `topn_grid_metrics.tsv`.

Writes config.MANUSCRIPT/figures_updated/Supplementary_Figure_S05.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS05.py
"""
import os
import pickle
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from utils import exactfig as xf  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S05.ai'
AI_PAGE = 1
W, H = 493.208, 748.339

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
TOPN_GRID = [5, 20, 50, 75, 100, 125, 150, 200]
COL = {'Val1': '#0072b2', 'Val2': '#56b4e9', 'Val3': '#009e73', 'Val4': '#e69f00',
       'ValRP': '#cc79a7'}
BLACK = '#000000'
EDGE_C = '#231f20'
GRID_C, GRID_A, GRID_LW = '#b0b0b0', 0.3, 0.4
SPINE_LW, TICK_LEN, TICK_W = 0.8, 1.66, 0.8
MINOR_LEN, MINOR_W = 1.11, 0.6
LINE_LW, LINE_A, MEAN_LW = 1.4, 0.85, 2.0
MARK_D, MARK_EW = 3.88, 0.25                    # cohort marker diameter / outline
BEST_C, BEST_A, BEST_LW = '#888888', 0.7, 0.8   # dotted best-topn line
ANN_C = '#444444'
FS_TICK, FS_XTICK, FS_YLAB, FS_TITLE = 7.0, 7.2, 9.0, 9.0
FS_XLAB, FS_LEG, FS_LET = 8.86, 9.97, 9.0
FS_ROCLEG, FS_LET_ROC = 8.31, 11.08

# Metric grid: columns (x0, x1) and row tops; every spine box is 82.62 pt high
COL_X = {'basic': (31.53, 140.77), 'oracle': (178.45, 287.69)}
ROW_TOP = [23.96, 126.13, 228.31, 330.49, 432.66]
ROW_H = 82.62
METRICS = [('AUC', 'AUC', 'A', 'B'), ('Sens', 'Sensitivity', 'C', 'D'),
           ('Spec', 'Specificity', 'E', 'F'), ('PPV', 'PPV', 'G', 'H'),
           ('NPV', 'NPV', 'I', 'J')]
YLIM = {'AUC': (0.55, 0.90)}                    # others (0, 1.05)
YTICKS = {'AUC': np.round(np.arange(0.55, 0.901, 0.05), 2)}
XLIM = (5 / 40 ** 0.05, 200 * 40 ** 0.05)       # matplotlib's 5 % log margin
MINOR = [6, 7, 8, 9, 30, 40, 60, 70, 80, 90]
YLAB_RIGHT = {'basic': 28.2, 'oracle': 174.6}   # right edge of y tick labels
YLAB_DY = 2.4                                   # tick-label baseline below its tick
# The .ai has the "0.0" of C and D nudged right/down by hand
ZERO_NUDGE = {'C': (20.5, 215.2), 'D': (166.8, 215.2)}
YLAB_ORIGIN = {'AUC': (13.4, 76.1), 'Sensitivity': (15.5, 192.4),
               'Specificity': (15.5, 294.6), 'PPV': (15.5, 381.8), 'NPV': (15.5, 484.2)}
LETTER_XY = {'A': (5.5, 24.3), 'B': (152.4, 24.3), 'C': (5.5, 126.5), 'D': (152.4, 126.5),
             'E': (5.6, 228.6), 'F': (154.7, 232.6), 'G': (5.3, 330.8), 'H': (152.4, 330.8),
             'I': (6.7, 433.0), 'J': (152.9, 433.0)}
TITLE = {'basic': ('Basic classifier', 20.1), 'oracle': ('Sequential classifier', 20.1)}
XLAB = {'basic': (32.9, 541.9), 'oracle': (179.9, 541.9)}
BEST_RIGHT = {'basic': 135.2, 'oracle': 283.1}  # right edge of the best-topn note
BEST_DY = (-11.18, -4.08)                       # its two baselines relative to the bottom

# Shared cohort legend under the grid: handle start x, text origin x, line length, y
LEG_X = [61.59, 96.5, 131.41, 166.33, 201.24, 239.15]
LEG_TXT_X = [69.3, 103.8, 138.4, 174.0, 208.5, 248.4]
LEG_LEN, LEG_Y, LEG_TXT_Y = 6.98, 554.25, 557.3
LEG_MARK_D = 4.43

# Pooled ROC panels
ROC_RECT = {'K': (325.38, 62.7, 483.77, 221.1), 'L': (325.38, 318.15, 483.77, 476.54)}
ROC_MODE = {'K': 'basic', 'L': 'oracle'}
ROC_LW = 1.4
DIAG_LW, DIAG_A = 0.6, 0.4
ROC_XT = {'K': (324.3, 230.1), 'L': (323.3, 484.5)}          # first x label origin
ROC_YT = {'K': (322.3, 220.8), 'L': (322.3, 476.3)}          # right edge, '0.0' baseline
ROC_STEP = 30.46
ROC_TITLE = {'K': [('Pooled ROC by feature count', 343.4, 50.9), ('Basic classifier', 372.3, 60.9)],
             'L': [('Pooled ROC by feature count', 341.2, 307.3),
                   ('Sequential classifier', 366.8, 316.3)]}
ROC_XLAB = {'K': (364.1, 238.9), 'L': (364.1, 492.3)}
ROC_YLAB = {'K': (307.7, 180.2), 'L': (307.7, 435.7)}
ROC_LET = {'K': (295.2, 63.3), 'L': (301.5, 318.7)}
# legend: handle x0 per column, handle length, first-row handle y, row step, text dx/dy
ROC_LEG = {'K': ((343.61, 417.24), 188.12), 'L': ((340.81, 414.44), 444.02)}
ROC_LEG_LEN, ROC_LEG_STEP = 6.23, 8.95
ROC_LEG_TXT = {'K': (354.8, 426.3), 'L': (352.0, 423.5)}
ROC_LEG_TXT_DY = 2.58


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load():
    """metrics[mode][cohort|'Mean'][metric] over TOPN_GRID, and pooled (y, p) per topn."""
    metrics, pooled = {}, {}
    keys = COHORTS + ['Mean']
    for mode in ('basic', 'oracle'):
        metrics[mode] = {c: {m[0]: [] for m in METRICS} for c in keys}
        pooled[mode] = {}
        for n in TOPN_GRID:
            f = config.CACHES / f'ADAPT_MS_V2_topn{n}_{mode}_results.pkl'
            with open(f, 'rb') as fh:
                d = pickle.load(fh)
            per = {m[0]: [] for m in METRICS}
            for met in d['all_metrics']:
                c = met['Dataset']
                if c not in COHORTS:
                    continue
                tp, tn, fp, fn = met['TP'], met['TN'], met['FP'], met['FN']
                vals = {'AUC': met.get('AUC', np.nan),
                        'Sens': tp / (tp + fn) if tp + fn else np.nan,
                        'Spec': tn / (tn + fp) if tn + fp else np.nan,
                        'PPV': tp / (tp + fp) if tp + fp else np.nan,
                        'NPV': tn / (tn + fn) if tn + fn else np.nan}
                for m in per:
                    metrics[mode][c][m].append(vals[m])
                    per[m].append(vals[m])
            for m in per:
                metrics[mode]['Mean'][m].append(float(np.nanmean(per[m])))
            r = d['all_results']
            y = np.concatenate([1 - r[c]['true_label_encoded'].values for c in COHORTS if c in r])
            p = np.concatenate([1 - r[c]['probability'].values for c in COHORTS if c in r])
            pooled[mode][n] = (y, p)
    return dict(metrics=metrics, pooled=pooled)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _style_axes(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
    ax.tick_params(axis='both', which='major', length=TICK_LEN, width=TICK_W, color=BLACK,
                   direction='out', labelleft=False, labelbottom=False)
    ax.tick_params(axis='both', which='minor', length=MINOR_LEN, width=MINOR_W, color=BLACK,
                   direction='out', labelleft=False, labelbottom=False)
    ax.patch.set_alpha(0)


def _metric_panel(ax, page, data, mode, row, metric, pretty, letter):
    x0, x1 = COL_X[mode]
    top = ROW_TOP[row]
    bottom = top + ROW_H
    M = data['metrics'][mode]
    _style_axes(ax)

    for c in COHORTS:
        ax.plot(TOPN_GRID, M[c][metric], '-', color=COL[c], lw=LINE_LW, alpha=LINE_A,
                marker='o', markersize=MARK_D, markerfacecolor=COL[c],
                markeredgecolor=EDGE_C, markeredgewidth=MARK_EW, zorder=3, clip_on=False)
    ax.plot(TOPN_GRID, M['Mean'][metric], '-', color=BLACK, lw=MEAN_LW, zorder=4,
            clip_on=False)

    ax.set_xscale('log')
    ax.set_xlim(*XLIM)
    ax.set_xticks(TOPN_GRID)
    ax.set_xticks(MINOR, minor=True)
    lo, hi = YLIM.get(metric, (0.0, 1.05))
    yt = YTICKS.get(metric, np.round(np.arange(0, 1.01, 0.2), 1))
    # New data outside the .ai's range: widen to the next tick, the same for both columns
    vals = np.concatenate([np.asarray(data['metrics'][md][c][metric], float)
                           for md in COL_X for c in COHORTS])
    vals = vals[np.isfinite(vals)]
    step = yt[1] - yt[0]
    if len(vals) and vals.max() > hi + 0.005:
        hi = min(np.ceil(vals.max() / step - 1e-9) * step, 1.0 if metric == 'AUC' else 1.05)
    if len(vals) and vals.min() < lo - 0.005:
        lo = max(np.floor(vals.min() / step + 1e-9) * step, 0.0)
    yt = np.round(np.arange(yt[0] - step * np.ceil((yt[0] - lo) / step - 1e-9),
                            hi + 1e-9, step), 2)
    yt = [t for t in yt if lo - 1e-9 <= t <= hi + 1e-9 and t <= 1.0 + 1e-9]
    ax.set_ylim(lo, hi)
    ax.set_yticks(yt)
    ax.grid(True, which='major', color=GRID_C, alpha=GRID_A, lw=GRID_LW)
    ax.set_axisbelow(True)

    if metric == 'AUC':
        mean = np.array(M['Mean']['AUC'])
        best = int(np.nanargmax(mean))
        ax.axvline(TOPN_GRID[best], color=BEST_C, ls=':', lw=BEST_LW, alpha=BEST_A, zorder=2)
        for dy, s in zip(BEST_DY, (f'best topn={TOPN_GRID[best]}', f'AUC={mean[best]:.3f}')):
            page.text(BEST_RIGHT[mode], bottom + dy, s, size=FS_TICK, ha='right', color=ANN_C)

    # tick labels (placed at the .ai's positions)
    to_y = lambda v: top + (hi - v) / (hi - lo) * ROW_H  # noqa: E731
    for v in yt:
        s = f'{v:.2f}' if metric == 'AUC' else f'{v:.1f}'
        if v == 0 and letter in ZERO_NUDGE:
            page.text(*ZERO_NUDGE[letter], s, size=FS_TICK, color=BLACK)
        else:
            page.text(YLAB_RIGHT[mode], to_y(v) + YLAB_DY, s, size=FS_TICK, ha='right',
                      color=BLACK)
    lx0, lx1 = np.log(XLIM[0]), np.log(XLIM[1])
    for t in TOPN_GRID:
        xt = x0 + (np.log(t) - lx0) / (lx1 - lx0) * (x1 - x0)
        n = len(str(t))
        page.text(xt + 0.01 - 2.07 * (n - 1), bottom + 11.02 + 2.1 * (n - 1), str(t),
                  size=FS_XTICK, rotation=45, rotation_mode='anchor', color=BLACK)

    if mode == 'basic':
        page.text(*YLAB_ORIGIN[pretty], pretty, size=FS_YLAB, weight='bold', rotation=90,
                  rotation_mode='anchor', color=BLACK)
    if row == 0:
        s, yb = TITLE[mode]
        page.text((x0 + x1) / 2, yb, s, size=FS_TITLE, ha='center', color=BLACK)
    if row == len(ROW_TOP) - 1:
        page.text(*XLAB[mode], 'top n (per-split top features)', size=FS_XLAB, color=BLACK)
    page.text(*LETTER_XY[letter], letter, size=FS_LET, weight='bold', color=BLACK)


def _roc_panel(ax, page, data, key):
    from sklearn.metrics import roc_auc_score, roc_curve
    mode = ROC_MODE[key]
    _style_axes(ax)
    ax.plot([0, 1], [0, 1], '--', color=BLACK, lw=DIAG_LW, alpha=DIAG_A, zorder=1)
    cmap = plt.get_cmap('viridis')
    aucs = []
    for i, n in enumerate(TOPN_GRID):
        y, p = data['pooled'][mode][n]
        ok = np.isfinite(y) & np.isfinite(p)
        fpr, tpr, _ = roc_curve(y[ok], p[ok])
        aucs.append(roc_auc_score(y[ok], p[ok]))
        ax.plot(fpr, tpr, lw=ROC_LW, color=cmap(i / (len(TOPN_GRID) - 1)), zorder=2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ticks = np.round(np.arange(0, 1.01, 0.2), 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    xx, xy = ROC_XT[key]
    yr, yy = ROC_YT[key]
    for i, v in enumerate(ticks):
        page.text(xx + ROC_STEP * i, xy, f'{v:.1f}', size=FS_TICK, color=BLACK)
        page.text(yr, yy - ROC_STEP * i, f'{v:.1f}', size=FS_TICK, ha='right', color=BLACK)
    for s, x, yb in ROC_TITLE[key]:
        page.text(x, yb, s, size=FS_TITLE, color=BLACK)
    page.text(*ROC_XLAB[key], 'False positive rate', size=FS_YLAB, color=BLACK)
    page.text(*ROC_YLAB[key], 'True positive rate', size=FS_YLAB, rotation=90,
              rotation_mode='anchor', color=BLACK)
    page.text(*ROC_LET[key], key, size=FS_LET_ROC, weight='bold', color=BLACK)

    # legend: two columns of four, handle + "top n N (AUC)"
    (hx0, hx1), hy = ROC_LEG[key]
    tx0, tx1 = ROC_LEG_TXT[key]
    for i, (n, auc) in enumerate(zip(TOPN_GRID, aucs)):
        colm, r = divmod(i, 4)
        hx, tx = (hx0, tx0) if colm == 0 else (hx1, tx1)
        y = hy + ROC_LEG_STEP * r
        _page_line(page, hx, hx + ROC_LEG_LEN, y, cmap(i / (len(TOPN_GRID) - 1)), ROC_LW)
        page.text(tx, y + ROC_LEG_TXT_DY, f'top n {n} ({auc:.3f})', size=FS_ROCLEG,
                  color=BLACK)
    return aucs


def _page_line(page, x0, x1, y, color, lw, **kw):
    page.fig.add_artist(Line2D([x0 / page.w, x1 / page.w], [1 - y / page.h] * 2,
                               transform=page.fig.transFigure, color=color, lw=lw,
                               solid_capstyle='butt', **kw))


def _legend(page):
    for x, tx, c in zip(LEG_X, LEG_TXT_X, COHORTS + ['Mean']):
        if c == 'Mean':
            _page_line(page, x, x + LEG_LEN, LEG_Y, BLACK, MEAN_LW)
        else:
            _page_line(page, x, x + LEG_LEN, LEG_Y, COL[c], LINE_LW)
            page.fig.add_artist(Line2D([(x + LEG_LEN / 2) / page.w], [1 - LEG_Y / page.h],
                                       transform=page.fig.transFigure, ls='none', marker='o',
                                       markersize=LEG_MARK_D, markerfacecolor=COL[c],
                                       markeredgecolor=EDGE_C, markeredgewidth=MARK_EW))
        page.text(tx, LEG_TXT_Y, c, size=FS_LEG, color=BLACK)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def _make_metric(row, mode):
    metric, pretty, lb, ls = METRICS[row]
    letter = lb if mode == 'basic' else ls

    def panel(ax, data, page):
        _metric_panel(ax, page, data, mode, row, metric, pretty, letter)
    panel.__name__ = f'panel_{letter}'
    return letter, panel


PANELS = dict(_make_metric(r, m) for r in range(len(METRICS)) for m in ('basic', 'oracle'))
panel_A, panel_B = PANELS['A'], PANELS['B']
panel_C, panel_D = PANELS['C'], PANELS['D']
panel_E, panel_F = PANELS['E'], PANELS['F']
panel_G, panel_H = PANELS['G'], PANELS['H']
panel_I, panel_J = PANELS['I'], PANELS['J']


def panel_K(ax, data, page):
    return _roc_panel(ax, page, data, 'K')


def panel_L(ax, data, page):
    return _roc_panel(ax, page, data, 'L')


def _rect(letter):
    for row, (_, _, lb, ls) in enumerate(METRICS):
        if letter in (lb, ls):
            x0, x1 = COL_X['basic' if letter == lb else 'oracle']
            return (x0, ROW_TOP[row], x1, ROW_TOP[row] + ROW_H)
    return ROC_RECT[letter]


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    for key, fn in PANELS.items():
        fn(page.axes(*_rect(key)), data, page)
    for key, fn in (('K', panel_K), ('L', panel_L)):
        fn(page.axes(*_rect(key)), data, page)
    _legend(page)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S05')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
