"""Supplementary Figure S11, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/supplement/Supplementary_Figure_S11.ai` (artboard = page 1,
493 x 748 pt, upper ~450 pt used): five subgroup-AUC forests (A-E) and the STIC bar panel
(F). Axes rectangles, ticks, label positions, font sizes, marker/cap sizes, reference
lines and their alphas were measured from the .ai with `utils.aispec`. Only data-derived
content (rows, AUCs/CIs, n, STIC bars, n in the F title) comes from the current caches.

Row spacing follows matplotlib's 5 % y-margin inside the fixed spine box, as in the .ai,
so a panel with fewer rows spreads them out exactly as the curated version would.
The x-range is 0.4-1.05 as in the .ai unless a point estimate falls below 0.4, in which
case the lower limit is extended to the next 0.1 below it.

Data: same as `src/figS11_confounders_subgroups.py` (nbutils.figS11_inputs).

Writes config.MANUSCRIPT/figures_updated/Supplementary_Figure_S11.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS11.py
"""
import contextlib
import io
import os
import re
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils import nbutils  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S11.ai'
AI_PAGE = 1
W, H = 493.208, 748.339
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

BLACK = '#000000'
GREY_N = '#444444'
CCOL = {'Val1': '#0072b2', 'Val2': '#56b4e9', 'Val3': '#009e73', 'Val4': '#e69f00',
        'ValRP': '#cc79a7'}
POOLED_C, STAGE_C, STIC_C = '#222222', '#d55e00', '#888888'
SPINE_LW, TICK_LEN = 0.8, 1.9
FS_TICK, FS_LAB, FS_N, FS_LET = 7.0, 9.0, 5.0, 9.0
MARKER_D, MARKER_EW, ERR_LW, CAP_LEN = 3.1, 1.0, 1.0, 2.5
REF05 = dict(color='#808080', lw=0.6, ls=(0, (0.6, 0.99)))
REF08 = dict(color='#222222', lw=0.6, ls=(0, (2.22, 0.96)), alpha=0.4)
F_REF = dict(color=BLACK, lw=0.7, ls=(0, (2.59, 1.12)), alpha=0.6)
BAR_A, BAR_EW, BAR_H = 0.75, 0.5, 0.8

RECT = {
    'A': (71.28, 12.47, 234.56, 121.36), 'B': (319.87, 12.47, 483.15, 121.36),
    'C': (71.28, 161.24, 234.56, 270.13), 'D': (319.87, 161.24, 483.15, 270.13),
    'E': (71.28, 320.02, 234.56, 428.90), 'F': (319.87, 320.02, 483.15, 428.90),
}
TITLE = {'A': 'Menopausal status', 'B': 'Mutation carrier status',
         'C': 'Age 50-70 subgroup vs full cohort', 'D': 'BMI subgroup (<25 vs >=25)',
         'E': 'Epithelial carcinoma by FIGO stage'}
# Hand-placed in the .ai (not centred on the axes): left x, baseline
TITLE_XY = {'A': (111.8, 8.7), 'B': (355.7, 8.7), 'C': (91.3, 157.5),
            'D': (346.9, 157.5), 'E': (84.1, 316.3)}
XLAB_XY = {'A': (108.9, 139.6), 'B': (357.5, 139.6), 'C': (108.9, 288.4),
           'D': (357.5, 288.4), 'E': (108.9, 447.1), 'F': (359.0, 447.1)}
F_TITLE_Y = (304.6, 314.4)
LETTER_XY = {'A': (4.3, 11.3), 'B': (252.9, 11.3), 'C': (4.3, 160.1),
             'D': (252.9, 160.1), 'E': (4.3, 318.9), 'F': (252.9, 318.9)}
YTL_RIGHT = {'A': 67.8, 'B': 315.8, 'C': 67.8, 'D': 315.8, 'E': 67.8, 'F': 315.3}
YTL_DY = 2.58             # row label baseline below the row centre
N_DY = 1.18               # n= label baseline below the row centre
VAL_DY = 1.09             # F value label baseline below the bar centre
XTL_DY, XTL_DX = 8.24, -0.15   # x tick label baseline below the spine, centre offset
XLIM = (0.4, 1.05)
F_XLIM = (0.0, 1.15)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _style_axes(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
    ax.tick_params(axis='both', which='major', length=TICK_LEN, width=SPINE_LW,
                   color=BLACK, direction='out', labelbottom=False, labelleft=False)
    ax.minorticks_off()
    ax.patch.set_alpha(0)


def _to_page(ax, page, x, y):
    px, py = ax.transData.transform((x, y))
    return px / page.fig.dpi * 72, page.h - py / page.fig.dpi * 72


def _set_rows(ax, n):
    span = max(n - 1, 1)
    ax.set_ylim(-0.05 * span, (n - 1) + 0.05 * span)
    ax.set_yticks(np.arange(n))


def _xticks(ax, page, key, ticks, fmt='{:.1f}'):
    ax.set_xticks(ticks)
    y1 = RECT[key][3]
    for t in ticks:
        px, _ = _to_page(ax, page, t, 0)
        page.text(px + XTL_DX, y1 + XTL_DY, fmt.format(t), size=FS_TICK, ha='center',
                  color=BLACK)


def _row_labels(ax, page, key, labels):
    n = len(labels)
    for i, lab in enumerate(labels):
        _, py = _to_page(ax, page, 0, n - 1 - i)
        page.text(YTL_RIGHT[key], py + YTL_DY, lab, size=FS_TICK, ha='right', color=BLACK)


def _frame(page, key, title=None):
    if title is not None:
        page.text(*TITLE_XY[key], title, size=FS_LAB, color=BLACK)
    xl = 'Predicted P(Malignant)' if key == 'F' else 'AUC (95% bootstrap CI)'
    page.text(*XLAB_XY[key], xl, size=FS_LAB, color=BLACK)
    page.text(*LETTER_XY[key], key, size=FS_LET, weight='bold', color=BLACK)


def _forest(ax, page, key, rows):
    """rows = [(label, auc, lo, hi, n, colour)], top to bottom."""
    _style_axes(ax)
    n = len(rows)
    _set_rows(ax, n)
    aucs = [r[1] for r in rows if np.isfinite(r[1])]
    lo_lim = XLIM[0]
    if aucs and min(aucs) < XLIM[0]:
        lo_lim = np.floor((min(aucs) - 0.02) * 10) / 10
    ax.set_xlim(lo_lim, XLIM[1])
    for i, (label, auc, lo, hi, nn, color) in enumerate(rows):
        y = n - 1 - i
        if not np.isfinite(auc):
            ax.text(0.72, y, f'(n={nn} or 1 class)', ha='center', va='center',
                    fontsize=FS_N, color=STIC_C, style='italic')
            continue
        ax.errorbar(auc, y, xerr=[[auc - lo], [hi - auc]], fmt='o', color=color,
                    markersize=MARKER_D, markeredgewidth=MARKER_EW, elinewidth=ERR_LW,
                    capsize=CAP_LEN / 2, capthick=ERR_LW, lw=ERR_LW)
        _, py = _to_page(ax, page, 0, y)
        px, _ = _to_page(ax, page, 1.02, 0)
        page.text(px, py + N_DY, f' n={nn}', size=FS_N, color=GREY_N)
    ax.axvline(0.5, **REF05)
    ax.axvline(0.8, **REF08)
    ticks = np.round(np.arange(np.ceil(lo_lim * 10) / 10, 1.0001, 0.1), 1)
    _xticks(ax, page, key, ticks)
    _row_labels(ax, page, key, [r[0] for r in rows])
    _frame(page, key, TITLE[key])


def _two_arm_rows(get, panel, tags):
    rows = []
    for c in COHORTS:
        for tag in tags:
            info = get(panel, c, tag)
            if info is not None:
                rows.append((f'{c} · {tag}', info['auc'], info['lo'], info['hi'],
                             int(info['n']), CCOL.get(c, STIC_C)))
    return rows


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def panel_A(ax, data, page):
    _forest(ax, page, 'A', _two_arm_rows(data['get'], 'A', ['Post-meno', 'Pre-meno']))


def panel_B(ax, data, page):
    _forest(ax, page, 'B', _two_arm_rows(data['get'], 'B', ['BRCA+/Lynch+', 'Non-carrier']))


def panel_C(ax, data, page):
    get = data['get']
    rows = []
    for c in COHORTS:
        for panel, tag, suffix in [('REF', 'Full cohort', 'full'),
                                   ('C', 'Age 50-70', 'age 50-70')]:
            info = get(panel, c, tag)
            if info is not None:
                rows.append((f'{c} · {suffix}', info['auc'], info['lo'], info['hi'],
                             int(info['n']), CCOL.get(c, STIC_C)))
    _forest(ax, page, 'C', rows)


def panel_D(ax, data, page):
    _forest(ax, page, 'D', _two_arm_rows(data['get'], 'D', ['BMI<25', 'BMI>=25']))


def panel_E(ax, data, page):
    get, table = data['get'], data['table']
    rows = []
    pooled = get('E', 'Within-cohort', 'Epithelial carcinoma, all stages')
    if pooled is not None:
        rows.append((f"All stages ({int(pooled['n_mal'])})", pooled['auc'], pooled['lo'], pooled['hi'],
                     int(pooled['n']), POOLED_C))
    for st in ['I', 'II', 'III', 'IV']:
        info = get('E', 'Within-cohort', f'Stage {st} vs all Benign')
        if info is None:
            rows.append((f'Stage {st} vs Benign', np.nan, np.nan, np.nan, 0, STAGE_C))
        else:
            rows.append((f"Stage {st} (n_mal={int(info['n_mal'])})", info['auc'],
                         info['lo'], info['hi'], int(info['n']), STAGE_C))
    s = table[(table['panel'] == 'E') & (table['label'].str.startswith('STIC'))]
    if len(s):
        i = s.iloc[0]
        rows.append((f"STIC (n_mal={int(i['n_mal'])})", i['auc'], i['lo'], i['hi'],
                     int(i['n']), STIC_C))
    _forest(ax, page, 'E', rows)


def _stic_label(rec):
    """'Val1: P11 H7' -- cohort, plate and well, as in the curated figure."""
    m = re.search(r'_(P\d+)_([A-P])0*(\d+)_', str(rec['sample']))
    return f"{rec['cohort']}: {m.group(1)} {m.group(2)}{m.group(3)}" if m else rec['cohort']


def panel_F(ax, data, page):
    recs = data['stic']
    _style_axes(ax)
    x0, _, x1, _ = RECT['F']
    _frame(page, 'F')
    if not recs:
        ax.set_axis_off()
        page.text((x0 + x1) / 2, 375, 'No STIC samples found', size=FS_LAB, ha='center')
        return
    n = len(recs)
    for i, r in enumerate(recs):
        ax.barh(n - 1 - i, r['p_mal'], height=BAR_H, color=STAGE_C, alpha=BAR_A,
                edgecolor=BLACK, linewidth=BAR_EW)
    # bar extent +-0.4 plus matplotlib's 5 % margin
    lo, hi = -BAR_H / 2, n - 1 + BAR_H / 2
    pad = 0.05 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_yticks(np.arange(n))
    ax.set_xlim(*F_XLIM)
    ax.axvline(0.5, **F_REF)
    _xticks(ax, page, 'F', np.round(np.arange(0, 1.0001, 0.2), 1))
    _row_labels(ax, page, 'F', [_stic_label(r) for r in recs])
    for i, r in enumerate(recs):
        px, py = _to_page(ax, page, r['p_mal'] + 0.02, n - 1 - i)
        page.text(px, py + VAL_DY, f"{r['p_mal']:.3f}", size=FS_TICK, color=BLACK)
    cx = (x0 + x1) / 2
    page.text(cx, F_TITLE_Y[0], f'STIC pre-invasive samples (n={n})', size=FS_LAB,
              ha='center', color=BLACK)
    page.text(cx, F_TITLE_Y[1], '(all labeled malignant — challenging cases)',
              size=FS_LAB, ha='center', color=BLACK)


PANELS = dict(A=panel_A, B=panel_B, C=panel_C, D=panel_D, E=panel_E, F=panel_F)


def load():
    with contextlib.redirect_stdout(io.StringIO()):
        table, get, stic = nbutils.figS11_inputs(config.CACHES, COHORTS, verbose=False)
    return dict(table=table, get=get, stic=stic)


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    for key, fn in PANELS.items():
        fn(page.axes(*RECT[key]), data, page)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S10')   # renumbered 2026-12-17
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
