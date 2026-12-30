"""Figure 3, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/figures/Figure3.ai` (final artboard = page index 2,
533.9 x 781.5 pt). Every axes rectangle, tick, label position, font size, marker size,
outline, opacity, line width/dash and legend position of panels B-F was measured from
the .ai with `utils.aispec`; only data-derived content (curves, CIs, AUC / I^2 values,
histograms, feature usage points and their gene labels) comes from the current caches.

Panel A is the author's schematic (data-independent) and is copied verbatim, as vector
art, from the .ai page into the output PDF (same clip regions as `_F3A` in
`src/assemble_figures.py`); the PNG is re-rendered from that PDF.

Data: same as `src/fig03_classification.py` (nbutils.fig3_inputs on config.CACHES).
OVCA_VARIANT=noMtO (or covfilt) selects the alternative analysis exactly as that script
does; the output stem then becomes Figure3_<suffix>, same layout.

Writes config.MANUSCRIPT/figures_updated/Figure3[_<suffix>].{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/fig3.py
      OVCA_VARIANT=noMtO PYTHONIOENCODING=utf-8 python src/exact/fig3.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np
import pandas as pd  # noqa: E402
import fitz  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MultipleLocator, MaxNLocator  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils import nbutils  # noqa: E402
from utils.paper_utils import CA125_COL, METHOD_COLORS, POOLED_COLORS  # noqa: E402
from utils.variant_utils import VARIANTS  # noqa: E402

warnings.filterwarnings('ignore')

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

# Alternative analysis, if requested -- identical to src/fig03_classification.py.
_VARIANT = os.environ.get('OVCA_VARIANT', '').strip()
SUFFIX = VARIANTS[_VARIANT]['suffix'] if _VARIANT in VARIANTS else ''
STEM = f'Figure3_{SUFFIX}' if SUFFIX else 'Figure3'

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.FIGURES / 'Figure3.ai'
AI_PAGE = 2
W, H = 533.858, 781.484
# Panel A artwork copied 1:1: main block + two strips that skip the .ai's own B/C letters
A_CLIPS = [(0, 0, 534, 199), (40, 199, 250, 210), (275, 199, 534, 210)]
AI_A = config.FIGURES / 'Figure3_a.ai'          # panel A without the Sequential box
A_NEW_CLIP = (40, 8, 500, 180)                   # art bbox 45.4-488.1 x 14.7-173.0
A_NEW_DX, A_NEW_DY = 5.734, 15.3                 # x matches Figure3.ai; centred vertically

BLACK = '#000000'
EDGE = '#231f20'                 # marker / bar outlines
VAL_C = '#333333'                # forest AUC values
LEADER_C = '#999999'
COL_MAL, COL_BEN = POOLED_COLORS['Malignant'], POOLED_COLORS['Benign']
SPINE_LW, TICK_LEN = 0.8, 3.5
FS_TICK, FS_LAB, FS_LET = 7.0, 9.0, 9.0
EDGE_W = 0.25
K = 1.17                         # the author scaled the panel art by ~1.17 (markers)

# Spine boxes
RECT = {
    'B': (30.64, 217.79, 240.71, 427.86),
    'C': (297.67, 211.23, 507.73, 427.94),
    'D': (30.79, 458.80, 240.85, 650.29),
    'E': (297.33, 458.80, 374.48, 650.29),
    'F': (413.69, 458.80, 510.23, 650.29),
}
LETTER_XY = {'B': (5.6, 210.2), 'C': (260.3, 210.2), 'D': (5.6, 457.7),
             'E': (260.6, 457.7), 'F': (394.0, 457.7)}
# axis-label baseline origins (x label: left origin; y label: rotated, origin = bottom)
XLAB = {'B': ('False positive rate', 99.2, 448.3), 'C': ('AUC-ROC', 381.7, 448.3),
        'D': ('Predicted probability (malignant)', 68.8, 670.8),
        'E': ('Proteins used / sample', 293.2, 670.8),
        'F': ('Feature usage (%)', 425.7, 670.8)}
YLAB = {'B': ('True positive rate', 11.0, 358.8), 'D': ('Count', 12.0, 570.1),
        'E': ('Samples', 275.5, 571.6), 'F': ('Mean per-sample coefficient', 388.1, 609.5)}
# tick labels: x-label baseline, x-label centre offset vs tick, y-label right edge offset
# vs left spine, y-label baseline offset vs tick
XT_BASE = {'B': 438.3, 'C': 438.4, 'D': 660.7, 'E': 660.7, 'F': 660.7}
XT_DX = {'B': -0.82, 'C': -0.80, 'D': 0.18, 'E': -0.28, 'F': 0.0}
YT_DR = {'B': -4.91, 'D': -4.90, 'E': -5.24, 'F': -5.26}
YT_DY = {'B': 1.88, 'D': 1.91, 'E': 2.51, 'F': 2.53}


def _adv(s, size):
    """Advance width (pt) of a string in Arial (= Helvetica metrics)."""
    n_minus = s.count('−')
    return (fitz.get_text_length(s.replace('−', ''), fontname='helv', fontsize=size)
            + n_minus * 0.584 * size)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _style_axes(ax, left=True):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
    ax.spines['left'].set_visible(left)
    ax.tick_params(axis='both', which='major', length=TICK_LEN, width=SPINE_LW,
                   color=BLACK, direction='out', labelbottom=False, labelleft=False)
    ax.tick_params(axis='both', which='minor', length=0)
    ax.patch.set_alpha(0)


def _px(ax, key, v, axis):
    x0, y0, x1, y1 = RECT[key]
    if axis == 'x':
        a, b = ax.get_xlim()
        return x0 + (v - a) / (b - a) * (x1 - x0)
    a, b = ax.get_ylim()
    return y1 - (v - a) / (b - a) * (y1 - y0)


def _fmt(v, nd):
    s = f'{v:.{nd}f}'
    return s.replace('-', '−')


def _xticklabels(ax, page, key, nd):
    a, b = ax.get_xlim()
    for t in ax.get_xticks():
        if a - 1e-9 <= t <= b + 1e-9:
            s = _fmt(t, nd)
            x = _px(ax, key, t, 'x') + XT_DX[key] - _adv(s, FS_TICK) / 2
            page.text(x, XT_BASE[key], s, size=FS_TICK, color=BLACK)


def _yticklabels(ax, page, key, nd):
    a, b = ax.get_ylim()
    for t in ax.get_yticks():
        if a - 1e-9 <= t <= b + 1e-9:
            s = _fmt(t, nd)
            x = RECT[key][0] + YT_DR[key] - _adv(s, FS_TICK)
            page.text(x, _px(ax, key, t, 'y') + YT_DY[key], s, size=FS_TICK, color=BLACK)


def _labels(page, key):
    s, x, y = XLAB[key]
    page.text(x, y, s, size=FS_LAB, color=BLACK)
    if key in YLAB:
        s, x, y = YLAB[key]
        page.text(x, y, s, size=FS_LAB, color=BLACK, rotation=90, rotation_mode='anchor')
    lx, ly = LETTER_XY[key]
    page.text(lx, ly, key, size=FS_LET, weight='bold', color=BLACK)


def _fig_line(page, xs, ys, **kw):
    """A line in page points (figure coordinates)."""
    page.fig.add_artist(Line2D([x / page.w for x in xs], [1 - y / page.h for y in ys],
                               transform=page.fig.transFigure, **kw))


def _dash(on, off, lw):
    """Absolute dash pattern (pt) for a line of width lw (matplotlib scales by lw)."""
    return (0, (on / lw, off / lw))


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def panel_B(ax, data, page):
    """Mean ROC per configuration, pooled CA-125, discovery cross-validation."""
    from sklearn.metrics import roc_auc_score, roc_curve
    from utils.paper_utils import delong_auc_var, random_effects_auc

    methods, ca125_data, discovery_cv = data['methods'], data['ca125_data'], data['discovery_cv']
    _style_axes(ax)
    ax.plot([0, 1], [0, 1], color=BLACK, ls='--', lw=0.6, alpha=0.4, zorder=1)
    mean_fpr = np.linspace(0, 1, 100)
    legend = []                                    # (label, colour, lw, ls)
    for key in reversed(['Oracle', 'Clinical', 'Predicted', 'Basic']):   # oracle drawn last
        if key not in methods:
            continue
        mi = methods[key]
        tprs = []
        for c in COHORTS:
            r = mi['results'][c]
            fpr, tpr, _ = roc_curve(1 - r['true_label_encoded'].values,
                                    1 - r['probability'].values)
            t = np.interp(mean_fpr, fpr, tpr)
            t[0] = 0.0
            tprs.append(t)
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        auc = mi.get('re', {}).get('auc') or np.mean([m['AUC'] for m in mi['metrics']])
        name = {'Seq.': 'Sequential', config.PRIMARY_SHORT: config.PRIMARY_NAME}.get(
            mi['short'], mi['short'])
        ax.plot(mean_fpr, mean_tpr, color=mi['color'], lw=1.8, zorder=3,
                solid_capstyle='round', solid_joinstyle='round')
        legend.append((f'{name} ({auc:.3f})', mi['color'], 1.8, '-'))
        if key in ('Clinical', 'Oracle'):
            sd = np.std(tprs, axis=0)
            ax.fill_between(mean_fpr, np.maximum(mean_tpr - sd, 0),
                            np.minimum(mean_tpr + sd, 1), facecolor=mi['color'],
                            edgecolor=mi['color'], linewidth=1.0, alpha=0.08, zorder=2)

    if ca125_data:
        y = np.concatenate([1 - d['y_true'] for d in ca125_data.values()])
        s = np.concatenate([d['ca125_vals'] for d in ca125_data.values()])
        if len(np.unique(y)) >= 2 and np.all(np.isfinite(s)):
            fpr, tpr, _ = roc_curve(y, s)
            ls = _dash(2, 2, 1.5)
            ax.plot(fpr, tpr, color=METHOD_COLORS['ca125'], lw=1.5, ls=ls, zorder=3,
                    dash_capstyle='round', dash_joinstyle='round')
            legend.append((f'CA-125 ({roc_auc_score(y, s):.3f})', METHOD_COLORS['ca125'],
                           1.5, ls))

    if discovery_cv is not None and len(discovery_cv):
        cv = discovery_cv[discovery_cv['mode'] == config.PRIMARY_MODE]
        if len(cv):
            fpr, tpr, _ = roc_curve(cv['y_mal'].values, cv['p_mal'].values)
            a, v = zip(*(delong_auc_var(g['y_mal'].values, g['p_mal'].values)
                         for _, g in cv.groupby('fold')))
            re = random_effects_auc(list(a), list(v))
            ls = _dash(2, 2, 1.6)
            ax.plot(fpr, tpr, color='#666666', lw=1.6, ls=ls, zorder=3,
                    dash_capstyle='round', dash_joinstyle='round')
            legend.append((f'Discovery 5-fold \ncross-validation ({re["auc"]:.3f})',
                           '#666666', 1.6, ls))

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ticks = np.round(np.arange(0, 1.01, 0.2), 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    _xticklabels(ax, page, 'B', 1)
    _yticklabels(ax, page, 'B', 1)

    # legend, hand-placed in the .ai: handles 124.29-138.42, rows 11.46 pt apart
    for i, (lab, col, lw, ls) in enumerate(legend):
        yr = 371.33 + 11.46 * i
        _fig_line(page, [124.29, 138.42], [yr, yr], color=col, lw=lw, ls=ls,
                  solid_capstyle='projecting', dash_capstyle='round')
        for j, line in enumerate(lab.split('\n')):
            page.text(140.7, yr + 1.92 + 8.4 * j, line, size=FS_TICK, color=BLACK)
    _labels(page, 'B')


def panel_C(ax, data, page):
    """Forest plot: bootstrap CI per cohort, random-effects summary with I^2."""
    rows, notes = data['forest_rows'], data['forest_notes']
    _style_axes(ax)
    n = len(rows)
    y_pos = np.arange(n)[::-1]
    lo_x = 0.40
    amin = min(min(r[1] for r in rows), 0.40)
    if amin < 0.40 + 0.01:                          # new data reach left of the .ai range
        lo_x = min(0.40, np.floor((amin - 0.02) / 0.05) * 0.05)
    ax.set_xlim(lo_x, 1.08)
    ax.set_ylim(-0.7, n - 1 + 0.455)
    for i, (label, auc, lo, hi, nn, color, marker) in enumerate(rows):
        y = y_pos[i]
        ms = 6 * K if marker == 'D' else 5 * K
        ax.plot(auc, y, marker=marker, color=color, markersize=ms, markeredgecolor=EDGE,
                markeredgewidth=EDGE_W, zorder=3, clip_on=False)
        ax.hlines(y, lo, hi, colors=color, linewidth=1.2, zorder=2, capstyle='round')
    ax.axvline(0.5, ls=':', lw=0.6, color='#808080', alpha=0.5, zorder=1)
    ax.set_yticks([])
    ax.set_xticks([t for t in np.round(np.arange(0.4, 1.001, 0.1), 1) if t >= lo_x - 1e-9])
    _xticklabels(ax, page, 'C', 1)

    lab_r = 264.0 + _adv('Val1 Seq.', FS_TICK)      # right edge of the row labels
    for i, (label, auc, lo, hi, nn, color, marker) in enumerate(rows):
        yp = _px(ax, 'C', y_pos[i], 'y')
        page.text(lab_r - _adv(label, FS_TICK), yp + 2.96, label, size=FS_TICK, color=BLACK)
        note = f'  {notes[label]}' if label in notes else ''
        xv = _px(ax, 'C', min(hi, ax.get_xlim()[1]), 'x') + 2.49
        page.text(xv, yp + 1.86, f'{auc:.3f}{note}', size=FS_TICK, color=VAL_C)
    _labels(page, 'C')


def panel_D(ax, data, page):
    """Predicted-probability histograms by true class (counts; co-author request 2026-12-30)."""
    _style_axes(ax)
    bins = np.linspace(0, 1, 25)
    kw = dict(bins=bins, density=False, alpha=0.55, edgecolor=EDGE, linewidth=EDGE_W)
    ax.hist(data['prob_mal'], color=COL_MAL, **kw)
    ax.hist(data['prob_ben'], color=COL_BEN, **kw)
    ax.axvline(0.5, color=BLACK, ls=_dash(2, 2, 1.0), lw=1.0, dash_capstyle='round')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)                             # autoscale top (5 % margin) as in .ai
    ax.set_xticks(np.round(np.arange(0, 1.01, 0.2), 1))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 5, 10], integer=True))
    _xticklabels(ax, page, 'D', 1)
    _yticklabels(ax, page, 'D', 0)

    # legend (hand-placed): two patches + threshold line
    for yc, col in ((465.54, COL_MAL), (475.54, COL_BEN)):
        page.fig.add_artist(Rectangle(
            (39.06 / page.w, 1 - (yc + 2.45) / page.h), 9.81 / page.w, 4.9 / page.h,
            transform=page.fig.transFigure, facecolor=col, edgecolor=EDGE,
            linewidth=EDGE_W, alpha=0.55))
    _fig_line(page, [39.06, 48.87], [485.63, 485.63], color=BLACK, lw=1.0,
              ls=_dash(2, 2, 1.0), dash_capstyle='round')
    for yb, s in ((468.0, 'Malignant'), (478.0, 'Benign'), (488.1, 'Threshold (0.5)')):
        page.text(52.4, yb, s, size=FS_TICK, color=BLACK)
    _labels(page, 'D')


def panel_E(ax, data, page):
    """Proteins used per validation sample."""
    feats = data['e_summary']['feats_per_sample']
    _style_axes(ax)
    ax.hist(feats, bins=18, color='#0072B2', alpha=0.8, edgecolor=EDGE, linewidth=EDGE_W)
    ax.axvline(int(np.median(feats)), color=BLACK, ls=_dash(2, 2, 1.0), lw=1.0,
               dash_capstyle='round')
    ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10], integer=True))
    _xticklabels(ax, page, 'E', 0)
    _yticklabels(ax, page, 'E', 0)
    _labels(page, 'E')


def panel_F(ax, data, page):
    """Feature usage against mean per-sample ElasticNet coefficient."""
    pe = data['panel_e']
    _style_axes(ax)
    uc, mc, amc = (pe['usage_pct'].values, pe['mean_coef'].values,
                   pe['abs_mean_coef'].values)
    ax.scatter(uc, mc, s=(amc / (amc.max() + 1e-9) * 55 + 4) * K ** 2,
               c=np.where(mc < 0, COL_MAL, COL_BEN), alpha=0.65, edgecolors=EDGE,
               linewidth=EDGE_W, zorder=3)
    ax.axhline(0, lw=0.5, color='#808080', alpha=0.5, zorder=1)
    ax.margins(0.05)
    ax.autoscale_view()
    ax.xaxis.set_major_locator(MultipleLocator(50))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    _xticklabels(ax, page, 'F', 0)
    _yticklabels(ax, page, 'F', 1)

    # gene labels: 7 pt italic, grey leaders, de-collided (the author hand-placed them)
    # 8 per direction (co-author request 2026-12-22: more labels on both classes)
    top = pd.concat([pe[pe.mean_coef < 0].nlargest(8, 'abs_mean_coef'),
                     pe[pe.mean_coef >= 0].nlargest(8, 'abs_mean_coef')])
    texts = []
    for _, r in top.iterrows():
        right = r['usage_pct'] > 60                    # crowded right edge: label to the left
        texts.append(ax.text(r['usage_pct'] + (-4 if right else 4), r['mean_coef'],
                             r['Gene'], fontsize=FS_TICK, fontstyle='italic', color=BLACK,
                             ha='right' if right else 'left', va='center', zorder=5))
    try:
        from adjustText import adjust_text
        adjust_text(texts, x=uc, y=mc, ax=ax, expand=(1.15, 1.35), max_move=(25, 25),
                    only_move={'text': 'xy', 'static': 'xy', 'explode': 'xy', 'pull': 'xy'})
    except ImportError:
        pass
    _f_finish_labels(ax, page, top, texts)

    # legend (hand-placed above the axes)
    for yc, col in ((449.52, COL_MAL), (457.84, COL_BEN)):
        page.fig.add_artist(Line2D([443.45 / page.w], [1 - yc / page.h], marker='o',
                                   ls='none', markersize=5 * K, markerfacecolor=col,
                                   markeredgecolor=EDGE, markeredgewidth=EDGE_W,
                                   transform=page.fig.transFigure))
    page.text(450.5, 451.6, 'Malignant-assoc.', size=FS_TICK, color=BLACK)
    page.text(450.5, 459.9, 'Benign-assoc.', size=FS_TICK, color=BLACK)
    _labels(page, 'F')


F_LEGEND_BOTTOM = 463.0          # page y below which gene labels must stay (legend above)


def _f_finish_labels(ax, page, top, texts):
    """Keep labels off the hand-placed legend, then draw grey leaders (0.4 pt, round)."""
    fig = page.fig
    r = fig.canvas.get_renderer()
    sc = fig.dpi / 72.0                                # display px per pt
    to_page = lambda X, Y: (X / sc, page.h - Y / sc)  # noqa: E731
    for t in texts:
        bb = t.get_window_extent(r)
        top_y = page.h - bb.y1 / sc
        if top_y < F_LEGEND_BOTTOM and bb.x1 / sc > 436:
            dy = (F_LEGEND_BOTTOM - top_y) * sc
            x, y = ax.transData.transform(t.get_position())
            t.set_position(ax.transData.inverted().transform((x, y - dy)))
    for (_, row), t in zip(top.iterrows(), texts):
        bb = t.get_window_extent(r)
        px, py = ax.transData.transform((row['usage_pct'], row['mean_coef']))
        qx = min(max(px, bb.x0), bb.x1)
        qy = min(max(py, bb.y0), bb.y1)
        d = np.hypot(qx - px, qy - py) / sc
        if d > 5:                                      # label clearly away from its dot
            (x0, y0), (x1, y1) = to_page(qx, qy), to_page(px, py)
            f = 2.0 / d                                # stop 2 pt short of the dot centre
            x1, y1 = x1 - (x1 - x0) * f, y1 - (y1 - y0) * f
            _fig_line(page, [x0, x1], [y0, y1], color=LEADER_C, lw=0.4,
                      solid_capstyle='round', zorder=4)


PANELS = dict(B=panel_B, C=panel_C, D=panel_D, E=panel_E, F=panel_F)


def load():
    return nbutils.fig3_inputs(config.CACHES, COHORTS, CA125_COL, verbose=False,
                               suffix=SUFFIX)


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    for key, fn in PANELS.items():
        fn(page.axes(*RECT[key]), data, page)
    return page


def _paste_panel_A(pdf, png, dpi=300):
    """Copy the author's schematic (panel A) from the .ai onto the saved page."""
    doc = fitz.open(str(pdf))
    src = fitz.open(str(AI))
    page = doc[0]
    if AI_A.exists():
        # 2026-12-30: schematic without the Sequential box, from the author's Figure3_a.ai
        # (same scale as Figure3.ai, A4 artboard). Letter 'A' still from Figure3.ai.
        r = fitz.Rect(0, 0, 20, 25)
        page.show_pdf_page(r, src, AI_PAGE, clip=r, keep_proportion=True)
        a = fitz.open(str(AI_A))
        c = fitz.Rect(A_NEW_CLIP)
        page.show_pdf_page(c + (A_NEW_DX, A_NEW_DY, A_NEW_DX, A_NEW_DY), a, 0, clip=c,
                           keep_proportion=True)
        a.close()
    else:
        for c in A_CLIPS:
            r = fitz.Rect(c)
            page.show_pdf_page(r, src, AI_PAGE, clip=r, keep_proportion=True)
    tmp = pdf.with_name(pdf.stem + '._tmp.pdf')
    doc.save(str(tmp), deflate=True, garbage=3)
    page.get_pixmap(dpi=dpi, alpha=False).save(str(png))
    doc.close()
    src.close()
    os.replace(tmp, pdf)


def main():
    if SUFFIX:
        print(f'ALTERNATIVE ANALYSIS: {VARIANTS[_VARIANT]["title"]}')
    page = build()
    stem = page.save(config.FIGURES_OUT / STEM)
    _paste_panel_A(stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
