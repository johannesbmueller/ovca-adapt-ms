"""MERGED INTO SUPPLEMENTARY FIGURE S9 (2026-12-17; panels D-G there). Former Supplementary Figure S10, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/supplement/Supplementary_Figure_S10.ai` (page 0, 493 x 748 pt).
Every axes rectangle, tick, label position, font size, line/marker style, opacity, the
heatmap cell grid, colour bar, bar geometry and the table grid were measured from the
.ai with `utils.aispec`. Only data-derived content changes (availability fractions and
counts, cohort n, histology counts, curves, thresholds, calibration bins, table values).

  A  feature availability by cohort (heatmap)   B  histology composition (stacked bars)
  C  decision curve      D  sensitivity / specificity vs threshold
  E  calibration         F  metrics at fixed thresholds (table)

C-F reuse the generic drawers of `src/exact/figS09.py` with S10's measured geometry.

Data: as `src/figS10_clinical_utility_orads.py` (feature_availability on the discovery +
aligned validation tables; nbutils.fig4_epithelial_inputs; nbutils.figS10_inputs).

Writes config.MANUSCRIPT/figures_updated/Supplementary_Figure_S10.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS10.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib as mpl  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils import nbutils  # noqa: E402
from utils.paper_utils import (load_discovery_data, load_validation_metadata,  # noqa: E402
                               feature_availability, METHOD_COLORS, POOLED_COLORS,
                               OKABE_ITO, COUNT_CMAP)
import figS09 as s9  # noqa: E402

warnings.filterwarnings('ignore')

AI = config.SUPPLEMENT / 'Supplementary_Figure_S10.ai'
AI_PAGE = 0
W, H = 493.208, 748.339
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
LABEL = 'ADAPT-MS + O-RADS'
COLOR = METHOD_COLORS['prot_orads']
BLACK, INK = '#000000', '#231f20'
FS = 7.0

# ---------------------------------------------------------------------------
# A -- availability heatmap
# ---------------------------------------------------------------------------
A_RECT = (92.64, 45.43, 272.71, 208.77)
A_CB = (278.56, 45.43, 286.72, 208.77)
A_LETTER = (15.76, 36.67)
A_TITLE = (125.43, 39.43)
A_SPINE_LW = 1.0
A_ROWLAB_X = 91.6            # right edge of the row labels
A_ROWLAB_DY = 2.51           # baseline below the row centre
A_COLLAB_B = (217.28, 224.86)
A_CELL_DY = (-1.36, 6.0)     # baselines of "pct" / "count" relative to the cell centre
A_CB_TICK = (3.0, 1.0)       # colour-bar tick length / width
A_CB_TL = (293.22, 2.15)     # colour-bar tick labels: left x, baseline below tick
A_CB_LAB = (310.68, 155.45)  # "Fraction of samples" baseline origin (rotated)
# The builder drew cell text at 5.3 pt and column labels at 6.5 pt, centred; the author
# enlarged both to 7 pt keeping each line's LEFT edge. Reproduce that anchor.
A_CELL_FS0, A_COL_FS0 = 5.3, 6.5

# ---------------------------------------------------------------------------
# B -- histology composition
# ---------------------------------------------------------------------------
B_RECT = (378.47, 39.73, 463.4, 208.69)
B_LETTER = (344.79, 36.67)
B_XLIM = (-0.575, 3.485)     # bar centres at 390.50 + 20.92 i
B_BAR_W = 0.634              # 13.26 pt
B_SPINE_LW = 1.0
B_XTICK, B_YTICK = 2.83, 1.33
B_XTL_B = 219.54
B_YTL = (2.97, 2.36)         # right edge left of spine, baseline below tick
B_YLAB = (360.61, 137.18)
B_LEG = dict(sq_x=(380.79, 384.40), sq_h=3.82, tx=387.57, base=(48.69, 56.66, 64.55))
B_LAB_DY = 1.47              # in-bar count baseline below the segment centre
B_SMALL = 7.0                # segments shorter than this (pt) get their count above the bar
B_ABOVE_DY = 1.84
HIST_ORDER = ['benign', 'epithelial', 'non-epithelial', 'other-malignant']
HIST_COL = {'benign': POOLED_COLORS['Benign'], 'epithelial': POOLED_COLORS['Malignant'],
            'non-epithelial': OKABE_ITO['purple'], 'other-malignant': OKABE_ITO['grey']}

# ---------------------------------------------------------------------------
# C-F -- S9 drawers, S10 geometry
# ---------------------------------------------------------------------------
GEO = {
    'C': dict(rect=(42.75, 242.06, 225.41, 429.41), letter=(15.76, 235.66),
              xlab=(65.55, 450.14), ylab=(16.88, 355.08),
              xtl_dy=9.51, ytl_dx=4.55, ytl_dy=2.51, hide_xtl=(0.8,),
              leg_x=(147.81, 156.21), leg_y=(249.66, 258.14, 266.62), leg_tx=159.21,
              leg_tb=(251.75, 260.24, 268.72), leg_fs=6.0),
    'D': dict(rect=(298.48, 242.06, 481.14, 429.41), letter=(276.56, 235.66),
              xlab=(323.79, 450.14), ylab=(275.02, 342.83),
              xtl_dy=9.51, ytl_dx=4.48, ytl_dy=2.51,
              t05=(386.69, 239.09),
              youden=((2.49, 418.01), (3.51, 424.83)), sens95=((3.45, 418.01), (13.07, 424.83)),
              leg_x=(440.92, 449.32), leg_y=(413.66, 422.30), leg_tx=452.32,
              leg_tb=(415.76, 424.40), leg_fs=7.0),
    'E': dict(rect=(42.75, 466.05, 225.41, 648.72), letter=(15.76, 460.03),
              xlab=(76.67, 669.45), ylab=(16.88, 614.56),
              xtl_dy=9.51, ytl_dx=4.55, ytl_dy=2.51,
              frame=(145.41, 626.95, 222.41, 645.72),
              leg_x=(147.81, 156.21), leg_y=(631.55, 640.03), leg_tx=159.21,
              leg_tb=(633.65, 642.13), leg_fs=6.0),
    'F': dict(letter=(276.56, 457.32),
              xe=(288.48, 328.92, 359.36, 389.81, 420.25, 450.70, 481.14),
              y0=486.19, rh=27.478, col0_dx=1.0, base_dy=1.82),
}


def _bare(ax, lw):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(lw)
        ax.spines[s].set_color(BLACK)
        ax.spines[s].set_capstyle('projecting')
    ax.patch.set_alpha(0)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def panel_A(ax, data, page, ov, letter='A'):
    av = data['avail']
    frac, cnt, mods, cohorts, ns = (av['frac'], av['cnt'], av['mods'], av['cohorts'],
                                    av['ns'])
    nr, nc = frac.shape
    ax.imshow(frac, cmap=COUNT_CMAP, vmin=0, vmax=1, aspect='auto', interpolation='nearest',
              extent=(-0.5, nc - 0.5, nr - 0.5, -0.5))
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr - 0.5, -0.5)
    _bare(ax, A_SPINE_LW)
    ax.set_xticks([])
    ax.set_yticks([])
    x0, y0, x1, y1 = A_RECT
    cw, rh = (x1 - x0) / nc, (y1 - y0) / nr
    for i in range(nr):
        cy = y0 + (i + 0.5) * rh
        page.text(A_ROWLAB_X, cy + A_ROWLAB_DY, mods[i][0], size=FS, ha='right', color=BLACK)
        for j in range(nc):
            cx = x0 + (j + 0.5) * cw
            v = frac[i, j]
            col = 'white' if v > 0.55 else '#333333'
            for s, dy in ((f'{v * 100:.0f}%', A_CELL_DY[0]), (f'{cnt[i, j]}', A_CELL_DY[1])):
                page.text(cx - s9._w(s, A_CELL_FS0) / 2, cy + dy, s, size=FS, color=col)
    for j, c in enumerate(cohorts):
        cx = x0 + (j + 0.5) * cw
        for s, b in ((c, A_COLLAB_B[0]), (f'(n={ns[c]})', A_COLLAB_B[1])):
            page.text(cx - s9._w(s, A_COL_FS0) / 2, b, s, size=FS, color=BLACK)
    page.text(*A_TITLE, 'Feature availability by cohort', size=9.0, color=BLACK)
    page.text(*A_LETTER, letter, size=9.0, weight='bold', color=BLACK)

    # colour bar
    cax = page.axes(*A_CB)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=mpl.colormaps[COUNT_CMAP],
                                   norm=mpl.colors.Normalize(0, 1), orientation='vertical')
    cb.outline.set_linewidth(1.0)
    cb.outline.set_edgecolor(BLACK)
    cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cax.tick_params(length=A_CB_TICK[0], width=A_CB_TICK[1], color=BLACK, labelright=False,
                    direction='out')
    cy0, cy1 = A_CB[3], A_CB[1]
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        page.text(A_CB_TL[0], cy0 + v * (cy1 - cy0) + A_CB_TL[1], f'{v:.1f}', size=FS,
                  color=BLACK)
    page.text(*A_CB_LAB, 'Fraction of samples', size=9.0, color=BLACK, rotation=90,
              rotation_mode='anchor')


def panel_B(ax, data, page, ov):
    m, cohorts = data['epi_m'], data['epi_cohorts']
    comp = m.groupby(['cohort', 'hist']).size().unstack(fill_value=0).reindex(cohorts)
    comp = comp.fillna(0)
    _bare(ax, B_SPINE_LW)
    ax.tick_params(axis='x', length=B_XTICK, width=1.0, color=BLACK, labelbottom=False)
    ax.tick_params(axis='y', length=B_YTICK, width=1.0, color=BLACK, labelleft=False)
    present = [h for h in HIST_ORDER if h in comp.columns]
    tot = comp[present].sum(axis=1).values
    top = tot.max() * 1.05                            # matplotlib's default 5 % margin
    # The curated legend sits top-left above the Val1/Val2 bars. With other counts those
    # bars can reach into it; then raise the y-limit just enough to clear it (2 pt gap).
    x0, y0, x1, y1 = B_RECT
    leg_r = B_LEG['tx'] + max(s9._w(h, FS) for h in present)
    leg_b = B_LEG['base'][len(present) - 1] + 2.0
    for i in range(len(cohorts)):
        bl = x0 + (i - B_BAR_W / 2 - B_XLIM[0]) / (B_XLIM[1] - B_XLIM[0]) * (x1 - x0)
        if bl < leg_r:
            top = max(top, tot[i] * (y1 - y0) / (y1 - leg_b))
    ylim = (0, top)
    ax.set_xlim(*B_XLIM)
    ax.set_ylim(*ylim)
    xs = np.arange(len(cohorts))
    x0, y0, x1, y1 = B_RECT

    def px(v):
        return x0 + (v - B_XLIM[0]) / (B_XLIM[1] - B_XLIM[0]) * (x1 - x0)

    def py(v):
        return y1 - v / ylim[1] * (y1 - y0)

    bottom = np.zeros(len(cohorts))
    for h in present:
        v = comp[h].values.astype(float)
        ax.bar(xs, v, bottom=bottom, width=B_BAR_W, color=HIST_COL[h], edgecolor=INK,
               lw=0.25)
        for i, (vi, bi) in enumerate(zip(v, bottom)):
            if vi <= 0:
                continue
            seg_top, seg_bot = py(bi + vi), py(bi)
            if seg_bot - seg_top < B_SMALL:            # curated: tiny segment -> above bar
                if bi + vi >= tot[i] - 1e-9:
                    page.text(px(i), py(tot[i]) - B_ABOVE_DY, str(int(vi)), size=FS,
                              ha='center', color=INK)
                continue
            col = '#333333' if h == 'other-malignant' else 'white'
            page.text(px(i), (seg_top + seg_bot) / 2 + B_LAB_DY, str(int(vi)), size=FS,
                      ha='center', color=col)
        bottom += v
    ax.set_xticks(xs)
    yt = s9._auto_ticks(*ylim)
    ax.set_yticks(yt)
    for i, c in enumerate(cohorts):
        page.text(px(i), B_XTL_B, c, size=FS, ha='center', color=BLACK)
    for v in yt:
        page.text(x0 - B_YTL[0], py(v) + B_YTL[1], f'{v:g}', size=FS, ha='right', color=BLACK)
    page.text(*B_YLAB, 'Samples', size=9.0, color=BLACK, rotation=90, rotation_mode='anchor')
    sx0, sx1 = B_LEG['sq_x']
    step = B_LEG['base'][1] - B_LEG['base'][0]
    for k, h in enumerate(present):
        b = B_LEG['base'][k] if k < len(B_LEG['base']) else B_LEG['base'][-1] + step * (k - 2)
        ov.add_patch(Rectangle((sx0, b - B_LEG['sq_h']), sx1 - sx0, B_LEG['sq_h'],
                               facecolor=HIST_COL[h], edgecolor=INK, lw=0.25))
        page.text(B_LEG['tx'], b, h, size=FS, color=BLACK)
    page.text(*B_LETTER, 'B', size=9.0, weight='bold', color=BLACK)
    print('  [B] composition:', comp[present].astype(int).to_dict('index'))


def panel_C(ax, data, page, ov):
    s9.panel_dca(ax, *data['yp'], page, ov, GEO['C'], 'B', color=COLOR, label=LABEL)


def panel_D(ax, data, page, ov):
    s9.panel_sens_spec(ax, *data['yp'], page, ov, GEO['D'], 'C')


def panel_E(ax, data, page, ov):
    s9.panel_calibration(ax, *data['yp'], page, ov, GEO['E'], 'E', color=COLOR, label=LABEL)


def panel_F(ax, data, page, ov):
    s9.panel_table(*data['yp'], page, ov, GEO['F'], 'D')


# ---------------------------------------------------------------------------
def load():
    prot_disc, meta_disc, _ = load_discovery_data()
    aligned = config.ALIGNED_METADATA
    val_prot = {c: pd.read_csv(aligned / f'OvCa_{c}_prot_aligned.txt', sep='\t', index_col=0)
                for c in COHORTS}
    val_meta = {c: load_validation_metadata(c) for c in COHORTS}
    avail = feature_availability(prot_disc, meta_disc, val_prot, val_meta, COHORTS)
    epi = nbutils.fig4_epithelial_inputs(config.CACHES, verbose=False)
    yp = nbutils.figS10_inputs(config.CACHES, COHORTS)
    return dict(avail=avail, epi_m=epi['m'], epi_cohorts=epi['cohorts'], yp=yp)


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    ov = s9.overlay(page)
    panel_A(page.axes(*A_RECT), data, page, ov)
    # B (histology composition) and E (calibration) dropped 2026-12-17 as duplicates of
    # Figure 5 A/B and Supplementary Figure S12 C; the remaining panels are lettered A-D
    panel_C(page.axes(*GEO['C']['rect']), data, page, ov)
    panel_D(page.axes(*GEO['D']['rect']), data, page, ov)
    panel_F(None, data, page, ov)
    return page


def main():
    # 2026-12-17: S10 was merged into Supplementary Figure S9 (panels D-G); its page is drawn
    # by src/exact/figS09.py, which imports the drawers and geometry from this module.
    import figS09
    return figS09.main()


if __name__ == '__main__':
    main()
