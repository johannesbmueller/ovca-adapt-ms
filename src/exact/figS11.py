"""Supplementary Figure S11 -- clinical utility of ADAPT-MS (A-C) and ADAPT-MS + O-RADS (D-F),
feature availability (G) -- drawn at final size from the curated Illustrator files.

Panel geometry replicates the curated Illustrator file
`manuscript/supplement/Supplementary_Figure_S09.ai` (named for its original number;
artboard = page 1, 493 x 748 pt; the O-RADS half comes from `Supplementary_Figure_S10.ai`
via `src/exact/figS11_orads.py`): axes rectangles, ticks, tick-label / axis-label / legend positions, line
widths, dash patterns, opacities, marker sizes and the table's cell grid were measured
from the .ai with `utils.aispec`. Only data-derived content (curves, Youden / 95%-sens
thresholds, calibration points and bin n, table values, the DCA y-range) comes from the
current caches.

The panel drawers are generic (geometry passed in as a dict) because the O-RADS row repeats
them with the geometry measured from the former S10 page -- `src/exact/figS11_orads.py`
imports them from here, and `build` below imports that module's geometry and data.

Data: as `src/figS11_clinical_utility.py` (nbutils.figS11_inputs, primary classifier, pooled
over Val1-Val4 + ValRP) and `src/figS11_clinical_utility_orads.py`.

Writes config.FIGURES_OUT/Supplementary_Figure_S11.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS11.py
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling figS11_orads
import config  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import AutoLocator, ScalarFormatter  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils import nbutils  # noqa: E402
from utils.panels_suppl import sens_spec_sweep  # noqa: E402
from utils.paper_utils import (decision_curve_analysis, calibration_curve,  # noqa: E402
                               METHOD_COLORS, OKABE_ITO)

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Style measured from the .ai (shared with the O-RADS half)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S09.ai'
AI_PAGE = 1
W, H = 493.208, 748.339
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

BLACK = '#000000'
GREY = '#808080'
SPINE_LW, TICK_LEN, TICK_W = 0.8, 3.0, 0.8
FS_TICK, FS_LAB, FS_LET = 7.0, 9.0, 9.0
FS_TBL = 6.5
VERM, BLUE = OKABE_ITO['vermillion'], OKABE_ITO['blue']      # #d55e00 / #0072b2
GREEN, ORANGE = OKABE_ITO['green'], OKABE_ITO['orange']      # #009e73 / #e69f00

_FP = FontProperties(family='Arial')
_FPB = FontProperties(family='Arial', weight='bold')


def _w(s, size, bold=False):
    """Advance width of a string in Arial at `size` pt."""
    return TextPath((0, 0), s, size=size, prop=_FPB if bold else _FP).get_extents().width


# ---------------------------------------------------------------------------
# Geometry of the ADAPT-MS half (points, top-left origin). The O-RADS half passes its own dicts.
# ---------------------------------------------------------------------------
GEO = {
    'A': dict(rect=(34.05, 21.38, 216.72, 213.14), letter=(14.13, 14.64),
              xlab=(55.85, 236.87), ylab=(13.18, 137.61),
              xtl_dy=9.58, ytl_dx=4.55, ytl_dy=2.5, hide_xtl=(),
              leg_x=(169.29, 177.69), leg_y=(28.98, 37.47, 45.95), leg_tx=180.69,
              leg_tb=(31.08, 39.57, 48.06), leg_fs=7.0),
    'B': dict(rect=(289.78, 21.38, 472.45, 213.14), letter=(267.86, 14.64),
              xlab=(314.1, 236.87), ylab=(268.95, 126.71),
              xtl_dy=9.58, ytl_dx=4.48, ytl_dy=2.5,
              t05=(373.77, 17.33),
              youden=((2.47, 202.5), (5.48, 209.88)), sens95=((2.97, 202.5), (10.57, 209.88)),
              leg_x=(428.02, 436.42), leg_y=(119.08, 127.72), leg_tx=439.42,
              leg_tb=(121.18, 129.82), leg_fs=7.0),   # moved up 2026-12-17: Youden at t=0.85
    'C': dict(rect=(34.05, 266.97, 216.72, 449.64), letter=(12.13, 262.68),
              xlab=(67.0, 473.37), ylab=(13.18, 416.49),
              xtl_dy=9.58, ytl_dx=5.55, ytl_dy=2.5,
              frame=(149.44, 427.87, 213.72, 446.64),
              leg_x=(151.84, 160.24), leg_y=(432.47, 440.95), leg_tx=163.24,
              leg_tb=(434.57, 443.05), leg_fs=7.0),
    'D': dict(letter=(267.86, 262.68),
              xe=(279.78, 320.23, 350.67, 381.11, 411.56, 442.0, 472.45),
              y0=285.44, rh=28.125, col0_dx=1.0, base_dy=1.82),
}
LABEL = 'ADAPT-MS'
COLOR = METHOD_COLORS['proteomics']


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def overlay(page):
    """Full-page axes in page points (y down) for page-coordinate artwork."""
    ov = page.axes(0, 0, page.w, page.h, zorder=1)
    ov.set_xlim(0, page.w)
    ov.set_ylim(page.h, 0)
    ov.axis('off')
    ov.patch.set_alpha(0)
    return ov


def style_axes(ax, spine_lw=SPINE_LW, tick_len=TICK_LEN, tick_w=TICK_W):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(spine_lw)
        ax.spines[s].set_color(BLACK)
        ax.spines[s].set_capstyle('projecting')
    ax.tick_params(axis='both', which='major', length=tick_len, width=tick_w, color=BLACK,
                   direction='out', labelbottom=False, labelleft=False)
    ax.patch.set_alpha(0)


def _px(rect, lim, v):
    x0, _, x1, _ = rect
    return x0 + (v - lim[0]) / (lim[1] - lim[0]) * (x1 - x0)


def _py(rect, lim, v):
    _, y0, _, y1 = rect
    return y1 - (v - lim[0]) / (lim[1] - lim[0]) * (y1 - y0)


def _fmt_ticks(vals):
    f = ScalarFormatter()
    f.create_dummy_axis()
    f.set_locs(vals)
    return [f(v) for v in vals]


def tick_labels(page, ax, g, xticks, yticks, xlim, ylim, color=BLACK):
    """Tick labels at measured page positions (centred below / right-aligned left)."""
    r = g['rect']
    for v, s in zip(xticks, _fmt_ticks(xticks)):
        if any(abs(v - h) < 1e-9 for h in g.get('hide_xtl', ())):
            continue
        page.text(_px(r, xlim, v), r[3] + g['xtl_dy'], s, size=FS_TICK, ha='center',
                  color=color)
    for v, s in zip(yticks, _fmt_ticks(yticks)):
        page.text(r[0] - g['ytl_dx'], _py(r, ylim, v) + g['ytl_dy'], s, size=FS_TICK,
                  ha='right', color=color)


def axis_labels(page, g, xlabel, ylabel, letter):
    page.text(*g['xlab'], xlabel, size=FS_LAB, color=BLACK)
    page.text(*g['ylab'], ylabel, size=FS_LAB, color=BLACK, rotation=90,
              rotation_mode='anchor')
    page.text(*g['letter'], letter, size=FS_LET, weight='bold', color=BLACK)


def legend(page, ov, g, entries):
    """entries: (label, line-kwargs, marker-kwargs or None)."""
    x0, x1 = g['leg_x']
    for (lab, lkw, mkw), y, tb in zip(entries, g['leg_y'], g['leg_tb']):
        ov.add_line(Line2D([x0, x1], [y, y], **lkw))
        if mkw:
            ov.add_line(Line2D([(x0 + x1) / 2], [y], ls='none', **mkw))
        page.text(g['leg_tx'], tb, lab, size=g['leg_fs'], color=BLACK)


def _auto_ticks(lo, hi):
    loc = AutoLocator()
    t = loc.tick_values(lo, hi)
    return [v for v in t if lo - 1e-9 <= v <= hi + 1e-9]


# ---------------------------------------------------------------------------
# Panels (generic)
# ---------------------------------------------------------------------------
def panel_dca(ax, y, p, page, ov, g, letter, color=COLOR, label=LABEL):
    style_axes(ax)
    dca = decision_curve_analysis(y, p)
    ax.plot(dca['threshold'], dca['nb_model'], color=color, lw=1.5)
    ax.plot(dca['threshold'], dca['nb_treat_all'], color=GREY, lw=1.0, ls='--')
    ax.axhline(0, color=BLACK, lw=0.5, alpha=0.3)
    xlim = (0, 0.80)
    ylim = (-0.05, max(dca['nb_model'].max(), dca['nb_treat_all'].max()) * 1.1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    xt = list(np.round(np.arange(0, 0.81, 0.1), 2))
    yt = _auto_ticks(*ylim)
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    tick_labels(page, ax, g, xt, yt, xlim, ylim)
    axis_labels(page, g, 'Threshold probability (malignancy risk)', 'Net benefit', letter)
    legend(page, ov, g, [
        (label, dict(color=color, lw=1.5), None),
        ('Treat all', dict(color=GREY, lw=1.0, ls='--'), None),
        ('Treat none', dict(color=BLACK, lw=0.5, alpha=0.3), None)])
    better = dca[dca['nb_model'] > dca[['nb_treat_all', 'nb_treat_none']].max(axis=1)]
    if len(better):
        print(f'  [{letter}] net benefit exceeds both strategies from '
              f"{better['threshold'].min():.2f} to {better['threshold'].max():.2f}")


def panel_sens_spec(ax, y, p, page, ov, g, letter):
    style_axes(ax)
    thr, sens, spec = sens_spec_sweep(y, p)
    sens, spec = np.array(sens), np.array(spec)
    ax.plot(thr, sens, color=VERM, lw=1.5)
    ax.plot(thr, spec, color=BLUE, lw=1.5)
    ax.axvline(0.5, color=GREY, ls='--', lw=0.8, alpha=0.6)
    i = int(np.argmax(sens + spec - 1))
    ax.axvline(thr[i], color=GREEN, ls=':', lw=0.8, alpha=0.8)
    ax.plot(thr[i], sens[i], 'o', color=VERM, ms=4, mew=1.0, zorder=5)
    ax.plot(thr[i], spec[i], 'o', color=BLUE, ms=4, mew=1.0, zorder=5)
    hi = np.where(sens >= 0.95)[0]
    j = hi[-1] if len(hi) else None
    if j is not None:
        ax.axvline(thr[j], color=ORANGE, ls=':', lw=0.8)
    xlim, ylim = (0, 1), (0, 1.05)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    t = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_xticks(t)
    ax.set_yticks(t)
    tick_labels(page, ax, g, t, t, xlim, ylim)
    axis_labels(page, g, 'Classification threshold (P malignant)', 'Rate', letter)

    r = g['rect']
    page.text(*g['t05'], 't=0.5', size=FS_TICK, color=GREY)
    def threshold_label(x_line, offs, top, bottom, col):
        # curated: text to the right of the line at the measured offsets. If the new
        # threshold would push it into the legend or past the axes, mirror it to the left.
        (dx1, b1), (dx2, b2) = offs
        right = x_line + max(dx1 + _w(top, FS_TICK), dx2 + _w(bottom, FS_TICK))
        if right > g['leg_x'][0] - 2 or right > r[2]:
            page.text(x_line - dx1, b1, top, size=FS_TICK, color=col, ha='right')
            page.text(x_line - dx1 - (dx2 - dx1) * 0.5, b2, bottom, size=FS_TICK, color=col,
                      ha='right')
        else:
            page.text(x_line + dx1, b1, top, size=FS_TICK, color=col)
            page.text(x_line + dx2, b2, bottom, size=FS_TICK, color=col)

    threshold_label(_px(r, xlim, thr[i]), g['youden'], 'Youden', f't={thr[i]:.2f}', GREEN)
    if j is not None:
        threshold_label(_px(r, xlim, thr[j]), g['sens95'], '95% Sens', f't={thr[j]:.2f}',
                        ORANGE)
    legend(page, ov, g, [('Sensitivity', dict(color=VERM, lw=1.5), None),
                         ('Specificity', dict(color=BLUE, lw=1.5), None)])
    print(f'  [{letter}] Youden t={thr[i]:.2f} sens={sens[i]:.3f} spec={spec[i]:.3f}'
          + (f' | 95% sens t={thr[j]:.2f} spec={spec[j]:.3f}' if j is not None else ''))


def calib_labels(page, g, cal, xlim, ylim):
    """Bin-size labels ("n=..."), 7 pt grey.

    The builder puts each label 5 pt right / 8 pt below the marker when the bin lies on or
    above the diagonal, else 5 pt left / 7 pt above. The author then nudged labels by hand
    off the curve; that is automated here: the builder's position is tried first, then
    the other three corners, and the first one whose box clears the curve, the markers,
    the diagonal, the legend and labels already placed wins (least overlap otherwise).
    """
    r = g['rect']
    pts = [(_px(r, xlim, a), _py(r, ylim, b))
           for a, b in zip(cal['predicted_mean'], cal['observed_freq'])]
    # sample the polyline and the diagonal densely
    samp = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        for t in np.linspace(0, 1, 40):
            samp.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0), 0.9))
    for t in np.linspace(0, 1, 120):
        samp.append((r[0] + t * (r[2] - r[0]), r[3] - t * (r[3] - r[1]), 0.4))
    for (mx, my) in pts:
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            for rad in (1.5, 3.0):
                samp.append((mx + rad * np.cos(a), my + rad * np.sin(a), 1.0))
    samp = np.array(samp)
    placed = [g['frame']]
    CAP, DESC = 5.1, 0.3
    for (mx, my), (_, row) in zip(pts, cal.iterrows()):
        s = f"n={int(row['count'])}"
        w = _w(s, FS_TICK)
        above = row['observed_freq'] >= row['predicted_mean']
        cands = [(5, 8, 'left'), (-5, -7, 'right'), (5, -6, 'left'), (-5, 9, 'right')]
        if not above:
            cands = [cands[1], cands[0], cands[3], cands[2]]
        best = None
        for k, (dx, dy, ha) in enumerate(cands):
            bx0 = mx + dx - (w if ha == 'right' else 0)
            box = (bx0 - 0.5, my + dy - CAP - 0.5, bx0 + w + 0.5, my + dy + DESC + 0.5)
            inside = ((samp[:, 0] >= box[0]) & (samp[:, 0] <= box[2]) &
                      (samp[:, 1] >= box[1]) & (samp[:, 1] <= box[3]))
            score = samp[inside, 2].sum()
            for q in placed:
                if box[0] < q[2] and box[2] > q[0] and box[1] < q[3] and box[3] > q[1]:
                    score += 10
            if (box[0] < r[0] + 1 or box[2] > r[2] + 12 or box[3] > r[3] - 1
                    or box[1] < r[1] - 2):
                score += 10
            score += 0.01 * k
            if best is None or score < best[0]:
                best = (score, dx, dy, ha, box)
        _, dx, dy, ha, box = best
        placed.append(box)
        page.text(mx + dx, my + dy, s, size=FS_TICK, color=GREY, ha=ha)


def panel_calibration(ax, y, p, page, ov, g, letter, color=COLOR, label=LABEL, n_bins=10):
    style_axes(ax)
    cal = calibration_curve(y, p, n_bins=n_bins)
    ax.plot([0, 1], [0, 1], color=BLACK, ls='--', lw=0.6, alpha=0.4)
    ax.plot(cal['predicted_mean'], cal['observed_freq'], 'o-', color=color, lw=1.2, ms=5,
            mew=1.0, clip_on=False)
    xlim = ylim = (0, 1)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    t = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_xticks(t)
    ax.set_yticks(t)
    tick_labels(page, ax, g, t, t, xlim, ylim)
    axis_labels(page, g, 'Predicted probability (malignant)',
                'Observed frequency (malignant)', letter)
    r = g['rect']
    calib_labels(page, g, cal, xlim, ylim)
    fx0, fy0, fx1, fy1 = g['frame']
    ov.add_patch(FancyBboxPatch((fx0, fy0), fx1 - fx0, fy1 - fy0,
                                boxstyle='round,pad=0,rounding_size=1.2', facecolor='white',
                                edgecolor='none', alpha=0.9, zorder=0))
    legend(page, ov, g, [
        ('Perfect calibration', dict(color=BLACK, lw=0.6, ls='--', alpha=0.4), None),
        (label, dict(color=color, lw=1.2), dict(marker='o', ms=5, mew=1.0, color=color))])


def threshold_rows(y, p, thresholds=(0.30, 0.40, 0.50, 0.60, 0.70)):
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        rows.append([f'{t:.2f}', f'{sens:.3f}', f'{spec:.3f}',
                     f'{tp / (tp + fp):.3f}' if tp + fp else '-',
                     f'{tn / (tn + fn):.3f}' if tn + fn else '-',
                     f'{(1 - sens) / spec:.2f}' if spec else 'inf'])
    return rows


def panel_table(y, p, page, ov, g, letter):
    rows = threshold_rows(y, p)
    head = ['Threshold', 'Sens', 'Spec', 'PPV', 'NPV', 'NLR']
    xe, y0, rh = g['xe'], g['y0'], g['rh']
    for r_i, cells in enumerate([head] + rows):
        top = y0 + r_i * rh
        fill = '#333333' if r_i == 0 else ('#fafafa' if r_i % 2 == 0 else '#ffffff')
        for c_i, s in enumerate(cells):
            ov.add_patch(Rectangle((xe[c_i], top), xe[c_i + 1] - xe[c_i], rh,
                                   facecolor=fill, edgecolor='#cccccc', lw=0.5))
            cx = (xe[c_i] + xe[c_i + 1]) / 2 + (g['col0_dx'] if c_i == 0 else 0)
            page.text(cx, top + rh / 2 + g['base_dy'], s, size=FS_TBL, ha='center',
                      weight='bold' if r_i == 0 else 'normal',
                      color="white" if r_i == 0 else BLACK)
    page.text(*g['letter'], letter, size=FS_LET, weight='bold', color=BLACK)
    print(f'  [{letter}] ' + ' | '.join(' '.join(r) for r in rows))


# ---------------------------------------------------------------------------
def load():
    return nbutils.figS11_inputs(config.CACHES, COHORTS)


def panel_A(ax, data, page, ov):
    panel_dca(ax, *data, page, ov, GEO['A'], 'A')


def panel_B(ax, data, page, ov):
    panel_sens_spec(ax, *data, page, ov, GEO['B'], 'B')


def panel_C(ax, data, page, ov):
    panel_calibration(ax, *data, page, ov, GEO['C'], 'C')


def panel_D(ax, data, page, ov):
    # lettered C since the calibration panel was dropped (2026-12-17); its slot stays empty
    panel_table(*data, page, ov, GEO['D'], 'C')      # ax unused: the table is page artwork


class Shifted:
    """Page proxy that offsets every page-coordinate call by (dx, dy) points, so the measured
    two measured geometries can be stacked on one page without re-measuring them."""

    def __init__(self, page, dx=0.0, dy=0.0):
        self.page, self.dx, self.dy = page, dx, dy
        self.w, self.h, self.fig = page.w, page.h, page.fig

    def axes(self, x0, y0, x1, y1, **kw):
        return self.page.axes(x0 + self.dx, y0 + self.dy, x1 + self.dx, y1 + self.dy, **kw)

    def text(self, x, y, s, **kw):
        return self.page.text(x + self.dx, y + self.dy, s, **kw)


# Merged page (2026-12-17: former S9 + S10 on one page; superseded by the three-column build below)
#   A  decision curve, ADAPT-MS                 B  sensitivity / specificity, ADAPT-MS
#   C  metrics at fixed thresholds, ADAPT-MS    D  same, ADAPT-MS + O-RADS
#   E  O-RADS / CA-125 availability by cohort
#   F  decision curve, ADAPT-MS + O-RADS        G  sensitivity / specificity, ADAPT-MS + O-RADS
H_MERGED = 930.0
DY_TABLE10 = 262.68 - 457.32      # O-RADS table letter onto the ADAPT-MS table row
DY_HEAT = 482.0 - 36.67           # heatmap letter to y=482
DY_CURVES = 706.0 - 235.66        # O-RADS curve-row letters to y=706


def build(data=None, data10=None):
    import figS11_orads as orads
    data = data if data is not None else load()
    data10 = data10 if data10 is not None else orads.load()
    page = xf.Page(W, H_MERGED)
    ov = overlay(page)
    panel_A(page.axes(*GEO['A']['rect']), data, page, ov)
    panel_B(page.axes(*GEO['B']['rect']), data, page, ov)
    # C: the proteomics table moves into the empty left slot of the second row
    gC = dict(GEO['D'], xe=tuple(x - 245.73 for x in GEO['D']['xe']),
              letter=(12.13, 262.68))
    panel_table(*data, page, ov, gC, 'C')
    page.text(34.05, 279.0, f'ADAPT-MS (n={len(data[0])})', size=FS_TICK, weight='bold')
    # D: proteomics + O-RADS table on the right of the same row
    pT = Shifted(page, 0, DY_TABLE10)
    ovT = overlay(pT)
    gD = dict(orads.GEO['F'], letter=(267.86, 262.68 - DY_TABLE10),
              y0=GEO['D']['y0'] - DY_TABLE10, rh=GEO['D']['rh'])   # same rows as C
    panel_table(*data10['yp'], pT, ovT, gD, 'D')
    pT.text(288.48, 279.0 - DY_TABLE10, f'ADAPT-MS + O-RADS (n={len(data10["yp"][0])})',
            size=FS_TICK, weight='bold')
    # E: availability heatmap
    pH = Shifted(page, 0, DY_HEAT)
    orads.panel_A(pH.axes(*orads.A_RECT), data10, pH, overlay(pH), letter='E')
    # F, G: proteomics + O-RADS decision curve and sensitivity / specificity
    pC = Shifted(page, 0, DY_CURVES)
    ovC = overlay(pC)
    gF = orads.GEO['C']
    panel_dca(pC.axes(*gF['rect']), *data10['yp'], pC, ovC, gF, 'F', color=orads.COLOR,
              label=orads.LABEL)
    gG = orads.GEO['D']
    panel_sens_spec(pC.axes(*gG['rect']), *data10['yp'], pC, ovC, gG, 'G')
    return page


class Scaled:
    """Page proxy: maps a panel drawn in its measured geometry (anchor = its letter position)
    to (ox, oy) on a new page, scaled by s (font sizes too, so the measured layout is kept).
    w/h are large so the page-coordinate overlay never clips panels that sat low on their
    original page."""

    def __init__(self, page, s, anchor, origin):
        self.page, self.s, self.anchor, self.origin = page, s, anchor, origin
        self.w, self.h, self.fig = 2000.0, 2000.0, page.fig

    def T(self, x, y):
        return (self.origin[0] + self.s * (x - self.anchor[0]),
                self.origin[1] + self.s * (y - self.anchor[1]))

    def axes(self, x0, y0, x1, y1, **kw):
        (a, b), (c, d) = self.T(x0, y0), self.T(x1, y1)
        return self.page.axes(a, b, c, d, **kw)

    def text(self, x, y, s, **kw):
        kw['size'] = kw.get('size', 7.0) * self.s
        return self.page.text(*self.T(x, y), s, **kw)


# Layout 2026-12-17 (author request): three panels per row, one below.
#   A-C  ADAPT-MS:            decision curve | sensitivity/specificity | thresholds table
#   D-F  ADAPT-MS + O-RADS:   decision curve | sensitivity/specificity | thresholds table
#   G    O-RADS / CA-125 availability by cohort
S3 = 0.80
COLX = (8.0, 192.0, 376.0)                 # letter x of the three columns (new page, pt)
ROWY = (14.0, 206.0, 400.0)                # letter baseline of the three rows
W3, H3 = 560.0, 575.0


def build(data=None, data10=None):
    import figS11_orads as orads
    data = data if data is not None else load()
    data10 = data10 if data10 is not None else orads.load()
    page = xf.Page(W3, H3)
    yp10 = data10['yp']

    def cell(col, row, anchor):
        return Scaled(page, S3, anchor, (COLX[col], ROWY[row]))

    # row 1: ADAPT-MS
    pa = cell(0, 0, GEO['A']['letter']); panel_dca(pa.axes(*GEO['A']['rect']), *data, pa, overlay(pa), GEO['A'], 'A')
    pb = cell(1, 0, GEO['B']['letter']); panel_sens_spec(pb.axes(*GEO['B']['rect']), *data, pb, overlay(pb), GEO['B'], 'B')
    pc = cell(2, 0, GEO['D']['letter']); panel_table(*data, pc, overlay(pc), GEO['D'], 'C')
    pc.text(GEO['D']['xe'][0], GEO['D']['letter'][1] + 14, f'ADAPT-MS (n={len(data[0])})', size=FS_TICK, weight='bold')
    # row 2: ADAPT-MS + O-RADS
    g = orads.GEO
    pd_ = cell(0, 1, g['C']['letter']); panel_dca(pd_.axes(*g['C']['rect']), *yp10, pd_, overlay(pd_), g['C'], 'D', color=orads.COLOR, label=orads.LABEL)
    pe = cell(1, 1, g['D']['letter']); panel_sens_spec(pe.axes(*g['D']['rect']), *yp10, pe, overlay(pe), g['D'], 'E')
    gF = dict(g['F'], y0=g['F']['letter'][1] + (GEO['D']['y0'] - GEO['D']['letter'][1]), rh=GEO['D']['rh'])
    pf = cell(2, 1, gF['letter']); panel_table(*yp10, pf, overlay(pf), gF, 'F')
    pf.text(gF['xe'][0], gF['letter'][1] + 14, f'ADAPT-MS + O-RADS (n={len(yp10[0])})', size=FS_TICK, weight='bold')
    # row 3: availability
    pg = Scaled(page, S3, orads.A_LETTER, (COLX[0], ROWY[2]))
    orads.panel_A(pg.axes(*orads.A_RECT), data10, pg, overlay(pg), letter='G')
    return page


def main():

    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S11')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
