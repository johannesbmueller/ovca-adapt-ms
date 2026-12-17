"""Supplementary Figure S12 (recal figure set) -- sequential recalibration of ADAPT-MS Basic.

  A  site offset over the stream: the logit shift applied to each sample, from the
     leave-one-site-out prior (first 20 samples: no labels back yet) to the referred-label
     estimate; dotted = the site's full-data offset in hindsight
  B  reliability, pooled over the five cohorts: raw Basic vs recalibrated (deciles of
     predicted risk, 95% Wilson intervals)
  C  proteomics + O-RADS, pooled reliability on the O-RADS subset (Val1-Val4); its site
     offset borrows the proteomics stream's current offset as prior mean (sd 1)
  D  Brier score per cohort, raw -> recalibrated
  E  calibration intercept per cohort (0 = calibrated in the large)
  F  AUC per cohort, raw vs recalibrated: the offset is monotone at any one time but moves
     along the stream, so within-cohort ranking changes slightly (|delta AUC| <= 0.016);
     no performance is claimed for the recalibration
  G  operating point at the probability 0.5 per cohort: sensitivity and specificity

The only calibration display of the paper (2026-12-17: the recalibration is a supplementary
result; the calibration panels formerly in S9 C and S10 E were dropped as duplicates of B / C).

Run under OVCA_SET=recal after model_10_sequential_recalibration.py.

Reads   config.CACHES/recalibration_{per_sample,summary,priors}.tsv,
        recalibration_orads_{per_sample,summary}.tsv
Writes  config.PANELS/SupplFigureS12/{A..G}_*.{svg,pdf,png}
        config.FIGURES_OUT/Supplementary_Figure_S12.{pdf,png}
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from utils.paper_utils import (set_lancet_style, save_panel, COHORT_COLORS,  # noqa: E402
                               METHOD_COLORS)
from utils import recalibration as rc  # noqa: E402

warnings.filterwarnings('ignore')
set_lancet_style()
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 8,
                     'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})

if config.FIGURE_SET != 'recal':
    sys.exit('run with OVCA_SET=recal')

FIG = 'SupplFigureS11'   # renumbered S12 -> S11 (2026-12-17)
from utils.recal_panels import *  # noqa: E402,F401,F403  (data + drawers)
from utils.recal_panels import _get  # noqa: E402

# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------
SPECS = [
    ('A', 'site_offset_stream', (3.0, 2.4), draw_offsets),
    ('B', 'reliability_pooled', (2.6, 2.6), lambda ax: draw_reliability(ax, PS, S)),
    ('D', 'brier_per_cohort', (2.2, 2.2),
     lambda ax: (draw_dumbbell(ax, 'Brier', 'Brier score'), legend_dumbbell(ax))),
    ('E', 'calibration_intercept', (2.2, 2.2),
     lambda ax: draw_dumbbell(ax, 'cal_intercept', 'Calibration intercept', ref=0)),
    ('F', 'auc_raw_vs_recalibrated', (2.2, 2.2),
     lambda ax: draw_dumbbell(ax, 'AUC', 'AUC (within cohort)', xlim=(0.6, 1.0))),
    ('G', 'operating_point_05', (3.0, 2.4), draw_operating),
    ('C', 'reliability_orads', (2.6, 2.6),
     lambda ax: draw_reliability(ax, OP, OS, 'Proteomics + O-RADS (Val1-Val4)')),
]

for letter, name, size, fn in SPECS:
    fig, ax = plt.subplots(figsize=size)
    fn(ax)
    fig.tight_layout()
    save_panel(fig, FIG, letter, name)
print(f'panels -> {config.PANELS / FIG}')

# ---------------------------------------------------------------------------
# assembled page (183 mm wide)
# ---------------------------------------------------------------------------
W = 183 / 25.4
fig = plt.figure(figsize=(W, W * 0.78))
top = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.95, bottom=0.60, wspace=0.42,
                       width_ratios=[1.3, 1, 1])
bot = fig.add_gridspec(1, 4, left=0.075, right=0.985, top=0.44, bottom=0.12, wspace=0.75,
                       width_ratios=[1, 1, 1, 1.35])
axes = {'A': fig.add_subplot(top[0, 0]), 'B': fig.add_subplot(top[0, 1]),
        'C': fig.add_subplot(top[0, 2]), 'D': fig.add_subplot(bot[0, 0]),
        'E': fig.add_subplot(bot[0, 1]), 'F': fig.add_subplot(bot[0, 2]),
        'G': fig.add_subplot(bot[0, 3])}
for letter, name, size, fn in SPECS:
    fn(axes[letter])
for letter, ax in axes.items():
    bb = ax.get_position()
    dx = 0.075 if letter in 'DEF' else 0.06
    dy = 0.075 if letter == 'G' else 0.025
    fig.text(bb.x0 - dx, bb.y1 + dy, letter, fontsize=9, fontweight='bold',
             ha='left', va='bottom')
note = (f'Basic output tempered by a factor {TEMP:.2f} fixed on the discovery 5-fold CV, then '
        f'shifted per site on the logit.\nSite offset: MAP under a leave-one-site-out '
        f'empirical-Bayes prior; labels only for referred\npatients (95% sensitivity cutoff '
        f'inherited from the other sites), arriving {DELAY} samples late.')
fig.text(0.075, 0.015, note.replace(chr(10), ' '), fontsize=6, va='bottom', ha='left',
         wrap=True, color='#333333')
out = config.FIGURES_OUT / 'Supplementary_Figure_S11'
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out.with_suffix('.pdf'))
fig.savefig(out.with_suffix('.png'), dpi=300)
print(f'page -> {out}.pdf/.png')
