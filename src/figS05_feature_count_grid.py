"""Supplementary Figure S5 -- how ADAPT-MS performance depends on the feature count.

  A/B  AUC          C/D  sensitivity     E/F  specificity
  G/H  PPV          I/J  NPV
  K/L  pooled-validation ROC per feature count

Left column of each pair is the Basic (non-sequential) configuration, right column the
Sequential one. Every metric panel carries one curve per validation cohort plus the mean;
malignant is the positive class throughout.

The manuscript legend for this figure describes the pre-transpose layout (metrics as
columns). The figure and the code are transposed: metrics are rows.

Needs the full feature-count grid from `model_01_feature_count_sweep.py`.

Each panel is drawn by the builder in `utils/panels_suppl.py` that the notebook calls, and
is saved on its own -- the figures in the paper were assembled from these panels.

Reads
  config.CACHES/ADAPT_MS_V2_topn{n}_{mode}_results.pkl

Writes
  config.PANELS/SupplFigureS05/{A..L}_*.{svg,pdf,png}
  config.CACHES/topn_grid_metrics.tsv
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import set_lancet_style, save_panel
from utils import panels_suppl as suppl, nbutils

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS05'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
TOPN_GRID = [5, 20, 50, 75, 100, 125, 150, 200]
# (metric key, file-name fragment, panel letter for basic, panel letter for sequential)
METRICS = [('AUC',  'auc',         'A', 'B'),
           ('Sens', 'sensitivity', 'C', 'D'),
           ('Spec', 'specificity', 'E', 'F'),
           ('PPV',  'ppv',         'G', 'H'),
           ('NPV',  'npv',         'I', 'J')]

# One pass over the grid caches gives every metric for every (topn, mode, cohort).
s5 = nbutils.figS5_topn(config.CACHES, COHORTS, topn_grid=TOPN_GRID)
handles = suppl.figS5_legend_handles(COHORTS)

print(f'\nwriting panels -> {config.PANELS / FIG}')
for metric, name, letter_basic, letter_seq in METRICS:
    for mode, letter in (('basic', letter_basic), ('oracle', letter_seq)):
        save_panel(suppl.figS5_metric(s5, mode, metric, letter, COHORTS, TOPN_GRID,
                                      handles=handles),
                   FIG, letter, f'{name}_{mode}')

# K and L read the caches again: the pooled ROC needs the per-sample scores, not the
# summarised metrics.
for mode, letter in (('basic', 'K'), ('oracle', 'L')):
    save_panel(suppl.figS5_roc(config.CACHES, mode, letter, COHORTS, TOPN_GRID),
               FIG, letter, f'pooled_roc_{mode}')

print('\nSupplementary Figure S5 panels complete.')
