"""Supplementary Figure S7 -- ADAPT-MS classifier performance against the feature count.

One file per panel, drawn by the same functions as the published page (`src/exact/figS07.py`),
so the panels and the page cannot drift apart:

  A  AUC against top-N, all malignant      B  AUC, epithelial carcinoma vs benign (Val1-Val4)
  C  pooled ROC per top-N, discovery 5-fold CV (out-of-fold)
  D  pooled ROC per top-N, five validation cohorts
  E  pooled ROC per top-N, epithelial carcinoma vs benign, Val1-Val4
  F  sensitivity   G  specificity   H  PPV   I  NPV        (threshold 0.5)

Metric panels carry one curve per validation cohort, the validation mean (black) and the
discovery 5-fold cross-validation (grey dashed; in A and B with a band of +/- 1 SD across
folds). The discovery CV motivates the 100 features used (dotted line); the validation curves
are exploratory and were not used to choose the feature count. Malignant is the positive
class throughout.

Needs the feature-count grid from `model_01_feature_count_sweep.py` and the discovery CV
from `stats_discovery_cv_topn.py`.

Reads
  config.CACHES/ADAPT_MS_V2_topn{n}_basic_results.pkl
  config.CACHES/discovery_cv_topn_{summary,predictions}.tsv

Writes
  config.PANELS/SupplFigureS07/{A..I}_*.{svg,pdf,png}
  config.CACHES/topn_grid_metrics.tsv              (per-cohort metrics per feature count)
  config.CACHES/figS5_feature_count_epithelial.tsv (AUC per feature count, all malignant and
                                                    epithelial; file name kept from S5)
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

import pandas as pd
import matplotlib.pyplot as plt

from utils.paper_utils import set_lancet_style, save_panel
from utils import panels_suppl as suppl, nbutils
from src.exact import figS07 as page

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS07'
COHORTS = page.COHORTS
TOPN_GRID = page.TOPN_GRID
METRIC_PANELS = [('A', 'auc'), ('B', 'auc_epithelial'), ('F', 'sensitivity'),
                 ('G', 'specificity'), ('H', 'ppv'), ('I', 'npv')]

# aggregate per-cohort table (exported to results/predictions*/ for the notebooks)
nbutils.figS7_topn(config.CACHES, COHORTS, topn_grid=TOPN_GRID, modes=('basic',))
data = page.load()
handles = suppl.figS7_legend_handles(COHORTS, discovery=True)
E = data['epi']

print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')
for letter, name in METRIC_PANELS:
    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    page._metric(ax, data, letter)
    ax.legend(handles=handles, fontsize=6, frameon=False, loc='upper left',
              bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    save_panel(fig, FIG, letter, name)

for letter, name, pooled, title in [
        ('C', 'pooled_roc_discovery_cv', data['disc_roc'],
         f"Discovery 5-fold CV (n={data['disc']['n']})"),
        ('D', 'pooled_roc_validation', data['pooled'],
         f"Validation, pooled (n={len(data['pooled'][TOPN_GRID[0]][0])})"),
        ('E', 'pooled_roc_epithelial', E['roc'],
         f"Validation, epithelial vs benign (n={sum(E['n_val'])})")]:
    fig, ax = plt.subplots(figsize=(2.8, 2.8))
    page._roc(ax, pooled, title)
    fig.tight_layout()
    save_panel(fig, FIG, letter, name)

tab = pd.DataFrame({'disc_epi': E['disc']['AUC'], 'disc_epi_sd': E['disc']['AUC_fold_sd'],
                    'val_mean_epi': E['val']['Mean'], 'disc_all': data['disc']['AUC'],
                    'val_mean_all': data['metrics']['Mean']['AUC']}, index=TOPN_GRID)
tab.to_csv(config.CACHES / 'figS5_feature_count_epithelial.tsv', sep='\t', float_format='%.4f')
print('\n' + tab.round(3).to_string())
print('\nSupplementary Figure S7 panels complete.')
