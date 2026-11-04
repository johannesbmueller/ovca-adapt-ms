"""Supplementary Figure S9 -- clinical utility of ADAPT-MS, proteomics only.

  A  decision-curve analysis: net benefit against threshold probability, versus treat-all
     and treat-none
  B  sensitivity and specificity against the decision threshold
  C  calibration -- predicted against observed malignancy risk
  D  metrics at a set of operating thresholds

Pooled over the validation samples, using the Sequential configuration. Supplementary
Figure S10 asks the same four questions of proteomics combined with O-RADS.

Each panel is drawn by the builder in `utils/panels_suppl.py` that the notebook calls, and
is saved on its own -- the figures in the paper were assembled from these panels.

Reads
  config.CACHES/ADAPT_MS_EN_Sequential_results.pkl

Writes
  config.PANELS/SupplFigureS09/{A..D}_*.{svg,pdf,png}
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

FIG = 'SupplFigureS09'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

# Pooled labels and P(malignant) over every validation sample.
y, p = nbutils.figS9_inputs(config.CACHES, COHORTS)

print(f'\nwriting panels -> {config.PANELS / FIG}')
save_panel(suppl.figS9_dca(y, p, 'A'),              FIG, 'A', 'decision_curve')
save_panel(suppl.figS9_sens_spec(y, p, 'B'),        FIG, 'B', 'sensitivity_specificity')
save_panel(suppl.figS9_calibration(y, p, 'C'),      FIG, 'C', 'calibration')
save_panel(suppl.figS9_threshold_table(y, p, 'D'),  FIG, 'D', 'operating_points')

print('\nSupplementary Figure S9 panels complete.')
