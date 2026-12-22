"""Supplementary Figure S11 D-G -- clinical utility of proteomics combined with O-RADS.

  D  decision-curve analysis
  E  sensitivity and specificity against threshold
  F  metrics at a set of operating thresholds
  G  feature availability by cohort -- which comparators could be computed for which samples

(2026-12-17: the histology-composition and calibration panels were dropped; calibration is
shown in Supplementary Figure S5 C.)

D-F repeat panels A-C on the ADAPT-MS + O-RADS predictions, pooled over the
validation samples that carry a pre-operative O-RADS score. That is the clinically
applicable deployment: proteomics read together with the ultrasound score.

Each panel is drawn by the builder in `utils/panels_suppl.py` that the notebook calls, and
is saved on its own -- the figures in the paper were assembled from these panels.

Reads
  config.CACHES/paper_orads_v2_{cohort}_predictions.tsv; discovery + validation aligned
  tables

Writes
  config.PANELS/SupplFigureS11/{D..G}_*.{svg,pdf,png}
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

import pandas as pd

from utils.paper_utils import (set_lancet_style, save_panel, load_discovery_data,
                               feature_availability, METHOD_COLORS)
from utils import panels, panels_suppl as suppl, nbutils

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS11'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
LABEL = 'ADAPT-MS + O-RADS'
COLOR = METHOD_COLORS['prot_orads']

# Pooled labels and P(malignant) from the combined model, O-RADS subset.
y, p = nbutils.figS11_orads_inputs(config.CACHES, COHORTS)

print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')

# G: which of the comparators is even computable per sample and cohort. Uses the shared
# helper, so this panel and the Figure-3 bookkeeping cannot diverge.
prot_disc, meta_disc, _ = load_discovery_data()
aligned = config.ALIGNED_METADATA
val_prot = {c: pd.read_csv(aligned / f'OvCa_{c}_prot_aligned.txt', sep='\t', index_col=0)
            for c in COHORTS}
from utils.paper_utils import load_validation_metadata
val_meta = {c: load_validation_metadata(c) for c in COHORTS}   # policy exclusions + plasma runs only
avail = feature_availability(prot_disc, meta_disc, val_prot, val_meta, COHORTS)
save_panel(suppl.figS11_availability(avail), FIG, 'G', 'feature_availability')


# D-F: the A-C builders again, recoloured and relabelled for the combined model.
save_panel(suppl.figS11_dca(y, p, 'D', color=COLOR, label=LABEL),
           FIG, 'D', 'decision_curve_orads')
save_panel(suppl.figS11_sens_spec(y, p, 'E'),
           FIG, 'E', 'sensitivity_specificity_orads')
# calibration (former E) dropped 2026-12-17: shown in Supplementary Figure S5 C
save_panel(suppl.figS11_threshold_table(y, p, 'F'),
           FIG, 'F', 'operating_points_orads')

print('\nSupplementary Figure S11 D-G panels complete (D DCA, E sens/spec, F table, G availability).')
