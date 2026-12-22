"""Supplementary Figure S8 -- per-sample classification detail and single-protein comparators.

  A  confusion matrix per validation cohort at P(malignant) >= 0.5
  B  every measurable protein ranked by pooled-validation AUC; dot size = completeness,
     per-cohort AUCs behind, HE4 and CA-125 marked, top three named
  C  ROC across cohorts and pooled, MUC16 (the CA-125 protein)
  D  the same for WFDC2 (the HE4 protein)
  E  the same for CFHR3 -- literal rank 1, but barely measured
  F  forest: ADAPT-MS vs WFDC2 vs MUC16, per cohort
  G  clinical serum CA-125 against proteomic MUC16

Two conventions make this the single source for every single-protein number in the paper:

  * values come from the aligned SINGLE-SAMPLE matrices, the same data ADAPT-MS consumes.
    The cohort-combined report is not used -- its match-between-runs recovers a protein in
    up to twice as many samples (WFDC2 in Val1: 192 vs 95), which would hand the
    comparators information the classifier never sees.
  * each protein's direction is fixed on discovery, so none can be flipped to whichever
    sign happens to score better in validation.

Panel B is the argument against a fixed panel: the best-ranked single proteins are the ones
measured in fewest samples, and the established markers rank far down.

Analysis in `nbutils.figS8_inputs`, panels in `utils/panels_suppl.py`.

Reads
  config.CACHES/ADAPT_MS_EN_Sequential_results.pkl,
  singleprotein_validation_auc_withMtO.tsv; validation aligned tables

Writes
  config.PANELS/SupplFigureS08/{A..G}_*.{svg,pdf,png}
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import set_lancet_style, save_panel, CA125_COL
from utils import panels_suppl as suppl, nbutils

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS08'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
# C/D/E: the two established markers, then the literal rank-1 protein as a counterexample.
ROC_PANELS = [(suppl.MUC16, 'MUC16 (CA-125 protein)', 'C', 'roc_MUC16'),
              (suppl.WFDC2, 'WFDC2 (HE4 protein)',    'D', 'roc_WFDC2'),
              (suppl.CFHR3, 'CFHR3 (literal rank 1)', 'E', 'roc_CFHR3')]

s6 = nbutils.figS8_inputs(config.CACHES, COHORTS)

print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')

save_panel(suppl.figS8_confusion(s6['val'], COHORTS, 'A'),
           FIG, 'A', 'confusion_matrices')
save_panel(suppl.figS8_rank(s6['rank'], COHORTS, 'B'),
           FIG, 'B', 'protein_rank')

for pid, name, letter, fname in ROC_PANELS:
    save_panel(suppl.figS8_roc(s6['val'], COHORTS, s6['boot'], s6['sign_of'],
                               pid, name, letter),
               FIG, letter, fname)

save_panel(suppl.figS8_forest(s6['val'], COHORTS, s6['boot'], s6['sign_of'], 'F'),
           FIG, 'F', 'forest_adaptms_vs_single')
save_panel(suppl.figS8_ca125_scatter(s6['val'], s6['meta'], COHORTS, CA125_COL, 'G'),
           FIG, 'G', 'serum_ca125_vs_proteomic_MUC16')

print('\nSupplementary Figure S8 panels complete.')
