"""Supplementary Figure S10 -- prediction score against technical sample quality, by class.

  A/B  protein identifications per sample, malignant then benign
  C/D  erythrocyte contamination index (haemolysis)
  E/F  platelet contamination index
  G/H  PBMC contamination index
  I/J  coagulation quality-marker index

Companion to Supplementary Figure S9, which asks the same question of the clinical
covariates. Within a diagnostic class the true label is CONSTANT, so any trend here is an
artefact of sample quality rather than biology.

Everything is computed from the SINGLE-SAMPLE aligned matrices -- exactly the data ADAPT-MS
consumes at prediction time, not a cohort-combined search. A contamination index is the
summed raw intensity of a marker panel over the summed intensity of all quantified
proteins in that sample. Panels come from the published PCA-N workbook; the coagulation
panel follows Geyer et al., EMBO Mol Med 2019;11:e10427 and deliberately includes platelet
proteins, since incomplete clotting releases platelet contents.

Analysis in `nbutils.figS10_inputs`, panels in `utils/panels_suppl.py`.

Reads
  config.CACHES/ADAPT_MS_EN_{Basic,Sequential}_results.pkl; validation aligned tables;
  config.CONTAMINATION_PANELS via utils/contamination_panels.py

Writes
  config.PANELS/SupplFigureS10/{A..J}_*.{svg,pdf,png}
  config.CACHES/techqc_per_sample.tsv, techqc_vs_prediction_{stats,tertile_auc}.tsv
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

FIG = 'SupplFigureS10'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

# ---------------------------------------------------------------------------
# 1. Technical variables, predictions and statistics
# ---------------------------------------------------------------------------
s10 = nbutils.figS10_inputs(config.CACHES, COHORTS)

s10['D'].to_csv(config.CACHES / 'techqc_per_sample.tsv', sep='\t', index=False,
                float_format='%.6f')
s10['stats'].to_csv(config.CACHES / 'techqc_vs_prediction_stats.tsv', sep='\t',
                    index=False, float_format='%.5f')
s10['tertile_auc'].to_csv(config.CACHES / 'techqc_vs_prediction_tertile_auc.tsv',
                          sep='\t', index=False, float_format='%.4f')

# ---------------------------------------------------------------------------
# 2. Panels
# ---------------------------------------------------------------------------
print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')
D = s10['D']
PANEL = iter('ABCDEFGHIJ')

# The ID count is linear; the contamination indices are fractions spanning orders of
# magnitude, so they are drawn on a log axis and scaled to percent.
for col, xlab, scale, short in s10['xvars']:
    for cname, color in s10['classes']:
        letter = next(PANEL)
        save_panel(suppl.bias_scatter(D[D['class'] == cname], col, xlab, cname, color,
                                      letter, log_x=(col != 'n_ids'), scale=scale),
                   FIG, letter,
                   f"{cname.lower()}_{short.replace(' ', '_').replace('/', '_').lower()}")

print('\nSupplementary Figure S10 panels complete (+ 3 TSVs).')
