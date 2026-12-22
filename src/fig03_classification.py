"""Figure 3 -- ADAPT-MS classification across the five validation cohorts, panel by panel.

  A  schematic of the ADAPT-MS architecture (Basic and Sequential)
  B  ROC, mean across cohorts per configuration, plus held-out discovery cross-validation
     and clinical serum CA-125; legend values are the random-effects summary AUCs
  C  forest: point AUC with bootstrap 95% CI per cohort, diamond = the random-effects
     summary with I-squared
  D  predicted-probability histograms by true class, pooled over cohorts
  E  number of proteins the classifier used per validation sample
  F  feature usage against mean per-sample ElasticNet coefficient

The confusion matrices are Supplementary Figure S8 A and the performance numbers are
Supplementary Table S2; neither is a panel of this figure.

Panel A places the schematic drawing from `manuscript/figures/Figure4A_dropin.pdf`.
Panels E and F need `model_04_feature_usage.py` to have run.

Set OVCA_VARIANT to "noMtO" or "covfilt" to rebuild the figure from an alternative
analysis; panels then land in a suffixed folder and the paper's panels are untouched.

Each panel is drawn by the builder in `utils/panels.py` that the notebook calls, and is
saved on its own -- the figures in the paper were assembled from these panels.

Reads
  config.CACHES/ADAPT_MS_EN_{Basic,Sequential}_results.pkl, discovery_cv_predictions.tsv,
  figure4e_feature_usage.tsv, figure4e_summary.json;
  config.FIGURES/Figure4A_dropin.pdf

Writes
  config.PANELS/Figure3/{A..F}_*.{svg,pdf,png}
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import set_lancet_style, save_panel, CA125_COL
from utils import panels, nbutils
from utils.variant_utils import VARIANTS

warnings.filterwarnings('ignore')
set_lancet_style()

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

# Alternative analysis, if requested. An unknown value falls back to the paper analysis.
_VARIANT = os.environ.get('OVCA_VARIANT', '').strip()
SUFFIX = VARIANTS[_VARIANT]['suffix'] if _VARIANT in VARIANTS else ''
FIG = f'Figure3_{SUFFIX}' if SUFFIX else 'Figure3'
if SUFFIX:
    print(f'ALTERNATIVE ANALYSIS: {VARIANTS[_VARIANT]["title"]}')

# ---------------------------------------------------------------------------
# 1. Inputs
# ---------------------------------------------------------------------------
# One call assembles every input the six panels need: the classifier caches, the CA-125
# subsets, the forest rows with bootstrap CIs, the pooled probability vectors and the
# feature-usage artifacts. The notebooks call the same function.
f4 = nbutils.fig3_inputs(config.CACHES, COHORTS, CA125_COL, suffix=SUFFIX)

# ---------------------------------------------------------------------------
# 2. Panels
# ---------------------------------------------------------------------------
print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')

# A: the architecture drawing is maintained by hand and only placed here.
save_panel(panels.fig3_schematic(config.FIGURES / 'Figure4A_dropin.pdf'),
           FIG, 'A', 'schematic')

# B and C: the same AUCs seen two ways -- curve shape, then per-cohort spread with the
# random-effects summary. Both report the summary, never a pooled AUC.
save_panel(panels.fig3_roc(f4['methods'], f4['ca125_data'], COHORTS,
                           discovery_cv=f4['discovery_cv']),
           FIG, 'B', 'roc')
save_panel(panels.fig3_forest(f4['forest_rows'], notes=f4['forest_notes']),
           FIG, 'C', 'forest')

# D: separation of the two true classes on the probability scale, 1 = malignant.
print(f"   n malignant = {len(f4['prob_mal'])}, n benign = {len(f4['prob_ben'])}")
save_panel(panels.fig3_prob_dist(f4['prob_mal'], f4['prob_ben']),
           FIG, 'D', 'probability_distributions')

# E and F: what the per-sample refits actually used. E is the count per sample, F asks
# whether frequently selected proteins also carry large coefficients.
save_panel(panels.fig3_feature_count(f4['e_summary']),
           FIG, 'E', 'features_per_sample')
save_panel(panels.fig3_usage_vs_coef(f4['panel_e'], f4['e_summary']),
           FIG, 'F', 'usage_vs_coefficient')

print('\nFigure 3 panels complete.')
