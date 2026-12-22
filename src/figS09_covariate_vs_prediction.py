"""Supplementary Figure S9 -- prediction score against the clinical covariates, by class.

  A/B  age, malignant then benign         C/D  BMI, malignant then benign
  E/F  menopausal status                  G/H  race

Within a diagnostic class the true label is CONSTANT, so any association between a
covariate and P(malignant) is a prediction bias with respect to that covariate -- it
cannot be explained by the covariate's causal effect on having cancer. For age and
menopausal status that bias may still be defensible, since both are established risk
factors and a higher prior is arguably legitimate. For race and BMI it would not be.

The result: the benign group shows a clear age and menopause trend, and no race effect.

Prerequisite: `model_07_confounding_score.py` writes the per-sample table this reads.

Analysis in `nbutils.figS9_inputs`, panels in `utils/panels_suppl.py`.

Reads
  config.CACHES/confounding_score_per_sample.tsv

Writes
  config.PANELS/SupplFigureS09/{A..H}_*.{svg,pdf,png}
  config.CACHES/covariate_vs_prediction_stats.tsv, ..._classadjusted.tsv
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

# ---------------------------------------------------------------------------
# 1. Statistics
# ---------------------------------------------------------------------------
s9 = nbutils.figS9_inputs(config.CACHES)
s9['stats'].to_csv(config.CACHES / 'covariate_vs_prediction_stats.tsv',
                    sep='\t', index=False, float_format='%.4f')
s9['class_adjusted'].to_csv(config.CACHES / 'covariate_vs_prediction_classadjusted.tsv',
                             sep='\t', index=False, float_format='%.5f')

# ---------------------------------------------------------------------------
# 2. Panels
# ---------------------------------------------------------------------------
print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')
D = s9['D']
PANEL = iter('ABCDEFGH')

# A-D: the continuous covariates, scatter with LOWESS and a within-class Spearman rho.
for col, xlab in s9['cont']:
    for cname, color in s9['classes']:
        letter = next(PANEL)
        save_panel(suppl.bias_scatter(D[D['class'] == cname], col, xlab, cname, color,
                                      letter),
                   FIG, letter,
                   f'{cname.lower()}_{col.split(" (")[0].replace(" ", "_").lower()}')

# E-H: the categorical covariates, box plus swarm with Kruskal-Wallis.
for col, lab, order in s9['categ']:
    for cname, color in s9['classes']:
        letter = next(PANEL)
        save_panel(suppl.bias_box(D[D['class'] == cname], col, lab, order, cname, color,
                                  letter),
                   FIG, letter,
                   f'{cname.lower()}_{lab.split(" (")[0].replace(" ", "_").lower()}')

# ---------------------------------------------------------------------------
# 3. Summary
# ---------------------------------------------------------------------------
# The benign group is the informative one: there, a trend cannot be causal.
print('\n' + '=' * 92)
print('SUMMARY - bias within the BENIGN group (where a trend cannot be causal)')
print('=' * 92)
for _, r in s9['stats'][s9['stats']['cls'] == 'Benign'].iterrows():
    flag = ' <-- significant' if (r['p'] == r['p'] and r['p'] < 0.05) else ''
    print(f"  {r['covariate']:<26} {r['test']:<14} stat={r['stat']:+.3f}  "
          f"p={r['p']:.3g}{flag}")

print('\nSupplementary Figure S9 panels complete.')
