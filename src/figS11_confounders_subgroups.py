"""Supplementary Figure S11 -- confounder and subgroup robustness.

  A  menopausal status: post- vs pre-menopausal, forest per cohort
  B  mutation carrier status: BRCA/Lynch carriers vs non-carriers
  C  age 50-70 subgroup against the full cohort
  D  BMI below 25 vs 25 and above
  E  epithelial carcinoma by FIGO stage vs all benign masses (within-cohort pairs, Val1-4)
  F  the individual STIC pre-invasive samples, which are too few for an AUC

A-D ask whether performance holds inside strata of the covariates that shape the plasma
proteome. E asks the clinically pointed question of whether early-stage disease is
detected, and F shows the pre-invasive cases one by one.

Bootstrap AUC confidence intervals per subgroup run in a multiprocessing Pool.

Each panel is drawn by the builder in `utils/panels_suppl.py` that the notebook calls, and
is saved on its own -- the figures in the paper were assembled from these panels.

Reads
  config.CACHES/figureS7_subgroup_aucs.tsv (ADAPT-MS Basic); validation aligned tables

Writes
  config.PANELS/SupplFigureS11/{A..F}_*.{svg,pdf,png}
  config.CACHES/figureS7_subgroup_aucs.tsv (written by model_08_subgroup_aucs.py)
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

import numpy as np

from utils.paper_utils import (set_lancet_style, save_panel, COHORT_COLORS,
                               POOLED_COLORS)
from utils import panels_suppl as suppl, nbutils

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS10'   # renumbered S11 -> S10 (2026-12-17)
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
# Panels that are a straight two-arm forest: (letter, subgroup tags, title)
FOREST_PANELS = [('A', ['Post-meno', 'Pre-meno'],       'Menopausal status'),
                 ('B', ['BRCA+/Lynch+', 'Non-carrier'], 'Mutation carrier status'),
                 ('D', ['BMI<25', 'BMI>=25'],           'BMI subgroup (<25 vs >=25)')]

# All subgroup AUCs in one pass; `get` looks a row up by (panel, cohort, tag).
table, get, stic = nbutils.figS11_inputs(config.CACHES, COHORTS)

print(f'\nwriting panels -> {config.PANELS / FIG}')

for letter, tags, title in FOREST_PANELS:
    rows = nbutils.figS11_rows(get, COHORTS, letter, tags, COHORT_COLORS)
    save_panel(suppl.figS11_forest(rows, letter, title),
               FIG, letter, title.split(' (')[0].lower().replace(' ', '_'))

# C compares each cohort's age-restricted subgroup against that cohort as a whole, so its
# rows interleave two panels of the table rather than two tags of one.
rows = []
for c in COHORTS:
    for panel, tag, suffix in [('REF', 'Full cohort', 'full'),
                               ('C', 'Age 50-70', 'age 50-70')]:
        info = get(panel, c, tag)
        if info is not None:
            rows.append((f'{c} - {suffix}', info['auc'], info['lo'], info['hi'],
                         int(info['n']), COHORT_COLORS.get(c, '#888888')))
save_panel(suppl.figS11_forest(rows, 'C', 'Age 50-70 subgroup vs full cohort'),
           FIG, 'C', 'age_subgroup')

# E: invasive epithelial carcinoma by FIGO stage against all benign masses (Val1-Val4,
# within-cohort pairs, as Figure 5C); borderline / non-epithelial tumours are in Figure 5C.
rows = []
pooled = get('E', 'Within-cohort', 'Epithelial carcinoma, all stages')
if pooled is not None:
    rows.append((f"All stages ({int(pooled['n_mal'])})", pooled['auc'], pooled['lo'], pooled['hi'],
                 int(pooled['n']), '#222222'))
for st in ['I', 'II', 'III', 'IV']:
    info = get('E', 'Within-cohort', f'Stage {st} vs all Benign')
    if info is None:
        rows.append((f'Stage {st} vs Benign', np.nan, np.nan, np.nan, 0,
                     POOLED_COLORS['Malignant']))
    else:
        rows.append((f"Stage {st} (n_mal={int(info['n_mal'])})", info['auc'],
                     info['lo'], info['hi'], int(info['n']), POOLED_COLORS['Malignant']))
stic_rows = table[(table['panel'] == 'E') & (table['label'].str.startswith('STIC'))]
if len(stic_rows):
    i = stic_rows.iloc[0]
    rows.append((f"STIC (n_mal={int(i['n_mal'])})", i['auc'], i['lo'], i['hi'],
                 int(i['n']), '#888'))
save_panel(suppl.figS11_forest(rows, 'E', 'Epithelial carcinoma by FIGO stage'),
           FIG, 'E', 'figo_stage')

save_panel(suppl.figS11_stic(stic), FIG, 'F', 'stic_samples')

print('\nSupplementary Figure S11 panels complete.')
