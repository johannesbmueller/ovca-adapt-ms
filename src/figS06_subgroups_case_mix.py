"""Supplementary Figure S6 A-E -- confounder and subgroup robustness.

  A  menopausal status: post- vs pre-menopausal, forest per cohort
  B  age 50-70 subgroup against the full cohort
  C  BMI below 25 vs 25 and above
  D  epithelial carcinoma by FIGO stage vs all benign masses (within-cohort pairs, Val1-4)
  E-F  malignant and benign case mix per cohort: drawn by `fig05_case_mix.py` (Figure 4),
       which writes them into the same panel folder

A-D ask whether performance holds inside strata of the covariates that shape the plasma
proteome. E asks the clinically pointed question of whether early-stage disease is
detected (the few STIC pre-invasive samples are a row of E).

Bootstrap AUC confidence intervals per subgroup run in a multiprocessing Pool.

Each panel is drawn by the builder in `utils/panels_suppl.py` that the notebook calls, and
is saved on its own -- the figures in the paper were assembled from these panels.

Reads
  config.CACHES/figureS7_subgroup_aucs.tsv (ADAPT-MS classifier); validation aligned tables

Writes
  config.PANELS/SupplFigureS06/{A..E}_*.{svg,pdf,png}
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

FIG = 'SupplFigureS06'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
# Panels that are a straight two-arm forest: (letter, subgroup tags, title)
# 2026-12-30: the mutation-carrier panel was removed; panels re-lettered (data keys keep the
# old letters of the subgroup table: table panel -> displayed letter).
FOREST_PANELS = [('A', 'A', ['Post-meno', 'Pre-meno'], 'Menopausal status'),
                 ('D', 'C', ['BMI<25', 'BMI>=25'],     'BMI subgroup (<25 vs >=25)')]

# All subgroup AUCs in one pass; `get` looks a row up by (panel, cohort, tag).
table, get, stic = nbutils.figS6_inputs(config.CACHES, COHORTS)

print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')

for key, letter, tags, title in FOREST_PANELS:
    rows = nbutils.figS6_rows(get, COHORTS, key, tags, COHORT_COLORS)
    save_panel(suppl.figS6_forest(rows, letter, title),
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
save_panel(suppl.figS6_forest(rows, 'B', 'Age 50-70 subgroup vs full cohort'),
           FIG, 'B', 'age_subgroup')

# E: invasive epithelial carcinoma by FIGO stage against all benign masses (Val1-Val4,
# within-cohort pairs, as Figure 4B); borderline / non-epithelial tumours are in Figure 4B.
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
save_panel(suppl.figS6_forest(rows, 'D', 'Epithelial carcinoma by FIGO stage'),
           FIG, 'D', 'figo_stage')

# E-F (case mix) come from fig05_case_mix.py. The STIC bar panel that used to be F was
# replaced by the case mix on 2026-12-22; the STIC samples remain a row of E.

print('\nSupplementary Figure S6 A-D panels complete.')
