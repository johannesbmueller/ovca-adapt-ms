"""Supplementary Table S1 -- baseline characteristics and histology, per cohort.

Table 1 in the wide layout, extended with the pathology detail. Rows are variables,
columns are (cohort, diagnostic category), exactly as in `Table1.html`; the three blocks
this table adds are the sample subcategory, the histological diagnosis and the FIGO stage.

Built from the same `compute_table1_cohort` as Table 1, with `histology=True`, so the two
tables cannot drift in formatting or in how a cohort is counted.

Coverage the table makes visible rather than hiding:
  * the external Roswell Park cohort records no subcategory, pathology or stage, so its
    columns are empty in all three new blocks;
  * stage is recorded for ovarian malignancy only.

Reads
  discovery + validation aligned tables (paper_utils loaders)

Writes
  config.TABLES/Supplementary_Table_S1_cohort_histology.{csv,html,xlsx}
"""
import os
import sys
import warnings

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import load_discovery_data, load_validation_metadata
from utils.table_builders import compute_table1_cohort, build_combined_table1, style_table1

warnings.filterwarnings('ignore')

OUT_TAB = str(config.TABLES)
STEM = 'Supplementary_Table_S1_cohort_histology'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

CAPTION = (
    'Supplementary Table 1. Baseline characteristics and histology of the study '
    'population, by cohort and diagnostic category. This extends Table 1 with the sample '
    'subcategory, the histological diagnosis and the FIGO stage. Continuous variables are '
    'median [interquartile range] compared across categories within each cohort by '
    'Kruskal-Wallis test; categorical variables are number (percentage of that cohort and '
    'category) compared by chi-square test. The external Roswell Park cohort records no '
    'histological subcategory, pathology or stage, and contributes no healthy controls; '
    'FIGO stage is recorded for ovarian malignancy only. MetToOv, metastasis to ovary.')

# ---------------------------------------------------------------------------
# 1. One block per cohort, with the histology blocks appended
# ---------------------------------------------------------------------------
_, disc_meta, _ = load_discovery_data()
frames = {'Discovery': disc_meta}
for c in COHORTS:
    frames[c] = load_validation_metadata(c)

parts = {}
for name, df in frames.items():
    parts[name] = compute_table1_cohort(df, name, histology=True)
    print(f'{name:<10} {parts[name].shape[0]:>3} rows')

T = build_combined_table1(parts)

# ---------------------------------------------------------------------------
# 2. Write
# ---------------------------------------------------------------------------
os.makedirs(OUT_TAB, exist_ok=True)
csv_path = os.path.join(OUT_TAB, f'{STEM}.csv')
T.to_csv(csv_path, index=False, encoding='utf-8-sig')

html_path = os.path.join(OUT_TAB, f'{STEM}.html')
try:
    styled = style_table1(T, caption=CAPTION)
except TypeError:                     # style_table1 predates the caption argument
    styled = style_table1(T)
    styled = styled.set_caption(CAPTION)
with open(html_path, 'w', encoding='utf-8') as fh:
    fh.write(styled.to_html() if hasattr(styled, 'to_html') else str(styled))

# Excel, formatted for upload and for pasting into Word (shared style: table_builders).
# The (cohort, category) header is written as two rows, each cohort merged across its
# categories, with the variable column frozen so it stays visible across 36 columns.
from utils.table_builders import write_table_xlsx
xlsx_path = os.path.join(OUT_TAB, f'{STEM}.xlsx')
write_table_xlsx(T, xlsx_path, CAPTION, 'Supplementary Table 1', label_width=46,
                 col_width=13, bold_sections=True)

print(f'\nwrote {STEM}.{{csv,html,xlsx}} to {OUT_TAB}')
print(f'  {T.shape[0]} rows x {T.shape[1]} columns')

# which variables the histology blocks actually contributed
var = T['Variable'] if 'Variable' in T.columns else T.iloc[:, 0]
for head in ['Sample subcategory', 'Histological diagnosis', 'FIGO stage']:
    hits = var[var.astype(str).str.startswith(head)]
    if len(hits):
        i = int(hits.index[0])
        nxt = [j for j in var.index if j > i and not str(var[j]).startswith('  ')]
        end = nxt[0] if nxt else len(var)
        print(f'  {head}: {end - i - 1} levels')
