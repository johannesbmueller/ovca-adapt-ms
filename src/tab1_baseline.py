"""Table 1 -- baseline characteristics, per cohort.

Age, BMI, race, menopausal status, smoking, alcohol, mutation carrier status, sample
category and FIGO stage for Discovery and each validation cohort, plus one breakdown table
per cohort.

Two things this table needs and got wrong before: the row key must include the variable
(several levels -- "Declined", "Other", "No- former" -- occur under more than one
variable), and ValRP's `Sample category` strings need normalising before they are matched
against the category order, or its 104 malignant samples drop out silently.

Reads
  discovery + validation aligned tables (paper_utils loaders)

Writes
  config.TABLES/Table1.csv, Table1.html, Table1_{cohort}.csv
"""
import sys, os
import re
import numpy as np
import pandas as pd
from scipy import stats
from IPython.display import display, HTML

# Ensure paper_utils is importable from the notebook directory
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import (
    set_lancet_style,
    load_discovery_data,
    load_validation_metadata,
    compute_demographics_table,
    normalise_categories,
    CATEGORY_ORDER,
    CATEGORY_SHORT,
)
from utils.table_builders import (compute_table1_cohort, build_combined_table1,
                                  style_table1, _fmt_pval)

set_lancet_style()
print('Imports OK')

# Discovery
_, disc_meta, _ = load_discovery_data()
print(f'Discovery: {disc_meta.shape[0]} samples')

# Validation cohorts
val1_meta = load_validation_metadata('Val1')
print(f'Val1:      {val1_meta.shape[0]} samples')

val2_meta = load_validation_metadata('Val2')
print(f'Val2:      {val2_meta.shape[0]} samples')

val3_meta = load_validation_metadata('Val3')
print(f'Val3:      {val3_meta.shape[0]} samples')

val4_meta = load_validation_metadata('Val4')
print(f'Val4:      {val4_meta.shape[0]} samples')

valrp_meta = load_validation_metadata('ValRP')
print(f'ValRP:     {valrp_meta.shape[0]} samples')

# Quick overview of available columns per cohort
cohort_frames = {
    'Discovery': disc_meta,
    'Val1': val1_meta,
    'Val2': val2_meta,
    'Val3': val3_meta,
    'Val4': val4_meta,
    'ValRP': valrp_meta,
}

key_cols = [
    'Sample category', 'Patient age', 'Body mass index',
    'CA-125 at the time of blood collection (within 1 week)',
    'Menopausal status', 'Race', 'Mutation carrier?',
    'Smoking', 'Alcohol consumption (>1 unit per week)',
]

avail = pd.DataFrame(
    {name: {c: c in df.columns for c in key_cols}
     for name, df in cohort_frames.items()}
)
display(avail)

# Compute raw demographics for each cohort
demo_tables = {}
for name, df in cohort_frames.items():
    demo_tables[name] = compute_demographics_table(df)
    print(f'{name}: {demo_tables[name].shape[0]} rows')


print('Functions defined.')

# Compute Table 1 for each cohort
table1_parts = {}
for name, df in cohort_frames.items():
    table1_parts[name] = compute_table1_cohort(df, name)
    print(f'{name}: {table1_parts[name].shape[0]} rows')

# Preview individual cohort table (Discovery)
display(table1_parts['Discovery'])


combined_table1 = build_combined_table1(table1_parts)
print(f'Combined table shape: {combined_table1.shape}')

display(combined_table1)


styled = style_table1(combined_table1)
display(styled)

# Also display individual cohort tables for easier review
for name in ['Discovery', 'Val1', 'Val2', 'Val3', 'Val4', 'ValRP']:
    print(f'\n=== {name} ===')
    display(table1_parts[name])

# Save to CSV — flat version (one cohort per sheet-like block)
out_dir = str(config.TABLES)

# Save combined table (flattened column names for CSV compatibility)
flat = combined_table1.copy()
flat.columns = ['|'.join(c).strip('|') for c in flat.columns]
flat_path = os.path.join(out_dir, 'Table1.csv')
flat.to_csv(flat_path, index=False)
print(f'Saved combined table: {flat_path}')

# Also save per-cohort CSVs for supplementary use
for name, t in table1_parts.items():
    path = os.path.join(out_dir, f'Table1_{name}.csv')
    t.to_csv(path, index=False)
    print(f'Saved: {path}')

# Save styled HTML for direct inclusion in manuscripts / supplements
html_path = os.path.join(out_dir, 'Table1.html')
with open(html_path, 'w', encoding='utf-8') as f:
    f.write('<html><head><meta charset="utf-8"></head><body>\n')
    f.write('<h3>Table 1. Baseline demographics and clinical characteristics</h3>\n')
    f.write(styled.to_html())
    f.write('\n<p style="font-size:10px;">'
            'Continuous variables: median [IQR]; categorical variables: n (%). '
            'P-values: Kruskal\u2013Wallis (continuous) or \u03c7\u00b2 (categorical) '
            'across sample categories.</p>')
    f.write('</body></html>')
print(f'Saved styled HTML: {html_path}')

# Quick cross-cohort summary
summary_rows = []
for name, df in cohort_frames.items():
    cat_col = 'Sample category'
    n_total = len(df)
    # same normalisation as compute_table1_cohort, or ValRP's malignant samples are counted
    # in Total N but fall outside every category column
    cats_present = normalise_categories(df, cat_col)[cat_col].value_counts()
    row = {'Cohort': name, 'Total N': n_total}
    for cat in CATEGORY_ORDER:
        row[CATEGORY_SHORT[cat]] = cats_present.get(cat, 0)
    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)
display(summary)

print(f'\nTotal samples across all cohorts: {summary["Total N"].sum()}')

print('Table 1 generation complete.')
