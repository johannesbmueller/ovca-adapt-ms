"""Build the canonical merged RedCap export.

The plain RedCap DATA_LABELS export drops the secondary-sample columns (the "other
proteomics sample" plate/well/analyte fields). This merges them back in from the previous
export, so downstream steps see every sample a patient contributed.

Reads
  data/raw/redcap/  the DATA_LABELS export and the previous merged CSV

Writes
  data/raw/redcap/clinical_metadata_merged.csv  (config.REDCAP_EXPORT)
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(str(config.REPO_ROOT))
NEW_CSV = ROOT / 'clinical_export_labels.csv'
CUR_CSV = ROOT / 'clinical_metadata_previous.csv'
OUT_CSV = ROOT / 'clinical_metadata_merged.csv'

MISSING_COLS = [
    'What was the Patients fasting status?',
    'Proteomics Sample Analyte',
    'Other Proteomics Sample Analyte',
    'Proteomics  other sample Plate ID',
    'Proteomics other smaple Well ID for Plate',
    'Tissue Culture ID (TCID)',
]

new = pd.read_csv(NEW_CSV)
cur = pd.read_csv(CUR_CSV)
print(f'NEW: {new.shape}  CUR: {cur.shape}')

def keyize(rid, rpt):
    return (rid, 'BASE' if pd.isna(rpt) else float(rpt))

cur_lookup = {}
for _, r in cur.iterrows():
    cur_lookup[keyize(r['Record ID '], r['Repeat Instance'])] = {c: r[c] for c in MISSING_COLS}

merged = new.copy()
for c in MISSING_COLS:
    merged[c] = pd.NA  # nullable type so str fills don't trigger dtype warnings

n_filled = 0
for i, r in merged.iterrows():
    k = keyize(r['Record ID '], r['Repeat Instance'])
    if k in cur_lookup:
        for c in MISSING_COLS:
            merged.at[i, c] = cur_lookup[k][c]
        n_filled += 1
print(f'Filled missing cols on {n_filled} rows')

# Restore column order
ordered = [c for c in cur.columns if c in merged.columns]
for c in merged.columns:
    if c not in ordered: ordered.append(c)
merged = merged[ordered]

print(f'OUT: {merged.shape}, O-RADS non-null: {merged["O-RADS V-2"].notna().sum()}')
merged.to_csv(OUT_CSV, index=False)
print(f'Saved: {OUT_CSV}')
