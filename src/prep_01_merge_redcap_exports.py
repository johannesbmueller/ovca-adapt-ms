"""Build the canonical merged RedCap export.

The current study-database export (DATA_LABELS) is the source of truth for every field it
contains. Fields it does not carry are taken over from the previous merged export, matched
on record and repeat instance: alcohol consumption (patient level) and, for older exports
that lacked them, the secondary-sample columns ("other proteomics sample" plate/well/
analyte). Identifying fields (names, record numbers, dates) are never read.

Reads
  data/raw/redcap/clinical_export_labels.csv    current export (de-identified columns)
  data/raw/redcap/clinical_metadata_previous.csv previous merged export

Writes
  data/raw/redcap/clinical_metadata_merged.csv  (config.REDCAP_EXPORT)
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
import pandas as pd

ROOT = config.DATA_RAW / 'redcap'
NEW_CSV = ROOT / 'clinical_export_labels.csv'
CUR_CSV = ROOT / 'clinical_metadata_previous.csv'
OUT_CSV = ROOT / 'clinical_metadata_merged.csv'

# Never read, even if a raw export containing them is placed here by mistake.
IDENTIFYING = {'Medical Record number', 'Full name (Last name, first name)', 'Date of Birth',
               'Date of visit (MM/DD/YY)', 'Surgery date', 'Date of blood collection',
               'Processing date', 'Ultrasound date', 'Date of diagnosis '}
# Column renamed between export versions -> keep the name the downstream steps expect.
RENAME = {'CA-125 at the time of blood collection (within 1 month, but closest)':
          'CA-125 at the time of blood collection (within 1 week)'}

hdr = pd.read_csv(NEW_CSV, nrows=0).columns
new = pd.read_csv(NEW_CSV, usecols=[c for c in hdr if c not in IDENTIFYING], low_memory=False).rename(columns=RENAME)
cur = pd.read_csv(CUR_CSV, low_memory=False).rename(columns=RENAME)
print(f'NEW: {new.shape}  PREVIOUS: {cur.shape}')

missing = [c for c in cur.columns if c not in new.columns and c not in IDENTIFYING]
print(f'taken over from previous export: {missing}')


def key(rid, rpt):
    return (rid, 'BASE' if pd.isna(rpt) else float(rpt))


lookup = {key(r['Record ID '], r['Repeat Instance']): r for _, r in cur.iterrows()}
merged = new.copy()
for c in missing:
    merged[c] = pd.NA
n_filled = 0
for i, r in merged.iterrows():
    old = lookup.get(key(r['Record ID '], r['Repeat Instance']))
    if old is not None:
        for c in missing:
            merged.at[i, c] = old[c]
        n_filled += 1
print(f'matched {n_filled} of {len(merged)} rows to the previous export')

ordered = [c for c in cur.columns if c in merged.columns] + [c for c in merged.columns if c not in cur.columns]
merged = merged[ordered]
print(f'OUT: {merged.shape}, O-RADS non-null: {merged["O-RADS V-2"].notna().sum()}')
merged.to_csv(OUT_CSV, index=False)
print(f'Saved: {OUT_CSV}')
