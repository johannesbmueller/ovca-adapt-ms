"""Master per-sample classification table across every method in the paper.

One row per validation sample with its metadata and, for each classifier, P(malignant),
the call at threshold 0.5 and whether it was correct. Blank where a classifier does not
apply to that sample (no O-RADS, no CA-125). The `ADAPT_Oracle` columns are the
configuration the manuscript calls Sequential.

One row per validation sample: metadata + every paper classifier's predicted
probability of malignancy, its predicted class (threshold 0.5), and whether that
call was correct. Lets you look up any sample and compare all classifiers against
the metadata.

Classifiers included:
  - ADAPT-MS Oracle (proteomics, sequential)      ADAPT_MS_EN_Sequential_results.pkl
  - ADAPT-MS Basic (proteomics, non-sequential)   ADAPT_MS_EN_Basic_results.pkl
  - ADAPT-MS + O-RADS                              figure5 per-sample cache
  - O-RADS only                                    figure5 per-sample cache
  - Proxy-ROMA (proteomic)                         figure5 per-sample cache
  - Two-marker (proteomic CA125+HE4)               figure5 per-sample cache
  - Clinical CA-125 (>35 U/mL)                     figure5 per-sample cache (raw value)

Outputs: Table_all_classification_results.{csv,xlsx}

Reads
  config.CACHES/ADAPT_MS_EN_{Basic,Sequential}_results.pkl,
  figure5_per_sample_predictions.tsv, validation aligned tables

Writes
  config.TABLES/Table_all_classification_results.{csv,xlsx}
"""
import os, sys, pickle
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from utils.paper_utils import load_validation_metadata

OUT_DIR = str(config.REPO_ROOT)
RES = os.path.join(OUT_DIR, 'exploratory', 'results')
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
CA125_COL = 'CA-125 at the time of blood collection (within 1 week)'
CA125_THRESHOLD = 35.0
THR = 0.5

# ---- 1. Base: validation metadata (classifiable samples only) ----
META_COLS = ['Sample category', 'pooled_category', 'Patient age', 'Body mass index',
             'Menopausal status', 'Race']
rows = []
for c in COHORTS:
    m = load_validation_metadata(c)
    stage_col = next((x for x in m.columns if 'stage' in x.lower() or 'figo' in x.lower()), None)
    keep = m[m['pooled_category'].isin(['Malignant', 'Benign adnexal mass'])].copy()
    out = pd.DataFrame(index=keep.index)
    out['sample_id'] = keep.index
    out['cohort'] = c
    for col in META_COLS:
        out[col] = keep[col] if col in keep.columns else np.nan
    out['FIGO stage'] = keep[stage_col] if stage_col else np.nan
    out['O-RADS score'] = pd.to_numeric(keep['O-RADS V-2'], errors='coerce') if 'O-RADS V-2' in keep.columns else np.nan
    out['CA-125 (U/mL)'] = pd.to_numeric(keep[CA125_COL], errors='coerce') if CA125_COL in keep.columns else np.nan
    rows.append(out)
base = pd.concat(rows, ignore_index=True)
base['true_label'] = np.where(base['pooled_category'] == 'Malignant', 'Malignant', 'Benign')
print(f'Base: {len(base)} classifiable validation samples')

# ---- 2. ADAPT-MS Oracle + Basic (P malignant = 1 - P(benign)) ----
def load_adapt(pkl_name, col):
    p = os.path.join(OUT_DIR, pkl_name)
    if not os.path.exists(p):
        print(f'  WARNING missing {pkl_name}'); return pd.DataFrame(columns=['sample_id', col])
    d = pickle.load(open(p, 'rb'))
    fr = []
    for c in COHORTS:
        r = d['all_results'].get(c)
        if r is None: continue
        fr.append(pd.DataFrame({'sample_id': r['sample'].values,
                                col: 1.0 - r['probability'].values}))
    return pd.concat(fr, ignore_index=True)

base = base.merge(load_adapt('ADAPT_MS_EN_Sequential_results.pkl', 'p_mal_ADAPT_Oracle'), on='sample_id', how='left')
base = base.merge(load_adapt('ADAPT_MS_EN_Basic_results.pkl', 'p_mal_ADAPT_Basic'), on='sample_id', how='left')

# ---- 3. Figure-3 comparators (Oracle prot, +ORADS, O-RADS only, two-marker, proxy, CA-125 value) ----
f5 = pd.read_csv(os.path.join(RES, 'figure5_per_sample_predictions.tsv'), sep='\t')
f5 = f5.rename(columns={'p_mal_prot_plus_orads': 'p_mal_Prot_plus_ORADS',
                        'p_orads_only': 'p_mal_ORADS_only',
                        'p_mal_twomarker': 'p_mal_TwoMarker',
                        'p_mal_proxy_roma': 'p_mal_ProxyROMA'})
base = base.merge(f5[['sample_id', 'p_mal_Prot_plus_ORADS', 'p_mal_ORADS_only',
                      'p_mal_TwoMarker', 'p_mal_ProxyROMA']], on='sample_id', how='left')

# ---- 4. Predicted class + correctness per classifier ----
PROB_CLASSIFIERS = ['p_mal_ADAPT_Oracle', 'p_mal_ADAPT_Basic', 'p_mal_Prot_plus_ORADS',
                    'p_mal_ORADS_only', 'p_mal_TwoMarker', 'p_mal_ProxyROMA']
for col in PROB_CLASSIFIERS:
    stem = col.replace('p_mal_', '')
    pred = np.where(base[col].isna(), '', np.where(base[col] >= THR, 'Malignant', 'Benign'))
    base[f'pred_{stem}'] = pred
    base[f'correct_{stem}'] = np.where(pred == '', '', np.where(pred == base['true_label'], 'yes', 'no'))

# CA-125 (>35 U/mL) as a classifier
ca = base['CA-125 (U/mL)']
ca_pred = np.where(ca.isna(), '', np.where(ca > CA125_THRESHOLD, 'Malignant', 'Benign'))
base['pred_CA125_clinical'] = ca_pred
base['correct_CA125_clinical'] = np.where(ca_pred == '', '', np.where(ca_pred == base['true_label'], 'yes', 'no'))

# ---- 5. Order columns and export ----
meta_order = ['sample_id', 'cohort', 'Sample category', 'true_label', 'Patient age',
              'Body mass index', 'Menopausal status', 'Race', 'FIGO stage',
              'O-RADS score', 'CA-125 (U/mL)']
clf_order = []
for col in PROB_CLASSIFIERS:
    stem = col.replace('p_mal_', '')
    clf_order += [col, f'pred_{stem}', f'correct_{stem}']
clf_order += ['pred_CA125_clinical', 'correct_CA125_clinical']
final = base[meta_order + clf_order].copy()
final = final.sort_values(['cohort', 'sample_id']).reset_index(drop=True)

csv_path = os.path.join(OUT_DIR, 'Table_all_classification_results.csv')
final.to_csv(csv_path, index=False, float_format='%.4f')
print(f'Saved {csv_path}  ({final.shape[0]} rows x {final.shape[1]} cols)')
try:
    xlsx_path = os.path.join(OUT_DIR, 'Table_all_classification_results.xlsx')
    final.to_excel(xlsx_path, index=False)
    print(f'Saved {xlsx_path}')
except Exception as e:
    print(f'xlsx export skipped: {e}')

# ---- quick accuracy summary per classifier (sanity) ----
print('\nPer-classifier accuracy (where a call was made):')
for stem in [c.replace('p_mal_', '') for c in PROB_CLASSIFIERS] + ['CA125_clinical']:
    cc = base[f'correct_{stem}']; made = cc[cc != '']
    if len(made):
        print(f'  {stem:22s} n={len(made):>3}  acc={(made=="yes").mean():.3f}')
