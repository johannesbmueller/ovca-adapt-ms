"""Build the proxy-ROMA comparator for Figure 3.

ROMA combines CA-125, HE4 and menopausal status. Serum HE4 was not measured in this study,
so a proxy is fitted from the proteomic WFDC2 (HE4) and MUC16 (CA-125) measurements plus
menopausal status, giving a like-for-like baseline on the samples where all three exist.

Three classifiers, run in one pass with shared sample loop:
  1. proxy_roma:        features = [MUC16, WFDC2, menopausal, age]
  2. proxy_roma_orads:  features = above + ORADS (when available; sample dropped otherwise)
  3. orads_only:        features = [ORADS]
                        (sample dropped if ORADS missing)

Architecture (matches paper Supplementary Figure S4 sequential oracle):
  - Discovery binary subset (Benign=0, Malignant+MetToOv=1) with complete features for training
  - Sequential cohorts: Val1 -> Val2 -> Val4  (ValRP excluded -- no clinical metadata)
  - For each val sample with complete features for the given classifier:
      * Predict probability with current model
      * Append (features, true label) to training set
      * Refit LR
  - Strict mode: no imputation. Samples missing any required feature are skipped
    (no prediction emitted for that classifier on that sample).

Reads
  validation aligned tables, clinical CA-125, O-RADS scores

Writes
  config.CACHES/proxy_roma_predictions.tsv, proxy_roma_orads_predictions.tsv,
  proxy_roma_auc_summary.tsv, orads_only_predictions.tsv
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import warnings, time, sys
warnings.filterwarnings('ignore')

ROOT = Path(str(config.REPO_ROOT))
META_DIR = Path(str(config.ALIGNED_METADATA))
OUT_DIR = Path(str(config.CACHES))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Log to file + stdout
LOG_PATH = OUT_DIR / 'proxy_roma_progress.log'
_log_fh = open(LOG_PATH, 'w', buffering=1, encoding='utf-8')
_orig_print = print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _orig_print(*args, **kwargs)
    msg = ' '.join(str(a) for a in args)
    try:
        _log_fh.write(msg + '\n'); _log_fh.flush()
    except Exception:
        pass

# ---- Config ----
COHORT_ORDER = ['Val1', 'Val2', 'Val3', 'Val4']  # ValRP excluded
DISCOVERY = 'Discovery'

MUC16_UIDS = ['Q8WXI7', 'P98088']
WFDC2_UIDS = ['Q14508']

# Paper LR hyperparams (matches ADAPT-MS)
LR_C = 1.0
LR_L1 = 0.9
LR_MAX_ITER = 5000

# Map sample category to binary label (paper convention: Malignant+MetToOv pooled as malignant)
def category_to_label(cat):
    if not isinstance(cat, str):
        return None
    if 'Benign adnexal mass' in cat:
        return 0
    if 'Malignant/ borderline adnexal mass' in cat or 'Malignant/Borderlineadnexal' in cat:
        return 1
    if 'Extraovarian malignancy' in cat:
        return 1
    return None  # exclude healthy controls, MRD, excluded, etc.


def encode_meno(s):
    if not isinstance(s, str):
        return None
    s = s.strip()
    if s.startswith('Pre-menopausal'):
        return 0.0
    if s.startswith('Perimenopause') or s.startswith('Peri-menopausal'):
        return 0.5
    if s.startswith('Post-menopausal') or s.startswith('Surgical menopause'):
        return 1.0
    return None


def find_uid_columns(prot, uids):
    targets = set(uids)
    cols = []
    for c in prot.columns:
        if not isinstance(c, str):
            continue
        for m in c.split(';'):
            stem = m.split('-')[0]
            if stem in targets:
                cols.append(c); break
    return cols


def gene_max(prot, uids):
    cols = find_uid_columns(prot, uids)
    if not cols:
        return pd.Series(np.nan, index=prot.index)
    return prot[cols].max(axis=1, skipna=True)


def load_cohort(c):
    from utils.paper_utils import load_validation_metadata, policy_exclusion_mask, is_serum_run
    if c == 'Discovery':
        meta = pd.read_csv(META_DIR / f'OvCa_{c}_metadata_aligned.txt', sep='\t', index_col=0)
        meta = meta[~(policy_exclusion_mask(meta) | is_serum_run(meta))]
    else:
        meta = load_validation_metadata(c)   # policy exclusions + plasma runs only
    meta = meta.reset_index()
    prot = pd.read_csv(META_DIR / f'OvCa_{c}_prot_aligned.txt', sep='\t', index_col=0)
    return meta, prot


def build_sample_df(c):
    """Build per-sample feature dataframe for cohort c.

    Returns DataFrame indexed by Raw filename with columns:
      ['label', 'muc16', 'wfdc2', 'meno', 'age', 'orads', 'sample_category', 'stage']
    Only includes binary samples (Benign=0, Malignant+MetToOv=1).
    Missing features remain NaN -- caller filters per classifier.
    """
    meta, prot = load_cohort(c)
    raw_col = 'Raw' if 'Raw' in meta.columns else meta.columns[0]
    muc16 = gene_max(prot, MUC16_UIDS)
    wfdc2 = gene_max(prot, WFDC2_UIDS)

    rows = []
    for _, r in meta.iterrows():
        raw = r[raw_col]
        cat = r.get('Sample category')
        lbl = category_to_label(cat)
        if lbl is None:
            continue  # skip non-binary samples
        rows.append({
            'sample_id': raw,
            'cohort': c,
            'label': lbl,
            'muc16': muc16.get(raw, np.nan),
            'wfdc2': wfdc2.get(raw, np.nan),
            'meno': encode_meno(r.get('Menopausal status')),
            'age': r.get('Patient age') if 'Patient age' in meta.columns else np.nan,
            'orads': r.get('O-RADS V-2') if 'O-RADS V-2' in meta.columns else np.nan,
            'sample_category': cat,
            'stage': r.get('Ovarian Cancer Stage') if 'Ovarian Cancer Stage' in meta.columns else np.nan,
        })
    df = pd.DataFrame(rows)
    # Ensure numeric
    for c_ in ['muc16','wfdc2','meno','age','orads']:
        df[c_] = pd.to_numeric(df[c_], errors='coerce')
    return df


# --- Load all cohorts ---
print("Loading cohorts...")
disc_df = build_sample_df(DISCOVERY)
val_dfs = {c: build_sample_df(c) for c in COHORT_ORDER}

print(f"\nDiscovery binary samples: {len(disc_df)} (mal={int((disc_df['label']==1).sum())}, ben={int((disc_df['label']==0).sum())})")
for c in COHORT_ORDER:
    d = val_dfs[c]
    print(f"  {c}: {len(d)} binary (mal={int((d['label']==1).sum())}, ben={int((d['label']==0).sum())})")


def fit_predict(train_X, train_y, test_X, l1_ratio=LR_L1, C=LR_C):
    """Fit standardized LR (elastic-net) on training set, predict prob_mal on test_X.

    test_X may be a 1-row array.
    Returns (prob_mal, model, scaler).
    """
    scaler = StandardScaler()
    Xs = scaler.fit_transform(train_X)
    model = LogisticRegression(penalty='elasticnet', l1_ratio=l1_ratio, C=C,
                               solver='saga', max_iter=LR_MAX_ITER, random_state=42)
    model.fit(Xs, train_y)
    Xt = scaler.transform(test_X)
    p = model.predict_proba(Xt)[:, 1]
    return p, model, scaler


def run_sequential_oracle(features, disc_df_full, val_dfs_full, classifier_name):
    """Run sequential oracle for a fixed feature set.

    Drops any sample missing any required feature.
    Trains on discovery binary subset, then sequentially over val cohorts in order.
    Returns DataFrame of per-sample predictions.
    """
    print(f"\n========== {classifier_name} ==========")
    print(f"  Features: {features}")

    # Initial discovery training pool
    train = disc_df_full.dropna(subset=features + ['label']).copy()
    print(f"  Discovery training (complete features): {len(train)} (mal={int((train['label']==1).sum())}, ben={int((train['label']==0).sum())})")

    # Drop train if any class has 0 samples
    if train['label'].nunique() < 2:
        print(f"  SKIP: only one class in discovery training set")
        return pd.DataFrame()

    predictions = []
    t0 = time.time()
    n_processed = 0
    n_skipped = 0

    for cohort in COHORT_ORDER:
        vdf = val_dfs_full[cohort]
        eligible = vdf.dropna(subset=features + ['label']).copy()
        n_eligible = len(eligible)
        n_dropped = len(vdf) - n_eligible
        print(f"\n  --- {cohort} (eligible: {n_eligible} / {len(vdf)}, dropped: {n_dropped}) ---")

        for i, (_, row) in enumerate(eligible.iterrows(), start=1):
            # Refit on current training set
            X_tr = train[features].to_numpy()
            y_tr = train['label'].to_numpy()
            X_te = row[features].to_numpy().reshape(1, -1)
            try:
                p, _, _ = fit_predict(X_tr, y_tr, X_te)
                pred = float(p[0])
            except Exception as e:
                print(f"    [WARN] fit failed at {cohort}[{i}]: {e}")
                pred = np.nan

            predictions.append({
                'sample_id': row['sample_id'],
                'cohort': cohort,
                'true_label': int(row['label']),
                'p_mal': pred,
                'n_train_before': len(train),
                'sample_category': row['sample_category'],
                'stage': row['stage'],
                'orads_value': row['orads'] if not pd.isna(row['orads']) else None,
            })

            # Oracle: append val sample (with true label) to training set
            train = pd.concat([train, pd.DataFrame([{
                'sample_id': row['sample_id'],
                'cohort': cohort,
                'label': row['label'],
                'muc16': row['muc16'], 'wfdc2': row['wfdc2'], 'meno': row['meno'],
                'age': row['age'], 'orads': row['orads'],
                'sample_category': row['sample_category'], 'stage': row['stage'],
            }])], ignore_index=True)
            n_processed += 1

            if i % 25 == 0 or i == n_eligible:
                elapsed = time.time() - t0
                print(f"    [{classifier_name}][{cohort}][{i}/{n_eligible}] p_mal={pred:.3f} n_train={len(train)} ({elapsed:.1f}s)")

    out = pd.DataFrame(predictions)
    print(f"\n  Total predictions: {len(out)} ({n_processed} processed)")
    return out


# --- Run all three classifiers ---
features_roma = ['muc16', 'wfdc2', 'meno', 'age']
features_roma_orads = ['muc16', 'wfdc2', 'meno', 'age', 'orads']
features_orads_only = ['orads']

print("\n\n" + "=" * 72)
print("Running 3 classifiers")
print("=" * 72)

preds_roma = run_sequential_oracle(features_roma, disc_df, val_dfs, 'proxy_roma')
preds_roma.to_csv(OUT_DIR / 'proxy_roma_predictions.tsv', sep='\t', index=False)
print(f"  Saved: {OUT_DIR / 'proxy_roma_predictions.tsv'}")

preds_roma_orads = run_sequential_oracle(features_roma_orads, disc_df, val_dfs, 'proxy_roma_orads')
preds_roma_orads.to_csv(OUT_DIR / 'proxy_roma_orads_predictions.tsv', sep='\t', index=False)
print(f"  Saved: {OUT_DIR / 'proxy_roma_orads_predictions.tsv'}")

preds_orads = run_sequential_oracle(features_orads_only, disc_df, val_dfs, 'orads_only')
preds_orads.to_csv(OUT_DIR / 'orads_only_predictions.tsv', sep='\t', index=False)
print(f"  Saved: {OUT_DIR / 'orads_only_predictions.tsv'}")


# --- Summary AUCs ---
def cohort_auc(preds):
    out = []
    if len(preds) == 0:
        return pd.DataFrame()
    for c in COHORT_ORDER:
        sub = preds[preds['cohort'] == c]
        if len(sub) < 2 or sub['true_label'].nunique() < 2:
            out.append({'cohort': c, 'n': len(sub), 'auc': np.nan})
        else:
            auc = roc_auc_score(sub['true_label'], sub['p_mal'])
            out.append({'cohort': c, 'n': len(sub), 'auc': auc,
                        'n_mal': int((sub['true_label']==1).sum()),
                        'n_ben': int((sub['true_label']==0).sum())})
    return pd.DataFrame(out)

print("\n\n" + "=" * 72)
print("AUC summary")
print("=" * 72)

summary_rows = []
for name, preds in [('proxy_roma', preds_roma),
                    ('proxy_roma_orads', preds_roma_orads),
                    ('orads_only', preds_orads)]:
    print(f"\n--- {name} ---")
    sdf = cohort_auc(preds)
    print(sdf.to_string(index=False))
    for _, r in sdf.iterrows():
        d = r.to_dict(); d['classifier'] = name
        summary_rows.append(d)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT_DIR / 'proxy_roma_auc_summary.tsv', sep='\t', index=False)
print(f"\nSaved AUC summary: {OUT_DIR / 'proxy_roma_auc_summary.tsv'}")

print("\nDONE.")
_log_fh.close()
