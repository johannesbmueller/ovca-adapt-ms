"""Run the ADAPT-MS + O-RADS classifier that Figure 3 compares against.

Same sequential architecture and feature count as the headline Sequential run, with the
pre-operative O-RADS score added as a feature. One pass produces both the proteomics-only
and the proteomics+O-RADS column, so the two are matched sample for sample.

For each val sample, in the same sequential-oracle loop as the V2 Oracle:
  - p_prot_only  : V2 prediction (FS on NaN-omit, no 0-fill, per-fit imputation)
  - p_prot_orads : V2 prediction augmented with ORADS as extra feature,
                   restricting training to samples with known ORADS.

Outputs per cohort TSV with the same schema as paper_orads_v2 v1 (Figure 3 compatible):
  sample_id, true_label, sample_orads, p_mal_prot_only, p_mal_prot_plus_orads,
  n_used, had_orads, n_train, status

Architecture (V2):
  - Discovery training matrix kept RAW (NaN preserved)
  - FS via t-test (nan_policy='omit') over 10 stratified splits, topn=config.TOPN_SEQUENTIAL per split, union
  - Per val sample: features = relaxed ∩ detected_in_sample (no 0-fill)
  - LR fit: subset training rows -> these features -> KNN-impute small submatrix -> fit
  - Oracle: append val sample (raw) + true label to growing training; FS refresh every 10
  - ORADS-augmented: restrict training to ORADS-labeled rows; add ORADS column

Reads
  discovery + validation aligned tables, O-RADS scores from the metadata

Writes
  config.CACHES/paper_orads_v2_{cohort}_predictions.tsv
"""
import os, sys, time, pickle, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from utils.paper_utils import (load_discovery_data, load_validation_metadata,
                         get_validation_dir, ALIGNED_DIR)

CATEGORY1 = 'Malignant'
CATEGORY2 = 'Benign adnexal mass'
BETWEEN = 'pooled_category'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

# Paper set: the Sequential (oracle) configuration. OVCA_SET=recal: the Basic configuration,
# no validation sample is ever appended to training (its output is recalibrated afterwards
# by model_10_sequential_recalibration.py).
MODE = config.PRIMARY_MODE
TOPN = config.PRIMARY_TOPN
N_RUNS_FS = 10
UPDATE_EVERY = 10
LR_C = 1.0
LR_L1 = 0.9
KNN_K = 5
MIN_FEATS = 5

OUT_DIR = Path(str(config.CACHES))
RES_DIR = OUT_DIR
RES_DIR.mkdir(parents=True, exist_ok=True)
LOG = RES_DIR / 'paper_v2_orads_progress.log'

_log = open(LOG, 'w', buffering=1, encoding='utf-8')
_orig_print = print
def print(*a, **k):
    k.setdefault('flush', True); _orig_print(*a, **k)
    try: _log.write(' '.join(str(x) for x in a) + '\n'); _log.flush()
    except: pass


def make_lr():
    return LogisticRegression(penalty='elasticnet', solver='saga', C=LR_C,
                              l1_ratio=LR_L1, max_iter=5000, random_state=42)


def select_features(X, y, n_runs=N_RUNS_FS, topn=TOPN):
    """t-test FS on raw NaN-omit data; union of top-N per stratified split."""
    selected = set()
    for i in range(n_runs):
        Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y,
                                            random_state=i)
        pvals = np.full(Xtr.shape[1], 1.0)
        for j, col in enumerate(Xtr.columns):
            g1 = Xtr.loc[ytr == 0, col].dropna()
            g2 = Xtr.loc[ytr == 1, col].dropna()
            if len(g1) >= 2 and len(g2) >= 2:
                _, p = ttest_ind(g1, g2, nan_policy='omit', equal_var=False)
                if np.isfinite(p): pvals[j] = p
        _, q, _, _ = multipletests(pvals, method='fdr_bh')
        top_idx = np.argsort(q)[:topn]
        selected.update(Xtr.columns[top_idx].tolist())
    return selected


def impute_subset(X_sub):
    if X_sub.isna().any().any():
        imp = KNNImputer(n_neighbors=KNN_K)
        arr = imp.fit_transform(X_sub.values)
        return pd.DataFrame(arr, index=X_sub.index, columns=X_sub.columns)
    return X_sub


# ---- Load discovery (RAW, with NaN preserved) ----
print('Loading discovery...')
prot_df, meta_df, _ = load_discovery_data()
print(f'  prot_df: {prot_df.shape}')
mask = meta_df['pooled_category'].isin([CATEGORY1, CATEGORY2])
X_disc = prot_df.loc[meta_df[mask].index].apply(pd.to_numeric, errors='coerce')
y_disc = meta_df.loc[X_disc.index, 'pooled_category'].map({CATEGORY1: 0, CATEGORY2: 1})
print(f'  Discovery binary: {X_disc.shape} (mal={int((y_disc==0).sum())}, ben={int((y_disc==1).sum())})')

# Discovery ORADS (from aligned metadata)
orads_disc = pd.to_numeric(meta_df['O-RADS V-2'] if 'O-RADS V-2' in meta_df.columns else pd.Series(),
                            errors='coerce').reindex(X_disc.index)
print(f'  Discovery ORADS-labeled: {orads_disc.notna().sum()} / {len(orads_disc)}')


# ---- Load val cohorts ----
def load_val_samples(cohort):
    m = load_validation_metadata(cohort)
    raw_dir = get_validation_dir(cohort)
    samples = []
    orads_col = pd.to_numeric(m['O-RADS V-2'] if 'O-RADS V-2' in m.columns
                              else pd.Series(dtype=float), errors='coerce')
    for fname in os.listdir(raw_dir):
        if not fname.endswith('mzML.pg_matrix.tsv'): continue
        try:
            d = pd.read_csv(os.path.join(raw_dir, fname), sep='\t')
        except Exception:
            continue
        if len(d) < 100: continue
        d = d.iloc[:, np.r_[0, 5]]
        d.columns = ['Protein.Group', d.columns[1].split('/')[-1]]
        d = d.set_index('Protein.Group')
        d = np.log10(d).T
        sname = d.index[0].replace('.mzML', '') if '.mzML' in d.index[0] else d.index[0]
        if sname not in m.index: continue
        lbl = m.loc[sname][BETWEEN]
        if lbl not in (CATEGORY1, CATEGORY2): continue
        samples.append({'name': sname, 'data': d, 'label': lbl,
                         'orads': float(orads_col.loc[sname]) if sname in orads_col.index
                                 and pd.notna(orads_col.loc[sname]) else np.nan})
    return samples


print('\nLoading val cohorts...')
vals = {}
for c in COHORTS:
    samples = load_val_samples(c)
    n_or = sum(1 for s in samples if not np.isnan(s['orads']))
    print(f'  {c}: {len(samples)} samples, {n_or} have ORADS')
    vals[c] = samples


# ---- Sequential oracle loop ----
X_grow = X_disc.copy()
y_grow = y_disc.copy()
orads_grow = orads_disc.copy()

print(f'\nmode={MODE}  Initial FS (topn={TOPN}, n_runs={N_RUNS_FS})...')
relaxed = select_features(X_grow, y_grow)
print(f'  Initial relaxed: {len(relaxed)} features')

samples_added = 0
all_preds = {c: [] for c in COHORTS}
t0 = time.time()

for cohort in COHORTS:
    print(f'\n--- {cohort} (n={len(vals[cohort])}) ---')
    for sidx, s in enumerate(vals[cohort], 1):
        name = s['name']
        data = s['data'].iloc[0]   # Series indexed by protein
        true_lbl_enc = 0 if s['label'] == CATEGORY1 else 1
        orads = s['orads']
        had_orads = not np.isnan(orads)

        # ---- prot-only prediction (V2 standard) ----
        detected = set(data.dropna().index)
        avail = sorted(relaxed & detected)
        if len(avail) < MIN_FEATS:
            all_preds[cohort].append(dict(
                sample_id=name, true_label=true_lbl_enc,
                sample_orads=orads if had_orads else None,
                p_mal_prot_only=np.nan, p_mal_prot_plus_orads=np.nan,
                n_used=len(avail), had_orads=had_orads,
                n_train=len(X_grow), status='skipped_too_few'))
            continue

        Xtr_sub = X_grow[avail]
        Xtr_imp = impute_subset(Xtr_sub)
        ytr = y_grow.loc[Xtr_imp.index]
        xte = data[avail].to_numpy().reshape(1, -1)
        model = make_lr()
        model.fit(Xtr_imp.values, ytr.values)
        p_ben_prot = float(model.predict_proba(xte)[:, 1][0])
        p_mal_prot = 1.0 - p_ben_prot   # P(Malignant) — to mirror v1 paper_orads_v2 schema

        # ---- prot + ORADS prediction (if ORADS available) ----
        if had_orads:
            # Restrict training to ORADS-labeled rows
            orads_mask = orads_grow.notna()
            if orads_mask.sum() >= 20 and y_grow[orads_mask].nunique() == 2:
                rows_idx = X_grow.index[orads_mask]
                Xtr_o = X_grow.loc[rows_idx, avail]
                Xtr_o_imp = impute_subset(Xtr_o)
                Xtr_o_imp = Xtr_o_imp.copy()
                Xtr_o_imp['__ORADS__'] = orads_grow.loc[rows_idx].values
                ytr_o = y_grow.loc[rows_idx]
                xte_o = np.concatenate([data[avail].values, [orads]]).reshape(1, -1)
                model_o = make_lr()
                model_o.fit(Xtr_o_imp.values, ytr_o.values)
                p_ben_orads = float(model_o.predict_proba(xte_o)[:, 1][0])
                p_mal_orads = 1.0 - p_ben_orads
            else:
                p_mal_orads = p_mal_prot
        else:
            p_mal_orads = p_mal_prot

        all_preds[cohort].append(dict(
            sample_id=name, true_label=true_lbl_enc,
            sample_orads=orads if had_orads else None,
            p_mal_prot_only=p_mal_prot, p_mal_prot_plus_orads=p_mal_orads,
            n_used=len(avail), had_orads=had_orads,
            n_train=len(X_grow), status='ok'))

        if MODE == 'oracle':
            # Append val sample to growing training (oracle: true label)
            new_row = pd.DataFrame(index=[name], columns=X_grow.columns, dtype=float)
            for col in s['data'].columns:
                if col in X_grow.columns:
                    new_row.loc[name, col] = s['data'][col].iloc[0]
            X_grow = pd.concat([X_grow, new_row])
            y_grow = pd.concat([y_grow, pd.Series([true_lbl_enc], index=[name])])
            orads_grow = pd.concat([orads_grow, pd.Series([orads if had_orads else np.nan],
                                                           index=[name])])
            samples_added += 1

            if samples_added % UPDATE_EVERY == 0:
                relaxed = select_features(X_grow, y_grow)

        if sidx % 25 == 0 or sidx == len(vals[cohort]):
            elapsed = time.time() - t0
            print(f'  [{cohort}][{sidx}/{len(vals[cohort])}] p_prot={p_mal_prot:.3f} '
                  f'p_orads={p_mal_orads:.3f} had_orads={had_orads} '
                  f'n_train={len(X_grow)} feats={len(relaxed)} ({elapsed:.0f}s)')

    # Save checkpoint per cohort
    df = pd.DataFrame(all_preds[cohort])
    out_path = RES_DIR / f'paper_orads_v2_{cohort}_predictions.tsv'
    df.to_csv(out_path, sep='\t', index=False)
    print(f'  Saved: {out_path.name}')


# ---- AUC summary ----
print('\n' + '=' * 72)
print('AUC summary (V2 + ORADS, topn={})'.format(TOPN))
print('=' * 72)
from sklearn.metrics import roc_auc_score
for cohort in COHORTS:
    df = pd.DataFrame(all_preds[cohort])
    if not len(df): continue
    df_ok = df.dropna(subset=['p_mal_prot_only'])
    if len(df_ok) < 5 or df_ok['true_label'].nunique() < 2: continue
    # paper_orads_v2 schema: true_label 0=Malignant, 1=Benign
    # p_mal_* is P(Malignant) → use ROC with positive class = malignant
    y = (df_ok['true_label'] == 0).astype(int).values   # 1 = mal as positive
    auc_p = roc_auc_score(y, df_ok['p_mal_prot_only'].values)
    auc_o = roc_auc_score(y, df_ok['p_mal_prot_plus_orads'].values)
    n_or = int(df_ok['had_orads'].sum())
    print(f'  {cohort:6s} n={len(df_ok):>3} | prot={auc_p:.4f} prot+ORADS={auc_o:.4f} '
          f'Δ={auc_o-auc_p:+.4f} | n_with_orads={n_or}')

print(f'\nTotal time: {(time.time() - t0) / 60:.1f} min')
print('DONE.')
_log.close()
