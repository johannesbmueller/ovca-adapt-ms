"""Re-run the classifier, O-RADS and feature-usage caches for ONE alternative analysis.

Selected with the OVCA_VARIANT environment variable:
  noMtO    benign vs malignant only, dropping the MetToOv samples
  covfilt  a covariate-homogeneous subgroup

Every cache it writes carries the variant suffix, so the published caches are untouched.
The Supplementary Figure S4 and Figure 3 scripts read the same variable and pick up the suffixed caches.

    python model_06_alternative_variants.py noMtO
    python model_06_alternative_variants.py covfilt

Produces (suffix = variant):
    ADAPT_MS_EN_Sequential_{sfx}_results.pkl        (oracle topn125)   -> Figure 3
    ADAPT_MS_EN_Basic_{sfx}_results.pkl             (basic  topn75)    -> Figure 3
    results/caches/paper_orads_v2_{cohort}_{sfx}_predictions.tsv  -> Figure 4
    results/caches/figure4e_feature_usage_{sfx}.tsv + _summary    -> Figure 3 E/F

Only the two headline configs are run (oracle topn=config.TOPN_SEQUENTIAL, basic topn=config.TOPN_BASIC), not the
full grid. The malignant/benign class definition, LR hyper-params, FS and KNN
settings match the canonical pipeline exactly; the ONLY change is which samples
enter training (discovery) and scoring (validation).

Reads
  discovery + validation aligned tables; utils/variant_utils.py row filters

Writes
  config.CACHES/*_{noMtO,covfilt}_* (classifier pickles, O-RADS predictions,
  feature-usage table and summary)
"""
import os, sys, time, pickle, warnings, json
from pathlib import Path
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import (load_discovery_data, load_validation_metadata,
                         get_validation_dir, ALIGNED_DIR)
from utils.variant_utils import (VARIANTS, compute_age_bounds, keep_row,
                            filter_discovery_index)

CATEGORY1 = 'Malignant'
CATEGORY2 = 'Benign adnexal mass'
BETWEEN = 'pooled_category'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
OUT_DIR = Path(str(config.CACHES))
RES_DIR = OUT_DIR

if len(sys.argv) < 2 or sys.argv[1] not in VARIANTS:
    raise SystemExit(f'usage: python model_06_alternative_variants.py {{{"|".join(VARIANTS)}}}')
VARIANT = sys.argv[1]
SFX = VARIANTS[VARIANT]['suffix']
print(f'==== VARIANT: {VARIANT} ({VARIANTS[VARIANT]["title"]}) ====', flush=True)


# ---------------------------------------------------------------------------
# Shared: discovery load + filter, age bounds
# ---------------------------------------------------------------------------
prot_df_full, meta_df_full, gene_dict = load_discovery_data()
AGE_BOUNDS = compute_age_bounds(meta_df_full)
print(f'age bounds (covfilt): {AGE_BOUNDS}', flush=True)
keep_idx = filter_discovery_index(VARIANT, meta_df_full, AGE_BOUNDS)
prot_df = prot_df_full.loc[keep_idx]
meta_df = meta_df_full.loc[keep_idx]
_binmask = meta_df[BETWEEN].isin([CATEGORY1, CATEGORY2])
print(f'discovery: full={len(meta_df_full)} -> filtered={len(meta_df)} '
      f'(binary {int(_binmask.sum())}: '
      f'mal={int((meta_df.loc[_binmask, BETWEEN]==CATEGORY1).sum())}, '
      f'ben={int((meta_df.loc[_binmask, BETWEEN]==CATEGORY2).sum())})', flush=True)


def _val_meta(cohort):
    return load_validation_metadata(cohort)


def _sample_kept(m, sname, cohort):
    """Apply the variant filter to a validation sample using its metadata row."""
    if sname not in m.index:
        return False
    r = m.loc[sname]
    return keep_row(VARIANT,
                    sample_category=r.get('Sample category'),
                    pooled_category=r.get('pooled_category'),
                    cohort=cohort,
                    bmi=r.get('Body mass index'),
                    age=r.get('Patient age'),
                    meno=r.get('Menopausal status'),
                    age_bounds=AGE_BOUNDS)


def load_val_raw(cohort, want_orads=False):
    """Load per-sample DIA-NN pg_matrix rows for a cohort, keeping only binary
    samples that pass the variant filter."""
    m = _val_meta(cohort)
    raw_dir = get_validation_dir(cohort)
    orads_col = None
    if want_orads:
        orads_col = pd.to_numeric(m['O-RADS V-2'] if 'O-RADS V-2' in m.columns
                                  else pd.Series(dtype=float), errors='coerce')
    samples = []
    for fname in os.listdir(raw_dir):
        if not fname.endswith('mzML.pg_matrix.tsv'):
            continue
        try:
            d = pd.read_csv(os.path.join(raw_dir, fname), sep='\t')
        except Exception:
            continue
        if len(d) < 100:
            continue
        d = d.iloc[:, np.r_[0, 5]]
        d.columns = ['Protein.Group', d.columns[1].split('/')[-1]]
        d = d.set_index('Protein.Group')
        d = np.log10(d).T
        sname = d.index[0].replace('.mzML', '') if '.mzML' in d.index[0] else d.index[0]
        if sname not in m.index:
            continue
        lbl = m.loc[sname][BETWEEN]
        if lbl not in (CATEGORY1, CATEGORY2):
            continue
        if not _sample_kept(m, sname, cohort):
            continue
        s = {'name': sname, 'data': d, 'label': lbl}
        if want_orads:
            o = orads_col.loc[sname] if sname in orads_col.index else np.nan
            s['orads'] = float(o) if pd.notna(o) else np.nan
        samples.append(s)
    return samples


# ===========================================================================
# PART 1 — classifier (oracle topn125 + basic topn75) -> Supplementary Figure S4 pkls
# ===========================================================================
def run_classifier():
    from utils.SequentialOvCaClassifierV2 import SequentialOvCaClassifierV2
    configs = [('oracle', config.TOPN_SEQUENTIAL, OUT_DIR / f'ADAPT_MS_EN_Sequential_{SFX}_results.pkl'),
               ('basic',   config.TOPN_BASIC, OUT_DIR / f'ADAPT_MS_EN_Basic_{SFX}_results.pkl')]
    val_cache = {}
    for mode, topn, out_pkl in configs:
        t0 = time.time()
        print(f'\n[classifier] mode={mode} topn={topn} -> {out_pkl.name}', flush=True)
        clf = SequentialOvCaClassifierV2(
            prot_df=prot_df, cat_df=meta_df, between=BETWEEN,
            mode=mode, penalty='elasticnet', C=1.0, l1_ratio=0.9,
            update_features_every=10, min_features_for_fit=5,
            knn_neighbors=5, random_state=42)
        clf.prepare_discovery_data(CATEGORY1, CATEGORY2)
        clf.select_features(n_runs=10, topn_features=topn)
        all_results, all_metrics, all_rocs = {}, [], {}
        for cohort in COHORTS:
            if cohort not in val_cache:
                val_cache[cohort] = load_val_raw(cohort)
            samples = val_cache[cohort]
            results = clf.classify_validation_set(
                samples, dataset_name=cohort, n_runs=10, topn_features=topn, progress=False)
            metrics, roc = clf.calculate_metrics(results, dataset_name=cohort)
            all_results[cohort] = results
            all_metrics.append(metrics)
            all_rocs[cohort] = roc
            print(f'   {cohort}: n={metrics.get("N")} AUC={metrics.get("AUC", float("nan")):.3f}', flush=True)
        with open(out_pkl, 'wb') as fh:
            pickle.dump({'all_results': all_results, 'all_metrics': all_metrics,
                         'all_rocs': all_rocs, 'topn': topn, 'mode': mode,
                         'variant': VARIANT}, fh)
        print(f'   saved {out_pkl.name} ({time.time()-t0:.0f}s)', flush=True)


# ===========================================================================
# PART 2 — ORADS sequential-oracle pipeline -> Figure 3 TSVs
# ===========================================================================
def run_orads():
    from sklearn.linear_model import LogisticRegression
    from sklearn.impute import KNNImputer
    from sklearn.model_selection import train_test_split
    from scipy.stats import ttest_ind
    from statsmodels.stats.multitest import multipletests
    from sklearn.metrics import roc_auc_score
    TOPN, N_RUNS_FS, UPDATE_EVERY, MIN_FEATS, KNN_K = config.TOPN_SEQUENTIAL, 10, 10, 5, 5

    def make_lr():
        return LogisticRegression(penalty='elasticnet', solver='saga', C=1.0,
                                  l1_ratio=0.9, max_iter=5000, random_state=42)

    def select_features(X, y):
        selected = set()
        for i in range(N_RUNS_FS):
            Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=i)
            pvals = np.full(Xtr.shape[1], 1.0)
            for j, col in enumerate(Xtr.columns):
                g1 = Xtr.loc[ytr == 0, col].dropna(); g2 = Xtr.loc[ytr == 1, col].dropna()
                if len(g1) >= 2 and len(g2) >= 2:
                    _, p = ttest_ind(g1, g2, nan_policy='omit', equal_var=False)
                    if np.isfinite(p): pvals[j] = p
            _, q, _, _ = multipletests(pvals, method='fdr_bh')
            selected.update(Xtr.columns[np.argsort(q)[:TOPN]].tolist())
        return selected

    def impute_subset(X_sub):
        if X_sub.isna().any().any():
            arr = KNNImputer(n_neighbors=KNN_K).fit_transform(X_sub.values)
            return pd.DataFrame(arr, index=X_sub.index, columns=X_sub.columns)
        return X_sub

    print('\n[orads] preparing discovery...', flush=True)
    mask = meta_df['pooled_category'].isin([CATEGORY1, CATEGORY2])
    X_disc = prot_df.loc[meta_df[mask].index].apply(pd.to_numeric, errors='coerce')
    y_disc = meta_df.loc[X_disc.index, 'pooled_category'].map({CATEGORY1: 0, CATEGORY2: 1})
    orads_disc = pd.to_numeric(meta_df['O-RADS V-2'] if 'O-RADS V-2' in meta_df.columns
                               else pd.Series(dtype=float), errors='coerce').reindex(X_disc.index)
    print(f'   discovery binary {X_disc.shape} (mal={int((y_disc==0).sum())}, ben={int((y_disc==1).sum())}); '
          f'ORADS-labeled {int(orads_disc.notna().sum())}', flush=True)

    vals = {c: load_val_raw(c, want_orads=True) for c in COHORTS}
    for c in COHORTS:
        print(f'   {c}: {len(vals[c])} samples ({sum(1 for s in vals[c] if not np.isnan(s["orads"]))} ORADS)', flush=True)

    X_grow, y_grow, orads_grow = X_disc.copy(), y_disc.copy(), orads_disc.copy()
    relaxed = select_features(X_grow, y_grow)
    print(f'   initial relaxed: {len(relaxed)}', flush=True)
    samples_added = 0
    all_preds = {}
    for cohort in COHORTS:
        preds = []
        for s in vals[cohort]:
            name = s['name']; data = s['data'].iloc[0]
            true_enc = 0 if s['label'] == CATEGORY1 else 1
            orads = s['orads']; had = not np.isnan(orads)
            detected = set(data.dropna().index)
            avail = sorted(relaxed & detected)
            if len(avail) < MIN_FEATS:
                preds.append(dict(sample_id=name, true_label=true_enc,
                                  sample_orads=orads if had else None,
                                  p_mal_prot_only=np.nan, p_mal_prot_plus_orads=np.nan,
                                  n_used=len(avail), had_orads=had, n_train=len(X_grow),
                                  status='skipped_too_few'))
                continue
            Xtr_imp = impute_subset(X_grow[avail]); ytr = y_grow.loc[Xtr_imp.index]
            xte = data[avail].to_numpy().reshape(1, -1)
            model = make_lr(); model.fit(Xtr_imp.values, ytr.values)
            p_mal = 1.0 - float(model.predict_proba(xte)[:, 1][0])
            if had:
                om = orads_grow.notna()
                if om.sum() >= 20 and y_grow[om].nunique() == 2:
                    ridx = X_grow.index[om]
                    Xo = impute_subset(X_grow.loc[ridx, avail]).copy()
                    Xo['__ORADS__'] = orads_grow.loc[ridx].values
                    xteo = np.concatenate([data[avail].values, [orads]]).reshape(1, -1)
                    mo = make_lr(); mo.fit(Xo.values, y_grow.loc[ridx].values)
                    p_mal_o = 1.0 - float(mo.predict_proba(xteo)[:, 1][0])
                else:
                    p_mal_o = p_mal
            else:
                p_mal_o = p_mal
            preds.append(dict(sample_id=name, true_label=true_enc,
                              sample_orads=orads if had else None,
                              p_mal_prot_only=p_mal, p_mal_prot_plus_orads=p_mal_o,
                              n_used=len(avail), had_orads=had, n_train=len(X_grow), status='ok'))
            new_row = pd.DataFrame(index=[name], columns=X_grow.columns, dtype=float)
            for col in s['data'].columns:
                if col in X_grow.columns:
                    new_row.loc[name, col] = s['data'][col].iloc[0]
            X_grow = pd.concat([X_grow, new_row])
            y_grow = pd.concat([y_grow, pd.Series([true_enc], index=[name])])
            orads_grow = pd.concat([orads_grow, pd.Series([orads if had else np.nan], index=[name])])
            samples_added += 1
            if samples_added % UPDATE_EVERY == 0:
                relaxed = select_features(X_grow, y_grow)
        df = pd.DataFrame(preds)
        out_path = RES_DIR / f'paper_orads_v2_{cohort}_{SFX}_predictions.tsv'
        df.to_csv(out_path, sep='\t', index=False)
        all_preds[cohort] = df
        # quick AUC
        ok = df.dropna(subset=['p_mal_prot_only']) if len(df) else df
        if len(ok) >= 5 and ok['true_label'].nunique() == 2:
            y = (ok['true_label'] == 0).astype(int).values
            auc = roc_auc_score(y, ok['p_mal_prot_only'].values)
            print(f'   {cohort}: n={len(ok)} prot AUC={auc:.3f} -> {out_path.name}', flush=True)
        else:
            print(f'   {cohort}: n={len(ok)} (AUC n/a) -> {out_path.name}', flush=True)


# ===========================================================================
# PART 3 — Supplementary Figure S4E artifacts (per-sample feature usage) for the variant
# ===========================================================================
def run_figure4e():
    from sklearn.linear_model import LogisticRegression
    from sklearn.impute import KNNImputer
    from sklearn.model_selection import train_test_split
    from scipy.stats import ttest_ind
    from statsmodels.stats.multitest import multipletests
    TOPN, NRUNS = config.TOPN_SEQUENTIAL, 10
    print('\n[fig4e] preparing...', flush=True)
    mask = meta_df[BETWEEN].isin([CATEGORY1, CATEGORY2])
    Xd = prot_df.loc[meta_df[mask].index].apply(pd.to_numeric, errors='coerce')
    yd = meta_df.loc[Xd.index, BETWEEN].map({CATEGORY1: 0, CATEGORY2: 1})

    def select_features(X, y):
        sel = set()
        for i in range(NRUNS):
            Xt, _, yt, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=i)
            pv = np.full(Xt.shape[1], 1.0)
            for j, col in enumerate(Xt.columns):
                g1 = Xt.loc[yt == 0, col].dropna(); g2 = Xt.loc[yt == 1, col].dropna()
                if len(g1) >= 2 and len(g2) >= 2:
                    _, p = ttest_ind(g1, g2, nan_policy='omit', equal_var=False)
                    if np.isfinite(p): pv[j] = p
            _, q, _, _ = multipletests(pv, method='fdr_bh')
            sel.update(Xt.columns[np.argsort(q)[:TOPN]].tolist())
        return sorted(sel)

    relaxed = select_features(Xd, yd)
    Xd_imp = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(Xd[relaxed]),
                          index=Xd.index, columns=relaxed)
    val_samples = []
    for c in COHORTS:
        vp = pd.read_csv(f'{ALIGNED_DIR}/OvCa_{c}_prot_aligned.txt', sep='\t', index_col=0)
        mc = load_validation_metadata(c)   # policy exclusions + plasma runs only
        pooled = mc['pooled_category'] if 'pooled_category' in mc.columns else mc.get('Sample category')
        binm = pooled.isin([CATEGORY1, CATEGORY2, 'Malignant/ borderline adnexal mass',
                            'Malignant/Borderlineadnexal  mass', 'Extraovarian malignancy'])
        idx = mc[binm].index.intersection(vp.index)
        for sid in idx:
            r = mc.loc[sid]
            if not keep_row(VARIANT, sample_category=r.get('Sample category'),
                            pooled_category=r.get('pooled_category'), cohort=c,
                            bmi=r.get('Body mass index'), age=r.get('Patient age'),
                            meno=r.get('Menopausal status'), age_bounds=AGE_BOUNDS):
                continue
            val_samples.append((c, sid, vp.loc[sid]))
    n_samples = len(val_samples)
    print(f'   relaxed={len(relaxed)} val_samples={n_samples}', flush=True)
    usage_count = pd.Series(0, index=relaxed, dtype=int)
    coef_sum = pd.Series(0.0, index=relaxed); coef_n = pd.Series(0, index=relaxed, dtype=int)
    feats_per_sample = []; never = set(relaxed)
    for k, (c, sid, row) in enumerate(val_samples):
        detected = set(row.dropna().index)
        avail = [f for f in relaxed if f in detected]
        feats_per_sample.append(len(avail))
        if len(avail) < 5:
            continue
        never -= set(avail); usage_count[avail] += 1
        model = LogisticRegression(penalty='elasticnet', solver='saga', C=1.0,
                                   l1_ratio=0.9, max_iter=5000, random_state=42)
        model.fit(Xd_imp[avail].values, yd.values)
        for f, cf in zip(avail, model.coef_[0]):
            coef_sum[f] += cf; coef_n[f] += 1
    usage_frac = usage_count / max(n_samples, 1)
    mean_coef = coef_sum / coef_n.replace(0, np.nan)
    used = usage_count[usage_count > 0].index.tolist()
    out = pd.DataFrame({
        'Protein': used, 'Gene': [gene_dict.get(p, p) for p in used],
        'usage_pct': (usage_frac[used] * 100).values,
        'mean_coef': mean_coef[used].values,
        'abs_mean_coef': mean_coef[used].abs().values,
        'n_samples_used': usage_count[used].values,
    }).sort_values('abs_mean_coef', ascending=False)
    out.to_csv(RES_DIR / f'figure4e_feature_usage_{SFX}.tsv', sep='\t', index=False, float_format='%.5f')
    json.dump({'feats_per_sample': [int(v) for v in feats_per_sample],
               'n_excluded': int(len(never)), 'n_used': int(len(used)),
               'median_feats': int(np.median(feats_per_sample)) if feats_per_sample else 0,
               'n_samples': int(n_samples)},
              open(RES_DIR / f'figure4e_summary_{SFX}.json', 'w'))
    print(f'   fig4e: used={len(used)} excluded={len(never)} '
          f'median_feats={int(np.median(feats_per_sample)) if feats_per_sample else 0}', flush=True)


if __name__ == '__main__':
    t0 = time.time()
    run_classifier()
    run_orads()
    run_figure4e()
    print(f'\n==== VARIANT {VARIANT} DONE in {(time.time()-t0)/60:.1f} min ====', flush=True)
