"""Five-fold cross-validated ADAPT-MS on the discovery cohort.

Supplies the held-out discovery curve drawn in Supplementary Figure S4 B.

Purpose : show that the classifier performs similarly on held-out discovery samples
and on the independent validation cohorts, i.e. that it generalises rather than exploiting
something specific to the validation data.

For the comparison to mean anything, the discovery estimate has to be produced by the SAME
machinery as the validation estimate:

  * Feature selection happens INSIDE every fold. `SequentialOvCaClassifierV2` is
    constructed on the training folds only, so `prepare_discovery_data` +
    `select_features` never see the held-out samples. Selecting the relaxed list on all
    of discovery first and then cross-validating would leak and inflate the AUC.
  * Held-out samples go through `classify_validation_set`, the same per-sample adaptive
    path the validation cohorts use: for each sample the model is refit on
    (relaxed list) INTERSECT (proteins measured in that sample), with no imputation of
    the held-out sample.
  * Discovery missingness is preserved, so a held-out discovery sample presents a
    variable feature space exactly as a single-sample validation search does.
  * Same hyper-parameters as the paper run (`model_06_alternative_variants.py`): ElasticNet C=1.0,
    l1_ratio=0.9, FS 10 runs x top-N, update_features_every=10, KNN k=5, seed 42.

Both configurations are run so each can be compared with its own validation counterpart:
oracle/sequential (config.TOPN_SEQUENTIAL) and basic (config.TOPN_BASIC).

Reads
  discovery aligned tables

Writes
  config.CACHES/discovery_cv_predictions.tsv, discovery_cv_summary.tsv
"""
import sys, os, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from utils.paper_utils import load_discovery_data
from utils.SequentialOvCaClassifierV2 import SequentialOvCaClassifierV2

RES = str(config.CACHES)
os.makedirs(RES, exist_ok=True)
BETWEEN = 'pooled_category'
CATEGORY1, CATEGORY2 = 'Malignant', 'Benign adnexal mass'      # 0 = malignant, 1 = benign
N_SPLITS = 5
SEED = 42
CONFIGS = [('oracle', config.TOPN_SEQUENTIAL), ('basic', config.TOPN_BASIC)]

prot_df, meta_df, gene_dict = load_discovery_data()
mask = meta_df[BETWEEN].isin([CATEGORY1, CATEGORY2])
X = prot_df.loc[meta_df.index[mask]].apply(pd.to_numeric, errors='coerce')
lab = meta_df.loc[X.index, BETWEEN]
y = lab.map({CATEGORY1: 0, CATEGORY2: 1}).astype(int)
print(f'discovery binary set: {X.shape[0]} samples x {X.shape[1]} proteins '
      f'(malignant {int((y == 0).sum())}, benign {int((y == 1).sum())})')
print(f'missingness: {X.isna().mean().mean():.1%} — held-out samples keep it, as a '
      f'single-sample validation search would')

rows, summary = [], []
for mode, topn in CONFIGS:
    print(f'\n{"=" * 78}\n{mode} (topn={topn}), {N_SPLITS}-fold CV\n{"=" * 78}', flush=True)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    t0 = time.time()
    for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
        tr_idx, te_idx = X.index[tr], X.index[te]

        # --- classifier sees ONLY the training folds: FS is inside the fold ---
        clf = SequentialOvCaClassifierV2(
            prot_df=prot_df.loc[tr_idx], cat_df=meta_df.loc[tr_idx], between=BETWEEN,
            mode=mode, penalty='elasticnet', C=1.0, l1_ratio=0.9,
            update_features_every=10, min_features_for_fit=5,
            knn_neighbors=5, random_state=SEED)
        clf.prepare_discovery_data(CATEGORY1, CATEGORY2)
        clf.select_features(n_runs=10, topn_features=topn)

        # --- held-out samples presented one at a time, missingness intact ---
        held = []
        for s in te_idx:
            row = X.loc[[s]].dropna(axis=1)          # only proteins measured in this sample
            held.append({'name': s, 'data': row, 'label': lab.loc[s]})
        res = clf.classify_validation_set(held, dataset_name=f'{mode} fold{fold}',
                                          n_runs=10, topn_features=topn, progress=False)

        yy = 1 - res['true_label_encoded'].values          # 1 = malignant
        pp = 1.0 - res['probability'].values               # P(malignant)
        auc = roc_auc_score(yy, pp) if len(np.unique(yy)) > 1 else np.nan
        print(f'  fold {fold}: n={len(res)} (mal {int(yy.sum())}) '
              f'relaxed={len(clf.selected_features)} AUC={auc:.3f}', flush=True)
        summary.append(dict(mode=mode, topn=topn, fold=fold, n=len(res),
                            n_malignant=int(yy.sum()), n_relaxed=len(clf.selected_features),
                            auc=auc))
        for s, t, p in zip(res['sample'].values, yy, pp):
            rows.append(dict(mode=mode, fold=fold, sample=s, y_mal=int(t), p_mal=float(p)))
    print(f'  ({time.time() - t0:.0f}s)', flush=True)

P = pd.DataFrame(rows)
P.to_csv(os.path.join(RES, 'discovery_cv_predictions.tsv'), sep='\t', index=False,
         float_format='%.6f')

S = pd.DataFrame(summary)
print(f'\n{"=" * 78}\nPOOLED out-of-fold performance\n{"=" * 78}')
pooled_rows = []
for mode, topn in CONFIGS:
    d = P[P['mode'] == mode]
    pooled = roc_auc_score(d['y_mal'], d['p_mal'])
    per_fold = S.loc[S['mode'] == mode, 'auc']
    print(f'{mode:<8} pooled AUC {pooled:.3f} | per-fold mean {per_fold.mean():.3f} '
          f'+/- {per_fold.std():.3f} (range {per_fold.min():.3f}-{per_fold.max():.3f}) '
          f'| n={len(d)}')
    pooled_rows.append(dict(mode=mode, topn=topn, fold='pooled', n=len(d),
                            n_malignant=int(d['y_mal'].sum()), n_relaxed=np.nan,
                            auc=pooled))
pd.concat([S, pd.DataFrame(pooled_rows)], ignore_index=True).to_csv(
    os.path.join(RES, 'discovery_cv_summary.tsv'), sep='\t', index=False,
    float_format='%.4f')
print(f'\nwrote discovery_cv_predictions.tsv + discovery_cv_summary.tsv')
