"""Discovery five-fold CV of the ADAPT-MS classifier (Basic mode) over the feature-count grid
(Supplementary Figure S7).

The number of features per split (top-N) should be justified on discovery data alone, without
looking at the validation cohorts. This script repeats the discovery cross-validation of
`stats_discovery_cv.py` for every top-N of the validation grid (`model_01_feature_count_sweep.py`),
so Supplementary Figure S7 can show the discovery-CV curve next to the validation curves.

Same machinery as `stats_discovery_cv.py`:
  * stratified 5-fold split of the binary discovery set (malignant vs benign), seed 42;
    the same folds for every top-N;
  * feature selection INSIDE every fold (the classifier is built on the training folds only);
  * held-out samples scored one at a time through `classify_validation_set`, keeping their
    missingness, as a single-sample validation search would;
  * ElasticNet C=1.0, l1_ratio=0.9, FS 10 runs x top-N, KNN k=5, mode 'basic'.

Reads   discovery aligned tables
Writes  config.CACHES/discovery_cv_topn_predictions.tsv   (per held-out sample, per top-N)
        config.CACHES/discovery_cv_topn_summary.tsv       (per fold and pooled, per top-N)

Run:  OVCA_SET=recal python src/stats_discovery_cv_topn.py
"""
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config  # noqa: E402
from utils.paper_utils import load_discovery_data  # noqa: E402
from utils.SequentialOvCaClassifierV2 import SequentialOvCaClassifierV2  # noqa: E402

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

RES = str(config.CACHES)
os.makedirs(RES, exist_ok=True)
BETWEEN = 'pooled_category'
CATEGORY1, CATEGORY2 = 'Malignant', 'Benign adnexal mass'      # 0 = malignant, 1 = benign
N_SPLITS, SEED = 5, 42
TOPN_GRID = [5, 20, 50, 75, 100, 125, 150, 200]
WORKERS = int(os.environ.get('OVCA_WORKERS', '8'))

prot_df, meta_df, gene_dict = load_discovery_data()
mask = meta_df[BETWEEN].isin([CATEGORY1, CATEGORY2])
X = prot_df.loc[meta_df.index[mask]].apply(pd.to_numeric, errors='coerce')
lab = meta_df.loc[X.index, BETWEEN]
y = lab.map({CATEGORY1: 0, CATEGORY2: 1}).astype(int)
print(f'discovery binary set: {X.shape[0]} samples (malignant {int((y == 0).sum())}, '
      f'benign {int((y == 1).sum())})', flush=True)
folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X, y))


def metrics(yy, pp, t=0.5):
    """AUC and the operating metrics at threshold t; yy 1 = malignant, pp = P(malignant)."""
    call = pp >= t
    tp, fn = int((call & (yy == 1)).sum()), int((~call & (yy == 1)).sum())
    tn, fp = int((~call & (yy == 0)).sum()), int((call & (yy == 0)).sum())
    div = lambda a, b: a / b if b else np.nan  # noqa: E731
    return dict(AUC=roc_auc_score(yy, pp) if len(np.unique(yy)) > 1 else np.nan,
                Sens=div(tp, tp + fn), Spec=div(tn, tn + fp),
                PPV=div(tp, tp + fp), NPV=div(tn, tn + fn))


def run(topn, fold):
    tr, te = folds[fold - 1]
    tr_idx, te_idx = X.index[tr], X.index[te]
    clf = SequentialOvCaClassifierV2(
        prot_df=prot_df.loc[tr_idx], cat_df=meta_df.loc[tr_idx], between=BETWEEN,
        mode='basic', penalty='elasticnet', C=1.0, l1_ratio=0.9,
        update_features_every=10, min_features_for_fit=5, knn_neighbors=5,
        random_state=SEED)
    clf.prepare_discovery_data(CATEGORY1, CATEGORY2)
    clf.select_features(n_runs=10, topn_features=topn)
    held = [{'name': s, 'data': X.loc[[s]].dropna(axis=1), 'label': lab.loc[s]}
            for s in te_idx]
    res = clf.classify_validation_set(held, dataset_name=f'top{topn} fold{fold}',
                                      n_runs=10, topn_features=topn, progress=False)
    yy = 1 - res['true_label_encoded'].values
    pp = 1.0 - res['probability'].values
    preds = pd.DataFrame(dict(topn=topn, fold=fold, sample=res['sample'].values,
                              y_mal=yy.astype(int), p_mal=pp))
    summ = dict(topn=topn, fold=fold, n=len(res), n_malignant=int(yy.sum()),
                n_relaxed=len(clf.selected_features), **metrics(yy, pp))
    return preds, summ


t0 = time.time()
P, S = [], []
jobs = [(n, f) for n in TOPN_GRID for f in range(1, N_SPLITS + 1)]
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    fut = {ex.submit(run, n, f): (n, f) for n, f in jobs}
    for k, fu in enumerate(as_completed(fut), 1):
        preds, summ = fu.result()
        P.append(preds)
        S.append(summ)
        print(f'  [{k}/{len(jobs)}] top-N {summ["topn"]:>3} fold {summ["fold"]}: '
              f'AUC {summ["AUC"]:.3f}  ({time.time() - t0:.0f}s)', flush=True)

P = pd.concat(P).sort_values(['topn', 'fold', 'sample'])
S = pd.DataFrame(S).sort_values(['topn', 'fold'])
pooled = []
for n, d in P.groupby('topn'):
    m = metrics(d['y_mal'].values, d['p_mal'].values)
    f = S[S['topn'] == n]
    pooled.append(dict(topn=n, fold='pooled', n=len(d), n_malignant=int(d['y_mal'].sum()),
                       n_relaxed=f['n_relaxed'].mean(), **m,
                       AUC_fold_mean=f['AUC'].mean(), AUC_fold_sd=f['AUC'].std()))
S = pd.concat([S, pd.DataFrame(pooled)], ignore_index=True)
P.to_csv(os.path.join(RES, 'discovery_cv_topn_predictions.tsv'), sep='\t', index=False,
         float_format='%.6f')
S.to_csv(os.path.join(RES, 'discovery_cv_topn_summary.tsv'), sep='\t', index=False,
         float_format='%.4f')

print('\nDiscovery 5-fold CV, ADAPT-MS classifier, by top-N (pooled out-of-fold; fold mean +/- SD)')
for r in pooled:
    print(f'  top-N {r["topn"]:>3}: AUC {r["AUC"]:.3f} | folds {r["AUC_fold_mean"]:.3f} '
          f'+/- {r["AUC_fold_sd"]:.3f} | sens {r["Sens"]:.3f} spec {r["Spec"]:.3f}')
best = max(pooled, key=lambda r: r['AUC'])
print(f'best pooled discovery-CV AUC at top-N {best["topn"]} ({best["AUC"]:.3f})')
print('wrote discovery_cv_topn_predictions.tsv + discovery_cv_topn_summary.tsv')
