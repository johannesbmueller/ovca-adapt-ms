"""One fixed ElasticNet against the per-sample refit.

Isolates what refitting buys. A single model trained once on the discovery cohort must
substitute training means for every protein an incoming sample did not quantify; the
per-sample refit only ever uses proteins that were actually measured. Everything else --
feature selection, samples, seeds, task -- is held constant.

ADAPT-MS differs from a conventional classifier in two ways at once: (1) it adapts the
feature set to whatever each sample actually quantifies, and (2) it refits the model for every
sample (and, in the sequential configuration, grows the training set with confirmed labels).
Comparing ADAPT-MS with a fixed model trained on a fixed panel confounds the two. This script
holds everything else constant and varies only (2).

The static model:
  * one ElasticNet fitted ONCE on the discovery matrix restricted to the relaxed feature list
  * the training matrix is KNN-imputed — that is training data, the same thing every ADAPT-MS
    refit does internally
  * at inference, any relaxed feature not quantified in the incoming sample is set to its
    discovery training mean, a stored constant, so the feature carries no information for
    that sample

NOT standardized, deliberately. The original design z-scored the features so that an
unmeasured feature becomes exactly 0 and drops out of the linear predictor. That is elegant,
but ADAPT-MS does not standardize, so a standardized static model would differ from it in two
ways at once and would no longer isolate the refit. It also fails badly here: validation
values sit on a slightly different scale from the ComBat-corrected discovery matrix (median
|z| 1.05 versus 0.59), and summed over ~117 non-zero coefficients that offset saturates the
logistic, pinning predictions at exactly 0 and 1 and collapsing the ranking to chance. The
z-scored variant is therefore computed and reported as a DIAGNOSTIC of that fragility, not as
the comparator. Substituting the training mean on the raw scale is the same idea — the term
contributes a constant and carries no sample-specific information — while keeping
preprocessing identical to ADAPT-MS.

Nothing about inference touches a matrix of test samples: a single incoming sample is scored
from its own quantified list plus constants computed once on discovery. It is as deployable as
ADAPT-MS, and it is the honest baseline for "why refit at all?".

Feature selection, hyper-parameters, seeds, the binary task and the training samples are taken
from SequentialOvCaClassifierV2 itself, so the only difference from ADAPT-MS Basic is the
fixed model. Both relaxed-list sizes are run: config.TOPN_SEQUENTIAL (matching Sequential) and config.TOPN_BASIC
(matching Basic), so each ADAPT-MS configuration has a like-for-like static counterpart.

Reads
  config.CACHES/ADAPT_MS_EN_{Basic,Sequential}_results.pkl, discovery + validation tables

Writes
  config.CACHES/static_classifier_{summary,per_sample}.tsv
  config.DIAGNOSTICS/static_vs_adaptive.{svg,pdf,png}
"""
import os, sys, pickle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

from utils.paper_utils import (set_lancet_style, add_panel_label, save_figure,
                               delong_auc_var, random_effects_auc,
                               load_validation_metadata, METHOD_COLORS, OKABE_ITO)
from utils.SequentialOvCaClassifierV2 import SequentialOvCaClassifierV2
from utils.paper_utils import load_discovery_data

set_lancet_style()
RES, CACHES = str(config.RESULTS), str(config.CACHES)
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
BETWEEN = 'pooled_category'
CATEGORY1, CATEGORY2 = 'Malignant', 'Benign adnexal mass'   # 0 = malignant, 1 = benign
SEED = 42
CONFIGS = [('Sequential', config.TOPN_SEQUENTIAL, 'ADAPT_MS_EN_Sequential_results.pkl'),
           ('Basic', config.TOPN_BASIC, 'ADAPT_MS_EN_Basic_results.pkl')]

prot_df, meta_df, _ = load_discovery_data()


def load_val_sample_matrix(cohort):
    """Per-sample quantified values for a cohort, from the single-sample aligned matrices —
    the same source ADAPT-MS consumes at prediction time (log10, NaN preserved)."""
    from utils.paper_utils import ALIGNED_DIR
    f = os.path.join(ALIGNED_DIR, f'OvCa_{cohort}_prot_aligned.txt')
    return pd.read_csv(f, sep='\t', index_col=0) if os.path.exists(f) else None


rows, summary = [], []
for cfg_name, topn, pkl in CONFIGS:
    print('=' * 92)
    print(f'{cfg_name} counterpart — static model on the top-{topn} relaxed list')
    print('=' * 92)

    # --- identical feature selection and training data to ADAPT-MS ---
    clf = SequentialOvCaClassifierV2(
        prot_df=prot_df, cat_df=meta_df, between=BETWEEN, mode='basic',
        penalty='elasticnet', C=1.0, l1_ratio=0.9, update_features_every=10,
        min_features_for_fit=5, knn_neighbors=5, random_state=SEED)
    clf.prepare_discovery_data(CATEGORY1, CATEGORY2)
    clf.select_features(n_runs=10, topn_features=topn)
    relaxed = sorted(clf.selected_features)
    X_raw = clf.X_train_growing_raw[relaxed]
    y_disc = 1 - clf.y_train_growing.values          # 1 = malignant
    print(f'  relaxed list: {len(relaxed)} features | discovery {X_raw.shape[0]} samples '
          f'({int(y_disc.sum())} malignant)')

    # --- fit ONCE: impute the training matrix, then two variants -------------
    # z-scored: the literal specification (standardize, unmeasured -> 0 == training mean).
    # raw:      the like-for-like control. ADAPT-MS does NOT standardize, so a standardized
    #           static model changes two things at once. On the raw log10 scale the same idea
    #           is "unmeasured -> the training mean", which is equally non-informative and
    #           equally deployable, but keeps preprocessing identical to ADAPT-MS.
    # This matters: validation values sit on a slightly different scale from the
    # ComBat-corrected discovery matrix (median |z| 1.05 vs 0.59), and summed over ~117
    # non-zero coefficients that offset saturates the standardized model's logistic, pinning
    # predictions at 0 and 1 and collapsing the ranking.
    X_imp = KNNImputer(n_neighbors=5).fit_transform(X_raw.values)
    scaler = StandardScaler().fit(X_imp)
    model = clf._get_model()
    model.fit(scaler.transform(X_imp), y_disc)

    model_raw = clf._get_model()
    model_raw.fit(X_imp, y_disc)

    n_nonzero = int((model.coef_[0] != 0).sum())
    print(f'  fitted once (z-scored): {n_nonzero}/{len(relaxed)} non-zero coefficients, '
          f'intercept {model.intercept_[0]:+.3f}')
    print(f'  fitted once (raw scale): {int((model_raw.coef_[0] != 0).sum())}/{len(relaxed)} '
          f'non-zero, intercept {model_raw.intercept_[0]:+.3f}')
    print('  stored constants: per-feature discovery mean (and SD for the z-scored variant)')

    # --- score each validation sample from its own quantified list ---
    with open(os.path.join(CACHES, pkl), 'rb') as fh:
        adapt = pickle.load(fh)['all_results']

    mu, sd = scaler.mean_, scaler.scale_
    pos = {f: j for j, f in enumerate(relaxed)}
    per_cohort = {}
    for c in COHORTS:
        A = load_val_sample_matrix(c)
        if A is None:
            print(f'  !! {c}: aligned matrix missing'); continue
        ad = adapt[c]
        keep = [s for s in ad['sample'].values if s in A.index]
        z = np.zeros((len(keep), len(relaxed)))      # unmeasured -> 0 == training mean
        xr = np.tile(mu, (len(keep), 1))             # raw variant: unmeasured -> training mean
        n_meas = np.zeros(len(keep), dtype=int)
        for i, s in enumerate(keep):
            row = A.loc[s].dropna()
            common = [f for f in row.index if f in pos]
            n_meas[i] = len(common)
            if common:
                idx = [pos[f] for f in common]
                z[i, idx] = (row[common].values - mu[idx]) / sd[idx]
                xr[i, idx] = row[common].values
        p_static = model.predict_proba(z)[:, 1]           # P(malignant), z-scored
        p_static_raw = model_raw.predict_proba(xr)[:, 1]  # P(malignant), raw scale

        m = ad.set_index('sample').loc[keep]
        y = 1 - m['true_label_encoded'].values
        p_adapt = 1.0 - m['probability'].values
        per_cohort[c] = dict(y=y, p_static=p_static, p_static_raw=p_static_raw,
                             p_adapt=p_adapt, n_meas=n_meas)
        for s, yy, ps, pr, pa, nm in zip(keep, y, p_static, p_static_raw, p_adapt, n_meas):
            rows.append(dict(config=cfg_name, topn=topn, cohort=c, sample=s, y_mal=int(yy),
                             p_static_z=float(ps), p_static_raw=float(pr),
                             p_adaptive=float(pa),
                             n_relaxed_measured=int(nm), n_relaxed=len(relaxed)))
        print(f'   {c}: n={len(keep):>3}  measured {int(np.median(n_meas)):>3}/{len(relaxed)}  '
              f'static-z {roc_auc_score(y, p_static):.3f}  '
              f'static-raw {roc_auc_score(y, p_static_raw):.3f}  '
              f'adaptive {roc_auc_score(y, p_adapt):.3f}')

    # --- random-effects summaries, the estimator used for Supplementary Figure S4 ---
    for label, key in (('static-z', 'p_static'), ('static-raw', 'p_static_raw'),
                       ('adaptive', 'p_adapt')):
        a, v = [], []
        for c, d in per_cohort.items():
            auc_c, var_c = delong_auc_var(d['y'], d[key])
            a.append(auc_c); v.append(var_c)
        re = random_effects_auc(a, v)
        summary.append(dict(config=cfg_name, topn=topn, model=label, auc=re['auc'],
                            lo=re['lo'], hi=re['hi'], I2=re['I2'],
                            per_cohort=';'.join(f'{x:.3f}' for x in a)))
        print(f'  random-effects {label:<9}{re["auc"]:.3f} [{re["lo"]:.3f}-{re["hi"]:.3f}] '
              f'I2={re["I2"]:.0f}%')
    sz, sr, a_re = summary[-3], summary[-2], summary[-1]
    print(f'  --> refit vs fixed model, like-for-like (raw scale): '
          f'{a_re["auc"] - sr["auc"]:+.3f} AUC')
    print(f'      (the z-scored static variant is confounded by the discovery-validation '
          f'scale shift: {sz["auc"]:.3f})')
    print()

P = pd.DataFrame(rows)
P.to_csv(os.path.join(CACHES, 'static_classifier_per_sample.tsv'), sep='\t', index=False,
         float_format='%.6f')
S = pd.DataFrame(summary)
S.to_csv(os.path.join(CACHES, 'static_classifier_summary.tsv'), sep='\t', index=False,
         float_format='%.4f')

# ---------------------------------------------------------------------------
# Does the fixed model degrade where fewer features are measured? That is the
# mechanism by which a per-sample refit could help.
# ---------------------------------------------------------------------------
print('=' * 92)
print('AUC by tertile of relaxed features measured (Sequential list)')
print('=' * 92)
d = P[P['config'] == 'Sequential'].copy()
d = d.rename(columns={'p_static_raw': 'p_static'})
d['tertile'] = pd.qcut(d['n_relaxed_measured'], 3, labels=['low', 'mid', 'high'])
for t in ['low', 'mid', 'high']:
    s = d[d['tertile'] == t]
    print(f'  {t:<5} n={len(s):>3}  features {int(s["n_relaxed_measured"].min())}-'
          f'{int(s["n_relaxed_measured"].max())}   '
          f'static {roc_auc_score(s["y_mal"], s["p_static"]):.3f}   '
          f'adaptive {roc_auc_score(s["y_mal"], s["p_adaptive"]):.3f}')

# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7))
COL_S, COL_A = OKABE_ITO['grey'], METHOD_COLORS['oracle']

ax = axes[0]
for cfg_name, _, _ in CONFIGS:
    sub = P[P['config'] == cfg_name]
    for key, col, ls, lab in (('p_static_raw', COL_S, '--', 'Static (fixed model)'),
                              ('p_adaptive', COL_A, '-', 'ADAPT-MS (per-sample refit)')):
        if cfg_name != 'Sequential':
            continue
        fpr, tpr, _ = roc_curve(sub['y_mal'], sub[key])
        ax.plot(fpr, tpr, color=col, ls=ls, lw=1.7,
                label=f'{lab} ({roc_auc_score(sub["y_mal"], sub[key]):.3f})')
ax.plot([0, 1], [0, 1], 'k--', lw=0.6, alpha=0.4)
ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
ax.set_title('Pooled ROC, top-125 list', fontsize=9)
ax.legend(loc='lower right', fontsize=7, frameon=False)
ax.set_aspect('equal')
add_panel_label(ax, 'A')

ax = axes[1]
w, x = 0.36, np.arange(len(CONFIGS))
for k, (cfg_name, _, _) in enumerate(CONFIGS):
    s = S[(S['config'] == cfg_name) & (S['model'] == 'static-raw')].iloc[0]
    a = S[(S['config'] == cfg_name) & (S['model'] == 'adaptive')].iloc[0]
    for off, r, col, lab in ((-w / 2, s, COL_S, 'Static'), (w / 2, a, COL_A, 'ADAPT-MS')):
        ax.bar(x[k] + off, r['auc'], w, color=col,
               label=lab if k == 0 else None, edgecolor='white', lw=0.5)
        ax.plot([x[k] + off] * 2, [r['lo'], r['hi']], color='#333', lw=0.9)
        ax.text(x[k] + off, r['hi'] + 0.012, f'{r["auc"]:.3f}', ha='center', fontsize=6)
ax.set_xticks(x); ax.set_xticklabels([f'{c}\n(top-{n})' for c, n, _ in CONFIGS], fontsize=7.5)
ax.set_ylim(0.5, 1.0); ax.set_ylabel('Random-effects AUC')
ax.set_title('Fixed model vs per-sample refit', fontsize=9)
ax.legend(fontsize=7, frameon=False, loc='lower right')
add_panel_label(ax, 'B')

ax = axes[2]
for t, sub in d.groupby('tertile', observed=True):
    pass
ter = ['low', 'mid', 'high']
sv = [roc_auc_score(d[d.tertile == t]['y_mal'], d[d.tertile == t]['p_static']) for t in ter]
av = [roc_auc_score(d[d.tertile == t]['y_mal'], d[d.tertile == t]['p_adaptive']) for t in ter]
ax.plot(range(3), sv, 'o--', color=COL_S, label='Static')
ax.plot(range(3), av, 'o-', color=COL_A, label='ADAPT-MS')
ax.set_xticks(range(3))
ax.set_xticklabels([f'{t}\n({int(d[d.tertile==t]["n_relaxed_measured"].min())}-'
                    f'{int(d[d.tertile==t]["n_relaxed_measured"].max())})' for t in ter],
                   fontsize=7)
ax.set_xlabel('Relaxed features measured in the sample', fontsize=8)
ax.set_ylabel('AUC')
ax.set_title('Does missingness favour refitting?', fontsize=9)
ax.legend(fontsize=7, frameon=False)
add_panel_label(ax, 'C')

fig.suptitle('EXPLORATORY  |  Deployable static classifier vs per-sample refitting, '
             'same features, same training data, same hyper-parameters', fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.93))
config.DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
save_figure(fig, str(config.DIAGNOSTICS / 'static_vs_adaptive'))
plt.close(fig)
print(f'\nwrote Figure_static_vs_adaptive + 2 TSVs')
