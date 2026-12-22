"""How much does pooling inflate the AUC?

Quantifies the difference between a pooled AUC and a cohort-level summary. Pooling gains
+0.036 for the sequential configuration -- enough that the pooled value exceeds every
individual cohort -- because cohorts differ in score level and in prevalence. This is why
Supplementary Figure S4 reports a random-effects summary and Figure 3, a single-subset analysis, does not.

The suspicious observation motivating this: the pooled Sequential AUC (0.859) is HIGHER than
every individual cohort AUC (max 0.856). A pooled estimate cannot exceed all of its parts
unless mixing the cohorts itself adds apparent discrimination — which happens when cohorts
differ both in prevalence and in where their score distributions sit. Pooling then earns
credit for separating "Val4 benigns" from "Val1 malignants", a comparison no clinician ever
makes.

Tests run here:
  1. per-cohort AUCs with DeLong SEs
  2. naive pooled AUC (samples concatenated)
  3. pooled AUC after WITHIN-COHORT rank standardisation of the scores — this removes any
     between-cohort shift while leaving the within-cohort ordering untouched. If the naive
     pooled AUC is inflated by cohort mixing, this estimate drops toward the mean.
  4. unweighted mean across cohorts, with a between-cohort SD
  5. fixed-effect and random-effects (DerSimonian-Laird) meta-analytic summaries, which treat
     the cohort as the unit of replication but weight by precision, plus I^2 heterogeneity

Reads
  config.CACHES/ADAPT_MS_EN_{Basic,Sequential}_results.pkl

Writes
  config.CACHES/pooled_vs_mean_auc.tsv
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
import os, pickle
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

RES = str(config.CACHES)
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
PKL = ({config.PRIMARY_LABEL: 'ADAPT_MS_EN_Basic_results.pkl',
        config.SECOND_CONFIG[0]: 'ADAPT_MS_EN_Recalibrated_results.pkl'}
       if config.FIGURE_SET == 'recal' else
       {'Sequential': 'ADAPT_MS_EN_Sequential_results.pkl',
        'Basic': 'ADAPT_MS_EN_Basic_results.pkl'})


def delong(y, s):
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    x, z = s[y == 1], s[y == 0]
    m, n = len(x), len(z)
    psi = (x[:, None] > z[None, :]).astype(float) + 0.5 * (x[:, None] == z[None, :])
    auc = psi.mean()
    var = psi.mean(axis=1).var(ddof=1) / m + psi.mean(axis=0).var(ddof=1) / n
    return auc, var


rows = []
for cfg, pkl in PKL.items():
    with open(os.path.join(str(config.CACHES), pkl), 'rb') as fh:
        R = pickle.load(fh)['all_results']

    per, ys, ss, cs = {}, [], [], []
    for c in COHORTS:
        d = R[c]
        y = 1 - d['true_label_encoded'].values
        s = 1.0 - d['probability'].values
        a, v = delong(y, s)
        per[c] = dict(auc=a, var=v, n=len(y), n_mal=int(y.sum()),
                      prev=y.mean())
        ys.append(y); ss.append(s); cs.append(np.repeat(c, len(y)))
    Y, S, C = np.concatenate(ys), np.concatenate(ss), np.concatenate(cs)

    print('=' * 94)
    print(f'{cfg}')
    print('=' * 94)
    print(f'{"cohort":<8}{"n":>5}{"malignant":>11}{"prevalence":>12}{"AUC":>8}{"SE":>8}'
          f'{"median score (mal / ben)":>28}')
    for c in COHORTS:
        p = per[c]
        m_ = np.median(S[(C == c) & (Y == 1)]); b_ = np.median(S[(C == c) & (Y == 0)])
        print(f'{c:<8}{p["n"]:>5}{p["n_mal"]:>11}{p["prev"]:>12.2f}{p["auc"]:>8.3f}'
              f'{np.sqrt(p["var"]):>8.3f}{f"{m_:.2f} / {b_:.2f}":>28}')

    aucs = np.array([per[c]['auc'] for c in COHORTS])
    vars_ = np.array([per[c]['var'] for c in COHORTS])
    ns = np.array([per[c]['n'] for c in COHORTS])

    # --- naive pooled ---
    auc_pool, var_pool = delong(Y, S)

    # --- pooled after within-cohort rank standardisation ---
    S_std = np.empty_like(S, dtype=float)
    for c in COHORTS:
        m = C == c
        S_std[m] = stats.rankdata(S[m]) / (m.sum() + 1)      # uniform within cohort
    auto_std, var_std = delong(Y, S_std)

    # --- unweighted mean ---
    mean_auc = aucs.mean()
    sd_between = aucs.std(ddof=1)
    se_mean_naive = sd_between / np.sqrt(len(aucs))

    # --- meta-analysis ---
    w = 1 / vars_
    fe = (w * aucs).sum() / w.sum()
    se_fe = np.sqrt(1 / w.sum())
    Q = (w * (aucs - fe) ** 2).sum()
    dfree = len(aucs) - 1
    tau2 = max(0.0, (Q - dfree) / (w.sum() - (w ** 2).sum() / w.sum()))
    I2 = max(0.0, (Q - dfree) / Q) * 100 if Q > 0 else 0.0
    w_re = 1 / (vars_ + tau2)
    re = (w_re * aucs).sum() / w_re.sum()
    se_re = np.sqrt(1 / w_re.sum())

    print(f'\n  naive pooled AUC                      {auc_pool:.3f} '
          f'(95% CI {auc_pool - 1.96*np.sqrt(var_pool):.3f}-{auc_pool + 1.96*np.sqrt(var_pool):.3f})')
    print(f'  pooled after within-cohort ranking    {auto_std:.3f} '
          f'(95% CI {auto_std - 1.96*np.sqrt(var_std):.3f}-{auto_std + 1.96*np.sqrt(var_std):.3f})')
    print(f'     -> inflation attributable to cohort mixing: '
          f'{auc_pool - auto_std:+.3f}')
    print(f'  unweighted mean of cohorts            {mean_auc:.3f} '
          f'(range {aucs.min():.3f}-{aucs.max():.3f}, between-cohort SD {sd_between:.3f})')
    print(f'  fixed-effect meta-analytic            {fe:.3f} '
          f'(95% CI {fe - 1.96*se_fe:.3f}-{fe + 1.96*se_fe:.3f})')
    print(f'  random-effects (DL) meta-analytic     {re:.3f} '
          f'(95% CI {re - 1.96*se_re:.3f}-{re + 1.96*se_re:.3f})   '
          f'tau^2={tau2:.5f}, I^2={I2:.0f}%')
    print(f'  max single cohort                     {aucs.max():.3f}   '
          f'-> pooled exceeds every cohort: {auc_pool > aucs.max()}')

    rows += [dict(config=cfg, estimator=k, auc=v, note=nt) for k, v, nt in [
        ('naive pooled', auc_pool, 'samples concatenated'),
        ('pooled, within-cohort ranked', auto_std, 'between-cohort shift removed'),
        ('unweighted mean', mean_auc, f'range {aucs.min():.3f}-{aucs.max():.3f}, '
                                     f'SD {sd_between:.3f}'),
        ('fixed-effect meta', fe, f'95% CI {fe-1.96*se_fe:.3f}-{fe+1.96*se_fe:.3f}'),
        ('random-effects meta', re, f'95% CI {re-1.96*se_re:.3f}-{re+1.96*se_re:.3f}, '
                                   f'I2={I2:.0f}%'),
        ('max single cohort', aucs.max(), ''),
    ]]
    print()

pd.DataFrame(rows).to_csv(os.path.join(RES, 'pooled_vs_mean_auc.tsv'), sep='\t',
                          index=False, float_format='%.4f')
print(f'wrote {os.path.join(RES, "pooled_vs_mean_auc.tsv")}')
