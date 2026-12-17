"""Random-effects summary AUC for every method the paper reports.

DerSimonian-Laird combination of the per-cohort AUCs with DeLong variances, reported with
I-squared. Supplementary Figure S4 and the performance table use these numbers rather than a pooled AUC.

Covers the Supplementary Figure S4 classifier configurations, the Figure-3 comparators, and the
discovery 5-fold CV, so the switch from pooled to cohort-level can be made consistently.
Each block also reports the pooled estimate and the within-cohort-ranked pooled estimate,
so the inflation attributable to cohort mixing is visible per quantity.

Reads
  config.CACHES/ADAPT_MS_EN_*_results.pkl, discovery_cv_predictions.tsv,
  figure5_per_sample_predictions.tsv

Writes
  config.CACHES/random_effects_summaries.tsv
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
import os, pickle
import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

RES = str(config.CACHES)
VAL = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
# OVCA_VARIANT=noMtO: the same summaries for the analysis without metastasis to the ovary
# (discovery CV and the discovery-vs-validation test are main-analysis only).
VARIANT = os.environ.get('OVCA_VARIANT', '')
TAG = f'_{VARIANT}' if VARIANT else ''


def delong(y, s):
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    x, z = s[y == 1], s[y == 0]
    if len(x) < 2 or len(z) < 2:
        return np.nan, np.nan
    psi = (x[:, None] > z[None, :]).astype(float) + 0.5 * (x[:, None] == z[None, :])
    return psi.mean(), psi.mean(axis=1).var(ddof=1) / len(x) + psi.mean(axis=0).var(ddof=1) / len(z)


def meta(aucs, vars_):
    """DerSimonian-Laird random-effects summary + I^2."""
    aucs, vars_ = np.asarray(aucs, float), np.asarray(vars_, float)
    ok = np.isfinite(aucs) & np.isfinite(vars_) & (vars_ > 0)
    aucs, vars_ = aucs[ok], vars_[ok]
    w = 1 / vars_
    fe = (w * aucs).sum() / w.sum()
    Q = (w * (aucs - fe) ** 2).sum()
    df = len(aucs) - 1
    tau2 = max(0.0, (Q - df) / (w.sum() - (w ** 2).sum() / w.sum())) if df > 0 else 0.0
    I2 = max(0.0, (Q - df) / Q) * 100 if Q > 0 and df > 0 else 0.0
    w_re = 1 / (vars_ + tau2)
    re = (w_re * aucs).sum() / w_re.sum()
    se = np.sqrt(1 / w_re.sum())
    return re, se, I2, tau2, Q, df, len(aucs)


def report(name, per, out):
    """per: {cohort: (y, s)}"""
    aucs, vars_, ns = [], [], []
    print(f'\n{name}')
    print(f'  {"cohort":<8}{"n":>5}{"mal":>5}{"AUC":>8}{"SE":>8}')
    for c, (y, s) in per.items():
        a, v = delong(y, s)
        aucs.append(a); vars_.append(v); ns.append(len(y))
        print(f'  {c:<8}{len(y):>5}{int(np.sum(y)):>5}{a:>8.3f}{np.sqrt(v):>8.3f}')
    aucs = np.array(aucs); vars_ = np.array(vars_)
    re, se, I2, tau2, Q, df, k = meta(aucs, vars_)
    Y = np.concatenate([y for y, _ in per.values()])
    S = np.concatenate([s for _, s in per.values()])
    C = np.concatenate([np.repeat(c, len(y)) for c, (y, _) in per.items()])
    a_pool, v_pool = delong(Y, S)
    Sr = np.empty_like(S, float)
    for c in per:
        m = C == c
        Sr[m] = stats.rankdata(S[m]) / (m.sum() + 1)
    a_rank, _ = delong(Y, Sr)
    print(f'  --> random-effects  {re:.3f} (95% CI {re - 1.96*se:.3f}-{re + 1.96*se:.3f})  '
          f'I2={I2:.0f}%  k={k}')
    print(f'      unweighted mean {aucs.mean():.3f} (range {aucs.min():.3f}-{aucs.max():.3f})')
    print(f'      naive pooled    {a_pool:.3f}   within-cohort ranked {a_rank:.3f}   '
          f'mixing inflation {a_pool - a_rank:+.3f}')
    out.append(dict(quantity=name, k=k, re_auc=re, re_lo=re - 1.96 * se, re_hi=re + 1.96 * se,
                    I2=I2, mean_auc=aucs.mean(), min_auc=aucs.min(), max_auc=aucs.max(),
                    pooled_auc=a_pool, pooled_ranked=a_rank,
                    mixing_inflation=a_pool - a_rank, n_total=int(sum(ns))))
    return out


out = []
print('=' * 96)
print('FIGURE 4 — classifier configurations across the five validation cohorts')
print('=' * 96)
for cfg, pkl in [(config.PRIMARY_LABEL, f'ADAPT_MS_EN_Sequential{TAG}_results.pkl'),
                 (config.SECOND_CONFIG if not TAG else
                  ('ADAPT-MS Basic', f'ADAPT_MS_EN_Basic{TAG}_results.pkl'))]:
    with open(os.path.join(str(config.CACHES), pkl), 'rb') as fh:
        R = pickle.load(fh)['all_results']
    per = {c: (1 - R[c]['true_label_encoded'].values, 1.0 - R[c]['probability'].values)
           for c in VAL if c in R}
    out = report(cfg, per, out)

print('\n' + '=' * 96)
print('FIGURE 5 — comparators on the O-RADS-available subset (Val1-Val4)')
print('=' * 96)
m = pd.read_csv(os.path.join(RES, f'figure5_per_sample_predictions{TAG}.tsv'), sep='\t')
m4 = m[m['cohort'].isin(['Val1', 'Val2', 'Val3', 'Val4'])]
for label, col in [('Figure 3: proteomics (ADAPT-MS)', 'p_mal_oracle'),
                   ('Figure 3: proteomics + O-RADS', 'p_mal_prot_plus_orads'),
                   ('Figure 3: O-RADS only', 'p_orads_only')]:
    per = {}
    for c in ['Val1', 'Val2', 'Val3', 'Val4']:
        d = m4[(m4['cohort'] == c)][['y_mal', col]].apply(pd.to_numeric, errors='coerce').dropna()
        if d['y_mal'].nunique() > 1 and len(d) >= 10:
            per[c] = (d['y_mal'].values, d[col].values)
    out = report(label, per, out)

print('\n' + '=' * 96)
print('DISCOVERY 5-fold CV — folds as the replication unit')
print('=' * 96)
cv = pd.read_csv(os.path.join(RES, 'discovery_cv_predictions.tsv'), sep='\t')
for mode in (() if VARIANT else ('oracle', 'basic')):
    d = cv[cv['mode'] == mode]
    per = {f'fold{f}': (g['y_mal'].values, g['p_mal'].values)
           for f, g in d.groupby('fold')}
    out = report(f'Discovery 5-fold CV ({mode})', per, out)

T = pd.DataFrame(out)
T.to_csv(os.path.join(RES, f'random_effects_summaries{TAG}.tsv'), sep='\t', index=False,
         float_format='%.4f')

if VARIANT:
    print(f'\nwrote {os.path.join(RES, f"random_effects_summaries{TAG}.tsv")}')
    sys.exit(0)

# --- discovery vs validation, now at the level of the replication unit ---
print('\n' + '=' * 96)
print('Discovery vs validation at COHORT/FOLD level (random-effects estimates)')
print('=' * 96)
d_row = T[T['quantity'] == f'Discovery 5-fold CV ({config.PRIMARY_MODE})'].iloc[0]
v_row = T[T['quantity'] == config.PRIMARY_LABEL].iloc[0]
se_d = (d_row['re_hi'] - d_row['re_lo']) / (2 * 1.96)
se_v = (v_row['re_hi'] - v_row['re_lo']) / (2 * 1.96)
diff = d_row['re_auc'] - v_row['re_auc']
se = np.sqrt(se_d ** 2 + se_v ** 2)
z = diff / se
p = 2 * stats.norm.sf(abs(z))
print(f'  discovery  {d_row["re_auc"]:.3f} (95% CI {d_row["re_lo"]:.3f}-{d_row["re_hi"]:.3f})')
print(f'  validation {v_row["re_auc"]:.3f} (95% CI {v_row["re_lo"]:.3f}-{v_row["re_hi"]:.3f})')
print(f'  difference {diff:+.3f} (95% CI {diff - 1.96*se:+.3f} to {diff + 1.96*se:+.3f})  '
       f'z={z:+.2f}  p={p:.3f}')
print(f'\nwrote {os.path.join(RES, "random_effects_summaries.tsv")}')
