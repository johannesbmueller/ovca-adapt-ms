"""Supplementary performance table -- every method, every cohort.

AUC with 95% CI, sensitivity, specificity, PPV, NPV and n, per cohort and as a
DerSimonian-Laird random-effects summary with I-squared.

Replaces the former Figure 4F panel. Because a table is not constrained by panel
space, it carries more than the panel did: each validation cohort as its own row
(not just the pooled estimate), the class balance behind every row, and accuracy —
while deliberately staying to one screen of columns.

Rows    : ADAPT-MS Sequential (oracle) and ADAPT-MS Basic per cohort + pooled;
          clinical CA-125 on its matched subsets + pooled.
Columns : n, malignant, benign, prevalence, AUC, 95% CI (bootstrap),
          sensitivity, specificity, PPV, NPV, accuracy.

Conventions (paper-wide): 1 = malignant, score = P(malignant); ADAPT-MS operating
point 0.5; clinical CA-125 operating point 35 U/mL.

Reads
  config.CACHES/ADAPT_MS_EN_{Basic,Sequential}_results.pkl, validation aligned tables

Writes
  config.TABLES/Supplementary_Table_S2_performance.{csv,html,xlsx}
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from utils.paper_utils import load_validation_metadata, delong_auc_var, random_effects_auc

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
OUT_TAB = str(config.CACHES)
CA125_COL = 'CA-125 at the time of blood collection (within 1 week)'


def bootstrap_ci(y, s, n_boot=2000, seed=42):
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    rng = np.random.RandomState(seed)
    a = []
    for _ in range(n_boot):
        i = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[i])) < 2:
            continue
        a.append(roc_auc_score(y[i], s[i]))
    a = np.array(a)
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


def metrics(y, s, thr):
    """y: 1 = malignant. s: score, higher = more malignant. thr: operating point."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    auc = roc_auc_score(y, s) if len(np.unique(y)) > 1 else np.nan
    lo, hi = bootstrap_ci(y, s)
    n = len(y)
    return dict(n=n, malignant=int((y == 1).sum()), benign=int((y == 0).sum()),
                prevalence=(y == 1).mean(),
                AUC=auc, ci_lo=lo, ci_hi=hi,
                sens=tp / (tp + fn) if tp + fn else np.nan,
                spec=tn / (tn + fp) if tn + fp else np.nan,
                ppv=tp / (tp + fp) if tp + fp else np.nan,
                npv=tn / (tn + fn) if tn + fn else np.nan,
                accuracy=(tp + tn) / n if n else np.nan)


rows = []

# ---- ADAPT-MS configurations, per cohort + pooled ----
for label, pkl in [('ADAPT-MS Sequential (oracle)', 'ADAPT_MS_EN_Sequential_results.pkl'),
                   ('ADAPT-MS Basic', 'ADAPT_MS_EN_Basic_results.pkl')]:
    p = os.path.join(str(config.CACHES), pkl)
    if not os.path.exists(p):
        print(f'skip {label}: {pkl} not found')
        continue
    with open(p, 'rb') as fh:
        cached = pickle.load(fh)
    R = cached['all_results']
    ys, ss = [], []
    for c in COHORTS:
        if c not in R:
            continue
        y = 1 - R[c]['true_label_encoded'].values          # 1 = malignant
        s = 1 - R[c]['probability'].values                 # P(malignant)
        ys.append(y); ss.append(s)
        rows.append(dict(Method=label, Cohort=c, **metrics(y, s, 0.5)))
    # Random-effects summary of the cohort AUCs — the estimate quoted in the text. Pooling
    # the samples inflates discrimination through between-cohort differences in score level
    # and prevalence, so the AUC summary treats the cohort as the replication unit. The
    # pooled row is kept below because sensitivity/specificity/PPV/NPV at a fixed threshold
    # are naturally pooled, and its AUC is retained for reference.
    _a, _v = [], []
    for c in COHORTS:
        if c not in R:
            continue
        _ac, _vc = delong_auc_var(1 - R[c]['true_label_encoded'].values,
                                  1 - R[c]['probability'].values)
        _a.append(_ac); _v.append(_vc)
    _re = random_effects_auc(_a, _v)
    _pooled = metrics(np.concatenate(ys), np.concatenate(ss), 0.5)
    rows.append(dict(Method=label, Cohort='Summary (random-effects)',
                     n=_pooled['n'], malignant=_pooled['malignant'],
                     benign=_pooled['benign'], prevalence=_pooled['prevalence'],
                     AUC=_re['auc'], ci_lo=_re['lo'], ci_hi=_re['hi'],
                     sens=np.nan, spec=np.nan, ppv=np.nan, npv=np.nan,
                     accuracy=np.nan, I2=_re['I2']))
    rows.append(dict(Method=label, Cohort='Pooled', **_pooled))
    print(f'  {label}: random-effects AUC {_re["auc"]:.3f} '
          f'[{_re["lo"]:.3f}-{_re["hi"]:.3f}] I2={_re["I2"]:.0f}%  '
          f'(pooled {_pooled["AUC"]:.3f})')

# ---- clinical CA-125 on its matched subsets ----
with open(os.path.join(str(config.CACHES), 'ADAPT_MS_EN_Sequential_results.pkl'), 'rb') as fh:
    oracle = pickle.load(fh)['all_results']
ys, ss = [], []
for c in COHORTS:
    meta = load_validation_metadata(c)
    if CA125_COL not in meta.columns:
        continue
    vals = pd.to_numeric(meta[CA125_COL], errors='coerce').dropna()
    res = oracle[c]
    common = res[res['sample'].isin(vals.index)]
    if len(common) < 5:
        continue
    m = vals.loc[common['sample'].values]
    ok = np.isfinite(m.values)
    y = (1 - common['true_label_encoded'].values)[ok]      # 1 = malignant
    s = m.values[ok]                                      # U/mL, higher = malignant
    if len(np.unique(y)) < 2:
        continue
    ys.append(y); ss.append(s)
    rows.append(dict(Method='Clinical CA-125 (>35 U/mL)', Cohort=c, **metrics(y, s, 35.0)))
if ys:
    rows.append(dict(Method='Clinical CA-125 (>35 U/mL)', Cohort='Pooled',
                     **metrics(np.concatenate(ys), np.concatenate(ss), 35.0)))

T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT_TAB, 'suppl_table_performance.tsv'), sep='\t', index=False,
         float_format='%.4f')

# ---- formatted for the manuscript ----
def _fmt(col, nd=3):
    """3 decimals, but '-' where a metric does not apply (summary rows have no
    threshold-based metrics, since those are reported pooled)."""
    return ['-' if not np.isfinite(v) else f'{v:.{nd}f}' for v in col]

F = pd.DataFrame({
    'Method': T['Method'],
    'Cohort': T['Cohort'],
    'N': T['n'],
    'Malignant': T['malignant'],
    'Benign': T['benign'],
    'Prevalence': (T['prevalence'] * 100).map('{:.0f}%'.format),
    'AUC': T['AUC'].map('{:.3f}'.format),
    '95% CI': [f'{lo:.3f}-{hi:.3f}' if np.isfinite(lo) else '-'
               for lo, hi in zip(T['ci_lo'], T['ci_hi'])],
    'Sensitivity': _fmt(T['sens']),
    'Specificity': _fmt(T['spec']),
    'PPV': _fmt(T['ppv']),
    'NPV': _fmt(T['npv']),
    'Accuracy': _fmt(T['accuracy']),
    'I2': ['-' if not np.isfinite(v) else f'{v:.0f}%'
           for v in (T['I2'] if 'I2' in T.columns else [np.nan] * len(T))],
})
TAB_DIR = str(config.TABLES)
os.makedirs(TAB_DIR, exist_ok=True)
csv_p = os.path.join(TAB_DIR, 'Supplementary_Table_S2_performance.csv')
F.to_csv(csv_p, index=False)

CAPTION = ('Supplementary Table 2. Classification performance by method and validation '
           'cohort. Scores are probability of malignancy (1 = malignant); ADAPT-MS at a '
           'threshold of 0.5 and clinical CA-125 at 35 U/mL. AUC 95% CIs are from 2000 '
           'bootstrap resamples for per-cohort and pooled rows. The summary row combines '
           'the cohort AUCs by DerSimonian-Laird random-effects meta-analysis (the estimate '
           'quoted in the text), with I² the percentage of between-cohort variance not '
           'explained by sampling error; pooling samples across cohorts inflates '
           'discrimination through between-cohort differences in score level and '
           'prevalence, so only threshold-based metrics are reported pooled. CA-125 rows '
           'cover only the samples with an available pre-operative measurement, so they are '
           'not directly comparable in number of samples to the proteomic rows.')
sty = (F.style.hide(axis='index')
       .set_caption(CAPTION)
       .set_table_styles([
           {'selector': 'caption', 'props': [('caption-side', 'bottom'), ('font-size', '9pt'),
                                             ('text-align', 'left'), ('padding-top', '8px')]},
           {'selector': 'th', 'props': [('background-color', '#333333'), ('color', 'white'),
                                        ('font-size', '9pt'), ('padding', '4px 6px')]},
           {'selector': 'td', 'props': [('font-size', '9pt'), ('padding', '3px 6px'),
                                        ('text-align', 'center')]},
       ]))
html_p = os.path.join(TAB_DIR, 'Supplementary_Table_S2_performance.html')
with open(html_p, 'w', encoding='utf-8') as fh:
    fh.write(sty.to_html())

from utils.table_builders import write_table_xlsx
xlsx_p = os.path.join(TAB_DIR, 'Supplementary_Table_S2_performance.xlsx')
write_table_xlsx(F.rename(columns={'I2': 'I²'}), xlsx_p, CAPTION,
                 'Supplementary Table 2', label_width=30, col_width=11)

print(F.to_string(index=False))
print(f'\nSaved: {csv_p}')
print(f'       {html_p}')
print(f'       {xlsx_p}')
print(f'       {os.path.join(OUT_TAB, "suppl_table_performance.tsv")}')
