"""Per-protein feature-usage statistics behind Supplementary Figure S4 E and F.

For every protein in the relaxed list: how often the per-sample refits actually selected
it, and the mean ElasticNet coefficient it received when they did. Supplementary Figure S4 E and F are
drawn from this table by fig03_classification.py.

Only features that are actually used in >=1 validation sample are shown. Features
selected on discovery but never measurable in validation are reported as an
excluded count (they never contribute to any prediction).

Per-sample models: for each validation sample, features = relaxed-list ∩ proteins
detected in that sample; an ElasticNet LR (C=1, l1=0.9) is fit on the discovery
training set restricted to those features (KNN-imputed), matching the ADAPT-MS
per-sample refit. Coefficients recorded per feature per sample.

Reads
  config.CACHES/ADAPT_MS_EN_Sequential_results.pkl, discovery data

Writes
  config.CACHES/figure4e_feature_usage.tsv, figure4e_summary.json
"""
import sys, os, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LogisticRegression
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
from utils.paper_utils import (load_discovery_data, set_lancet_style,
                          add_panel_label, POOLED_COLORS, ALIGNED_DIR)

set_lancet_style()
COL_MAL = POOLED_COLORS['Malignant']   # vermillion
COL_BEN = POOLED_COLORS['Benign']      # green
CAT1, CAT2, BETWEEN = 'Malignant', 'Benign adnexal mass', 'pooled_category'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
TOPN, NRUNS, C_LR, L1 = config.PRIMARY_TOPN, 10, 1.0, 0.9

# --- Discovery + relaxed list (V2: NaN-omit t-test FS) ---
df, meta, gene_dict = load_discovery_data()
mask = meta[BETWEEN].isin([CAT1, CAT2])
Xd = df.loc[meta[mask].index].apply(pd.to_numeric, errors='coerce')
yd = meta.loc[Xd.index, BETWEEN].map({CAT1: 0, CAT2: 1})
print(f'Discovery binary: {Xd.shape} ({(yd==0).sum()} mal, {(yd==1).sum()} ben)')

def select_features(X, y, n_runs=NRUNS, topn=TOPN):
    sel = set()
    for i in range(n_runs):
        Xt, _, yt, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=i)
        pv = np.full(Xt.shape[1], 1.0)
        for j, col in enumerate(Xt.columns):
            g1 = Xt.loc[yt == 0, col].dropna(); g2 = Xt.loc[yt == 1, col].dropna()
            if len(g1) >= 2 and len(g2) >= 2:
                _, p = ttest_ind(g1, g2, nan_policy='omit', equal_var=False)
                if np.isfinite(p): pv[j] = p
        _, q, _, _ = multipletests(pv, method='fdr_bh')
        sel.update(Xt.columns[np.argsort(q)[:topn]].tolist())
    return sorted(sel)

relaxed = select_features(Xd, yd)
print(f'Relaxed list: {len(relaxed)} features')

# Pre-impute the discovery relaxed matrix once (fast; used for all per-sample fits)
imp = KNNImputer(n_neighbors=5)
Xd_relaxed_imp = pd.DataFrame(imp.fit_transform(Xd[relaxed]), index=Xd.index, columns=relaxed)

# --- Load validation samples (aligned prot = data classifier actually uses) ---
val_samples = []   # (cohort, sample_id, detected_features_series)
for c in COHORTS:
    vp = pd.read_csv(f'{ALIGNED_DIR}/OvCa_{c}_prot_aligned.txt', sep='\t', index_col=0)
    from utils.paper_utils import load_validation_metadata
    meta_c = load_validation_metadata(c)   # policy exclusions + plasma runs only
    pooled = meta_c['pooled_category'] if 'pooled_category' in meta_c.columns else meta_c.get('Sample category')
    binm = pooled.isin([CAT1, CAT2, 'Malignant/ borderline adnexal mass',
                        'Malignant/Borderlineadnexal  mass', 'Extraovarian malignancy'])
    idx = meta_c[binm].index.intersection(vp.index)
    for sid in idx:
        val_samples.append((c, sid, vp.loc[sid]))
print(f'Validation samples: {len(val_samples)}')

# --- Per-sample fits: record used features + coefficients ---
n_samples = len(val_samples)
usage_count = pd.Series(0, index=relaxed, dtype=int)
coef_sum = pd.Series(0.0, index=relaxed)
coef_n = pd.Series(0, index=relaxed, dtype=int)
feats_per_sample = []
never_measurable = set(relaxed)   # will remove any feature seen detected

for k, (c, sid, row) in enumerate(val_samples):
    detected = set(row.dropna().index)
    avail = [f for f in relaxed if f in detected]
    feats_per_sample.append(len(avail))
    if len(avail) < 5:
        continue
    never_measurable -= set(avail)
    usage_count[avail] += 1
    Xtr = Xd_relaxed_imp[avail].values
    model = LogisticRegression(penalty='elasticnet', solver='saga', C=C_LR,
                               l1_ratio=L1, max_iter=5000, random_state=42)
    model.fit(Xtr, yd.values)
    coefs = model.coef_[0]
    for f, cf in zip(avail, coefs):
        coef_sum[f] += cf; coef_n[f] += 1
    if (k+1) % 100 == 0:
        print(f'  fit {k+1}/{n_samples}')

usage_frac = usage_count / n_samples
mean_coef = (coef_sum / coef_n.replace(0, np.nan))

used = usage_count[usage_count > 0].index.tolist()
n_excluded = len(never_measurable)
print(f'Features used >=1 sample: {len(used)}  |  never measurable in validation (excluded): {n_excluded}')
print(f'Features per sample: median={np.median(feats_per_sample):.0f} '
      f'range {min(feats_per_sample)}-{max(feats_per_sample)}')

# Save data
out = pd.DataFrame({
    'Protein': used,
    'Gene': [gene_dict.get(p, p) for p in used],
    'usage_pct': (usage_frac[used] * 100).values,
    'mean_coef': mean_coef[used].values,
    'abs_mean_coef': mean_coef[used].abs().values,
    'n_samples_used': usage_count[used].values,
}).sort_values('abs_mean_coef', ascending=False)
out.to_csv(config.CACHES / 'figure4e_feature_usage.tsv', sep='\t', index=False, float_format='%.5f')
print('Saved: results/caches/figure4e_feature_usage.tsv')

# save histogram + summary artifacts so Supplementary Figure S4 can embed panel E without recomputing
import json as _json
_json.dump({'feats_per_sample': [int(v) for v in feats_per_sample],
            'n_excluded': int(n_excluded), 'n_used': int(len(used)),
            'median_feats': int(np.median(feats_per_sample)),
            'n_samples': int(n_samples)},
           open(config.CACHES / 'figure4e_summary.json', 'w'))
print('Saved: results/caches/figure4e_summary.json')
print('\nTop 12 by |mean coef|:')
print(out.head(12)[['Gene', 'usage_pct', 'mean_coef', 'n_samples_used']].to_string(index=False))

# ============ FIGURE (standalone preview) ============
fig = plt.figure(figsize=(9.0, 4.0))
gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.5], wspace=0.30,
                       left=0.09, right=0.97, top=0.90, bottom=0.15)

# E1: histogram of features per sample
ax1 = fig.add_subplot(gs[0, 0])
ax1.hist(feats_per_sample, bins=20, color='#0072B2', alpha=0.75, edgecolor='white', linewidth=0.4)
med = int(np.median(feats_per_sample))
ax1.axvline(med, color='black', ls='--', lw=1.0)
ax1.annotate(f'median {med}', xy=(med, ax1.get_ylim()[1]*0.9), xytext=(4, 0),
             textcoords='offset points', fontsize=8, va='top')
ax1.set_xlabel('Proteins used per sample', fontsize=9)
ax1.set_ylabel('Validation samples', fontsize=9)
ax1.set_title('Per-sample feature adaptivity', fontsize=9)
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
add_panel_label(ax1, 'E', x=-0.20, y=1.08)

# E2: usage vs mean coef scatter (used features only)
ax2 = fig.add_subplot(gs[0, 1])
uf = usage_frac[used].values * 100
mc = mean_coef[used].values
absmc = np.abs(mc)
# Encoding: class 0 = Malignant, class 1 = Benign; y=P(class 1). So a NEGATIVE
# coefficient pushes toward malignant (vermillion), positive toward benign (green).
colors = [COL_MAL if v < 0 else COL_BEN for v in mc]
sizes = 12 + 260 * (absmc / absmc.max() if absmc.max() > 0 else absmc)
ax2.scatter(uf, mc, s=sizes, c=colors, alpha=0.7, edgecolors='white', linewidth=0.4)
ax2.axhline(0, color='grey', ls=':', lw=0.7)
# Label top 12 by |coef|
top = out.head(12)
for _, r in top.iterrows():
    ax2.annotate(r['Gene'], (r['usage_pct'], r['mean_coef']), fontsize=6.5,
                 xytext=(3, 2), textcoords='offset points', alpha=0.9)
ax2.set_xlabel('Feature usage (% of validation samples)', fontsize=9)
ax2.set_ylabel('Mean per-sample ElasticNet coefficient', fontsize=9)
ax2.set_title(f'Protein importance vs availability  '
              f'({len(used)} used; {n_excluded} discovery features not measurable in validation)',
              fontsize=8)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
# Legend for direction
from matplotlib.lines import Line2D
leg = [Line2D([0],[0], marker='o', color='w', markerfacecolor=COL_MAL, markersize=6, label='Malignant-associated (−)'),
       Line2D([0],[0], marker='o', color='w', markerfacecolor=COL_BEN, markersize=6, label='Benign-associated (+)')]
ax2.legend(handles=leg, fontsize=6.5, frameon=False, loc='lower right')

# The figure itself is not written here: fig03_classification.py emits these two views as
# Supplementary Figure S4 panels E and F from this table, so a preview would be a second copy.
plt.close(fig)
