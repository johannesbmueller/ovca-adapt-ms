"""Per-protein confounding table behind Supplementary Figure S4 F and G.

For every protein, partial eta-squared for malignancy and for each clinical covariate
(age, BMI, race, menopausal status), plus the malignancy significance before and after
covariate adjustment. This is what separates proteins that track the diagnosis from those
that track the patient.

Reads
  discovery aligned tables (paper_utils loaders)

Writes
  config.CACHES/figure3_confounding.tsv
"""
import os
"""
Confounding analysis: for proteins that discriminate benign vs malignant adnexal
masses, quantify how much of each protein's variance is attributable to the
malignancy contrast vs the other metadata parameters (Age, BMI, Race, Menopause).

Method
------
1. Discovery binary set: Benign adnexal mass vs Malignant (Malignant+MetToOv pooled).
2. Crude test: t-test Benign vs Malignant per protein; keep q<0.05 (the benign-vs-
   malignant significant set).
3. Multivariable model per significant protein (complete covariate rows):
      protein ~ C(malignant) + age + BMI + C(race) + C(menopause)
   Type-II ANOVA -> partial eta^2 for each term (SS_term / (SS_term + SS_resid)).
   Also record the malignancy p-value BEFORE (crude) and AFTER adjustment.
4. Flag proteins whose malignancy signal is confounded: (a) largest covariate
   partial-eta^2 exceeds the malignancy partial-eta^2, and/or (b) malignancy loses
   significance (adjusted p>=0.05) after adjustment.

Graphics (Supplementary Figure S4 confounding panel):
  A. Scatter: malignancy partial-eta^2 (x) vs largest-covariate partial-eta^2 (y);
     diagonal = equal influence. Points above diagonal are more covariate- than
     malignancy-driven. Colour = dominant covariate; size = -log10 crude p.
  B. Crude vs adjusted -log10(p) for the malignancy term (loss of significance).

Outputs: Figure3_confounding.{svg,pdf,png}, results/caches/figure3_confounding.tsv
"""
import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
from utils.paper_utils import load_discovery_data, set_lancet_style, add_panel_label, OKABE_ITO_LIST

set_lancet_style()
df, meta, gd = load_discovery_data()
X = df.apply(pd.to_numeric, errors='coerce')

# ---- binary discovery set: Benign vs Malignant (Malignant+MetToOv) ----
pooled = meta['pooled_category'] if 'pooled_category' in meta.columns else meta['Sample category']
grp = pooled.map(lambda x: 0 if x == 'Malignant' else (1 if x == 'Benign adnexal mass' else np.nan))
mask = grp.notna()
Xb = X.loc[mask.index[mask]]
y = grp[mask]              # 0=malignant, 1=benign
print(f'Binary discovery: {len(y)} ({(y==0).sum()} mal, {(y==1).sum()} ben)')

# ---- crude t-test per protein ----
pv = []
for c in Xb.columns:
    g0 = Xb.loc[y == 0, c].dropna(); g1 = Xb.loc[y == 1, c].dropna()
    pv.append(ttest_ind(g0, g1, nan_policy='omit', equal_var=False)[1] if (len(g0) > 2 and len(g1) > 2) else 1.0)
crude = pd.DataFrame({'protein': Xb.columns, 'crude_p': pv})
crude['crude_q'] = multipletests(crude['crude_p'], method='fdr_bh')[1]
sig = crude[crude['crude_q'] < 0.05]['protein'].tolist()
print(f'Benign-vs-malignant significant (q<0.05): {len(sig)}')

# ---- covariate frame ----
cov = pd.DataFrame(index=Xb.index)
cov['grp'] = y.astype(int)  # 0 mal, 1 ben
cov['age'] = pd.to_numeric(meta.loc[Xb.index, 'Patient age'], errors='coerce')
cov['bmi'] = pd.to_numeric(meta.loc[Xb.index, 'Body mass index'], errors='coerce')
def collapse(s, keep_min=15):
    vc = s.value_counts(); keep = vc[vc >= keep_min].index
    return s.where(s.isin(keep), other=np.nan)
cov['race'] = collapse(meta.loc[Xb.index, 'Race'].astype(str))
cov['meno'] = collapse(meta.loc[Xb.index, 'Menopausal status'].astype(str))

FACTORS = ['grp', 'age', 'bmi', 'race', 'meno']
FLABEL = {'grp': 'Malignancy', 'age': 'Age', 'bmi': 'BMI', 'race': 'Race', 'meno': 'Menopause'}
COV = ['age', 'bmi', 'race', 'meno']

def partial_eta2(prot):
    d = cov.copy(); d['prot'] = Xb[prot].values
    d = d.dropna(subset=['prot', 'grp', 'age', 'bmi', 'race', 'meno'])
    if d['grp'].nunique() < 2 or len(d) < 40:
        return None
    try:
        m = smf.ols('prot ~ C(grp) + age + bmi + C(race) + C(meno)', data=d).fit()
        aov = sm.stats.anova_lm(m, typ=2)
        ss_res = aov.loc['Residual', 'sum_sq']
        eta = {}
        rowmap = {'grp': 'C(grp)', 'age': 'age', 'bmi': 'bmi', 'race': 'C(race)', 'meno': 'C(meno)'}
        for f, rn in rowmap.items():
            ss = aov.loc[rn, 'sum_sq'] if rn in aov.index else np.nan
            eta[f] = ss / (ss + ss_res) if np.isfinite(ss) else np.nan
        adj_p = m.pvalues.get('C(grp)[T.1]', np.nan)
        return eta, adj_p, len(d)
    except Exception:
        return None

rows = []
for i, p in enumerate(sig):
    r = partial_eta2(p)
    if r is None: continue
    eta, adj_p, n = r
    cov_etas = {f: eta[f] for f in COV}
    top_cov = max(cov_etas, key=lambda f: (cov_etas[f] if np.isfinite(cov_etas[f]) else -1))
    rows.append({'protein': p, 'gene': gd.get(p, p), 'n': n,
                 'crude_p': crude.set_index('protein').loc[p, 'crude_p'],
                 'crude_q': crude.set_index('protein').loc[p, 'crude_q'],
                 'adj_p_malignancy': adj_p,
                 'eta2_malignancy': eta['grp'], 'eta2_age': eta['age'], 'eta2_bmi': eta['bmi'],
                 'eta2_race': eta['race'], 'eta2_meno': eta['meno'],
                 'top_covariate': FLABEL[top_cov], 'top_cov_eta2': cov_etas[top_cov]})
    if (i+1) % 100 == 0: print(f'  fit {i+1}/{len(sig)}')

res = pd.DataFrame(rows)
res['confounded_by_cov'] = res['top_cov_eta2'] > res['eta2_malignancy']
res['lost_significance'] = res['adj_p_malignancy'] >= 0.05
res.sort_values('eta2_malignancy').to_csv(config.CACHES / 'figure3_confounding.tsv',
                                          sep='\t', index=False, float_format='%.4g')

n_conf = int(res['confounded_by_cov'].sum())
n_lost = int(res['lost_significance'].sum())
print(f'\nOf {len(res)} benign-vs-malignant proteins:')
print(f'  covariate partial-eta2 > malignancy: {n_conf} ({100*n_conf/len(res):.0f}%)')
print(f'  malignancy loses significance after adjustment (adj p>=0.05): {n_lost} ({100*n_lost/len(res):.0f}%)')
print('  breakdown of dominant covariate among confounded proteins:')
print(res[res['confounded_by_cov']]['top_covariate'].value_counts().to_string())

# ---- figure ----
cov_colors = {'Age': OKABE_ITO_LIST[0], 'BMI': OKABE_ITO_LIST[1], 'Race': OKABE_ITO_LIST[2], 'Menopause': OKABE_ITO_LIST[3]}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))

# A: malignancy eta2 vs max covariate eta2
axA = axes[0]
for cvname, col in cov_colors.items():
    sub = res[res['top_covariate'] == cvname]
    axA.scatter(sub['eta2_malignancy'], sub['top_cov_eta2'], s=8 + 15*(-np.log10(sub['crude_q'].clip(1e-30))/ -np.log10(res['crude_q'].clip(1e-30)).max()*6),
                c=col, alpha=0.6, edgecolors='none', label=cvname)
lim = max(res['eta2_malignancy'].max(), res['top_cov_eta2'].max()) * 1.05
axA.plot([0, lim], [0, lim], 'k--', lw=0.8, alpha=0.6)
axA.set_xlabel('Malignancy partial η²', fontsize=10)
axA.set_ylabel('Largest covariate partial η²', fontsize=10)
axA.set_title('Malignancy vs strongest covariate influence\n(above diagonal = covariate-dominated)', fontsize=10)
axA.legend(title='Dominant covariate', fontsize=8, title_fontsize=8, frameon=False, loc='upper right')
# label the most covariate-dominated proteins
top_conf = res[res['confounded_by_cov']].nlargest(12, 'top_cov_eta2')
for _, r in top_conf.iterrows():
    axA.annotate(r['gene'], (r['eta2_malignancy'], r['top_cov_eta2']), fontsize=6, xytext=(2, 2), textcoords='offset points')
axA.spines['top'].set_visible(False); axA.spines['right'].set_visible(False)
add_panel_label(axA, 'A', x=-0.13)

# B: crude vs adjusted -log10 p (malignancy)
axB = axes[1]
xc = -np.log10(res['crude_p'].clip(1e-30)); ya = -np.log10(res['adj_p_malignancy'].clip(1e-30))
colB = ['#D55E00' if l else '#0072B2' for l in res['lost_significance']]
axB.scatter(xc, ya, s=10, c=colB, alpha=0.6, edgecolors='none')
mx = max(xc.max(), ya.max())*1.05
axB.plot([0, mx], [0, mx], 'k--', lw=0.8, alpha=0.6)
axB.axhline(-np.log10(0.05), color='grey', ls=':', lw=0.8)
axB.set_xlabel('-log10 crude p (malignancy)', fontsize=10)
axB.set_ylabel('-log10 adjusted p (malignancy)', fontsize=10)
axB.set_title(f'Malignancy significance before vs after covariate adjustment\n'
              f'{n_lost}/{len(res)} lose significance (red)', fontsize=10)
axB.spines['top'].set_visible(False); axB.spines['right'].set_visible(False)
add_panel_label(axB, 'B', x=-0.13)

# No figure is written here: figS04_covariate_structure.py emits these views as Supplementary Figure S4
# panels F and G from the table below.
plt.close(fig)
print('\nwrote results/caches/figure3_confounding.tsv')
