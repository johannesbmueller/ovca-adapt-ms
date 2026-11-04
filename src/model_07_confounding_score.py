"""Per-sample confounding score: how much of a prediction is covariate-driven?

Combines the clinical covariates into a single per-sample score and tests it against the
ADAPT-MS output. The pooled test alone is misleading -- malignant and benign patients
differ in the covariates themselves -- so the score is also examined within each
diagnostic class, which is what Supplementary Figure S6 then plots covariate by covariate.

Prerequisite for figS06_covariate_vs_prediction.py, which reads the per-sample table at
import with no fallback.

Motivation : single covariates (age, BMI, race, menopausal status) showed no
useful correlation with per-sample predictability. Question: does a *combined*
confounder score do better, and can we draw an overall conclusion about whether
covariates change predictability?

Design — three covariate-only components, deliberately containing NO malignancy
information (so the correlation with predictability cannot be circular):

  1. meta_atypicality  How unusual the patient's covariate profile is relative to
                       the discovery/training population: Mahalanobis distance on
                       (age, BMI) using the discovery covariance, plus categorical
                       surprisal -log p(category) for race and menopausal status.
  2. prot_cov_load     How strongly the sample's PROTEOME is displaced along
                       covariate axes learned in discovery (age, BMI, race,
                       menopause). Per-sample normalised projection computed only
                       over the proteins actually measured in that sample -> no
                       imputation anywhere.
  3. conf_prot_burden  Mean |z| (vs discovery) over the proteins that Supplementary Figure S4
                       flagged as covariate-dominated (top_cov_eta2 > malignancy eta2).

  COMBINED = mean of the within-cohort rank-normalised components 1-3.

A fourth quantity, `signal_to_conf` = |malignancy-axis projection| / prot_cov_load,
IS reported but kept OUT of the combined score and labelled as a POSITIVE CONTROL:
it contains disease signal, so it must correlate with predictability. It calibrates
what a genuinely informative score looks like on this scale.

Predictability per sample (from the cached ADAPT-MS predictions, no re-fit):
  margin = signed distance of the predicted probability from the 0.5 threshold in
           the direction of the TRUE label (positive = correct, magnitude = confidence)
  correct = margin > 0

ValRP carries no covariates in the harmonized metadata and is excluded; Val1-Val4 only.

Reads
  config.CACHES/ADAPT_MS_EN_{Basic,Sequential}_results.pkl, figure3_confounding.tsv,
  discovery + validation aligned tables

Writes
  config.CACHES/confounding_score_per_sample.tsv, confounding_score_correlations.tsv
  config.DIAGNOSTICS/confounding_score.{svg,pdf,png}
"""
import sys, os
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.nonparametric.smoothers_lowess import lowess
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from utils.paper_utils import (set_lancet_style, add_panel_label, save_figure,
                         load_discovery_data, load_validation_metadata, ALIGNED_DIR,
                         COHORT_COLORS, POOLED_COLORS, OKABE_ITO, DIVERGING_CMAP)

set_lancet_style()
RES = str(config.CACHES)
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4']       # ValRP has no covariates
COL_MAL, COL_BEN = POOLED_COLORS['Malignant'], POOLED_COLORS['Benign']

CONT_COV = ['Patient age', 'Body mass index']
CAT_COV = ['Race', 'Menopausal status']

# ===========================================================================
# 1. Discovery reference: covariate distribution + proteome axes
# ===========================================================================
disc_prot, disc_meta, gene_dict = load_discovery_data()
X = disc_prot.apply(pd.to_numeric, errors='coerce')

# --- per-protein discovery reference moments (for z-scoring validation samples) ---
mu = X.mean(axis=0)
sd = X.std(axis=0).replace(0, np.nan)

# --- continuous covariate reference (mean/cov for Mahalanobis) ---
cont = disc_meta[CONT_COV].apply(pd.to_numeric, errors='coerce').dropna()
cont_mu = cont.mean().values
cont_cov = np.cov(cont.values, rowvar=False)
cont_inv = np.linalg.pinv(cont_cov)

# --- categorical covariate reference frequencies (for surprisal) ---
cat_freq = {}
for c in CAT_COV:
    vc = disc_meta[c].dropna().value_counts(normalize=True)
    cat_freq[c] = vc.to_dict()

print('Discovery reference:')
print(f'  continuous means  : age={cont_mu[0]:.1f}, BMI={cont_mu[1]:.1f}')
for c in CAT_COV:
    print(f'  {c:20s}: ' + ', '.join(f'{k}={v:.2f}' for k, v in
          sorted(cat_freq[c].items(), key=lambda kv: -kv[1])[:4]))

# --- proteome axes learned in discovery -----------------------------------
# Each axis is a per-protein weight vector (standardized effect size).
def axis_continuous(values):
    """Pearson r between each protein and a continuous covariate."""
    v = pd.to_numeric(values, errors='coerce')
    idx = v.dropna().index.intersection(X.index)
    vv = v.loc[idx]
    w = {}
    for p in X.columns:
        x = X.loc[idx, p]
        ok = x.notna()
        if ok.sum() > 30:
            r = np.corrcoef(x[ok], vv[ok])[0, 1]
            w[p] = r if np.isfinite(r) else 0.0
        else:
            w[p] = 0.0
    return pd.Series(w)

def axis_categorical(labels, group_a, group_b):
    """Standardized mean difference (Cohen's d) between two categories."""
    lab = labels.reindex(X.index)
    ia = lab[lab == group_a].index
    ib = lab[lab == group_b].index
    w = {}
    for p in X.columns:
        a, b = X.loc[ia, p].dropna(), X.loc[ib, p].dropna()
        if len(a) > 10 and len(b) > 10:
            s = np.sqrt((a.var() + b.var()) / 2)
            w[p] = (a.mean() - b.mean()) / s if s > 0 else 0.0
        else:
            w[p] = 0.0
    return pd.Series(w)

print('\nLearning discovery proteome axes...')
axes = {}
axes['Age'] = axis_continuous(disc_meta['Patient age'])
axes['BMI'] = axis_continuous(disc_meta['Body mass index'])
_race = disc_meta['Race']
_r_top = _race.value_counts().index[:2].tolist()
axes['Race'] = axis_categorical(_race, _r_top[0], _r_top[1])
_meno = disc_meta['Menopausal status']
_pre = [s for s in _meno.dropna().unique() if 'pre' in str(s).lower()]
_post = [s for s in _meno.dropna().unique() if 'post' in str(s).lower()]
axes['Menopause'] = axis_categorical(_meno, _pre[0], _post[0])
# malignancy axis — POSITIVE CONTROL ONLY, never enters the combined score
pooled = disc_meta['pooled_category']
axes['_malignancy'] = axis_categorical(pooled, 'Malignant', 'Benign adnexal mass')
for k, v in axes.items():
    print(f'  {k:12s} |w| mean={v.abs().mean():.3f}, top: '
          + ', '.join(gene_dict.get(p, p) for p in v.abs().nlargest(4).index))

# --- covariate-dominated proteins from the Supplementary Figure S4 confounding table -----
conf_tab = pd.read_csv(os.path.join(RES, 'figure3_confounding.tsv'), sep='\t')
gene_to_prot = {}
for p, g in gene_dict.items():
    if p in X.columns:
        gene_to_prot.setdefault(g, p)
cov_dom_genes = conf_tab.loc[conf_tab['top_cov_eta2'] > conf_tab['eta2_malignancy'], 'gene']
cov_dom_prots = [gene_to_prot[g] for g in cov_dom_genes if g in gene_to_prot]
print(f'\ncovariate-dominated proteins for burden score: {len(cov_dom_prots)}')

# ===========================================================================
# 2. Per-sample scores in the validation cohorts (no imputation)
# ===========================================================================
def projection(zrow, w):
    """Normalised projection of a sample's z-scores onto axis w, using only the
    proteins measured in this sample. sum(w*z)/sqrt(sum(w^2)) — scale-free in the
    number of available proteins."""
    ok = zrow.notna() & w.notna()
    if ok.sum() < 20:
        return np.nan
    ww, zz = w[ok].values, zrow[ok].values
    denom = np.sqrt(np.sum(ww ** 2))
    return float(np.dot(ww, zz) / denom) if denom > 0 else np.nan

rows = []
for coh in COHORTS:
    vp = pd.read_csv(os.path.join(ALIGNED_DIR, f'OvCa_{coh}_prot_aligned.txt'),
                     sep='\t', index_col=0).apply(pd.to_numeric, errors='coerce')
    vm = load_validation_metadata(coh)
    shared = [p for p in vp.columns if p in X.columns]
    Z = (vp[shared] - mu[shared]) / sd[shared]        # z vs discovery, NaNs preserved
    burden_prots = [p for p in cov_dom_prots if p in Z.columns]
    for s in vp.index:
        zrow = Z.loc[s]
        rec = {'sample_id': s, 'cohort': coh, 'n_measured': int(zrow.notna().sum())}
        # --- component 2: proteome covariate load ---
        projs = {}
        for k in ['Age', 'BMI', 'Race', 'Menopause']:
            projs[k] = projection(zrow, axes[k].reindex(zrow.index))
            rec[f'proj_{k}'] = projs[k]
        pv = np.array([projs[k] for k in projs], dtype=float)
        rec['prot_cov_load'] = float(np.sqrt(np.nanmean(pv ** 2))) if np.isfinite(pv).any() else np.nan
        # --- positive control (contains disease signal; NOT in combined) ---
        rec['proj_malignancy'] = projection(zrow, axes['_malignancy'].reindex(zrow.index))
        # --- component 3: covariate-dominated protein burden ---
        b = zrow[burden_prots].abs()
        rec['conf_prot_burden'] = float(b.mean()) if b.notna().sum() >= 10 else np.nan
        # --- component 1: metadata atypicality ---
        if s in vm.index:
            mrow = vm.loc[s]
            cvals = pd.to_numeric(pd.Series({c: mrow.get(c) for c in CONT_COV}), errors='coerce')
            if cvals.notna().all():
                d = cvals.values - cont_mu
                rec['maha_cont'] = float(np.sqrt(max(d @ cont_inv @ d, 0)))
            else:
                rec['maha_cont'] = np.nan
            surp = []
            for c in CAT_COV:
                val = mrow.get(c)
                if isinstance(val, str) and val in cat_freq[c]:
                    surp.append(-np.log(max(cat_freq[c][val], 1e-4)))
                elif isinstance(val, str):
                    surp.append(-np.log(1e-4))     # category unseen in training
            rec['cat_surprisal'] = float(np.mean(surp)) if surp else np.nan
            for c in CONT_COV + CAT_COV:
                rec[c] = mrow.get(c)
        rows.append(rec)

S = pd.DataFrame(rows)
print(f'\nscored samples: {len(S)}  (median proteins/sample {S["n_measured"].median():.0f})')

# metadata atypicality = mean of rank-normalised Mahalanobis + categorical surprisal
def rank_norm(x):
    x = pd.to_numeric(x, errors='coerce')
    return x.rank(pct=True)

S['meta_atypicality'] = pd.concat([rank_norm(S['maha_cont']), rank_norm(S['cat_surprisal'])],
                                  axis=1).mean(axis=1, skipna=True)

# ---- COMBINED score: mean of rank-normalised covariate-only components -----
COMPONENTS = ['meta_atypicality', 'prot_cov_load', 'conf_prot_burden']
for c in COMPONENTS:
    S[f'rn_{c}'] = rank_norm(S[c])
S['combined_conf'] = S[[f'rn_{c}' for c in COMPONENTS]].mean(axis=1, skipna=True)
# positive control: low ratio = disease signal swamped by covariate variation
S['signal_to_conf'] = S['proj_malignancy'].abs() / S['prot_cov_load']

# ===========================================================================
# 3. Attach predictability from the cached classifiers
# ===========================================================================
def margins(pkl_name):
    with open(os.path.join(str(config.CACHES), pkl_name), 'rb') as fh:
        cached = pickle.load(fh)
    out = []
    for coh, r in cached['all_results'].items():
        if coh not in COHORTS:
            continue
        d = r.copy()
        # probability = P(benign); true_label_encoded 0 = malignant, 1 = benign
        m = np.where(d['true_label_encoded'] == 1,
                     d['probability'] - 0.5, 0.5 - d['probability'])
        out.append(pd.DataFrame({'sample_id': d['sample'], 'cohort': coh,
                                 'y_mal': (1 - d['true_label_encoded']).astype(int),
                                 'p_benign': d['probability'], 'margin': m}))
    return pd.concat(out, ignore_index=True)

pred = {'Oracle': margins('ADAPT_MS_EN_Sequential_results.pkl'),
        'Basic': margins('ADAPT_MS_EN_Basic_results.pkl')}

D = S.merge(pred['Oracle'], on=['sample_id', 'cohort'], how='inner')
D['correct'] = (D['margin'] > 0).astype(int)
# ---- controls -------------------------------------------------------------
# POSITIVE control: margin of an INDEPENDENT simple classifier built from the
# discovery malignancy axis, oriented by the true label. It carries real disease
# signal, so it must track the ADAPT-MS margin — it calibrates what a genuinely
# informative score looks like and proves the test is not merely underpowered.
D['mal_axis_margin'] = D['proj_malignancy'] * np.where(D['y_mal'] == 1, 1.0, -1.0)
# NEGATIVE control: random numbers — calibrates the pure-noise null.
D['random_ctrl'] = np.random.default_rng(0).random(len(D))
_axis_auc = roc_auc_score(D['y_mal'], D['proj_malignancy'])
print(f'sanity: discovery malignancy axis separates classes in validation with AUC={_axis_auc:.3f}')
D_basic = S.merge(pred['Basic'], on=['sample_id', 'cohort'], how='inner')
D_basic['correct'] = (D_basic['margin'] > 0).astype(int)
D_basic['mal_axis_margin'] = D_basic['proj_malignancy'] * np.where(D_basic['y_mal'] == 1, 1.0, -1.0)
D_basic['random_ctrl'] = np.random.default_rng(1).random(len(D_basic))
print(f'matched to Oracle predictions: {len(D)}  (accuracy {D["correct"].mean():.3f})')
print(f'matched to Basic  predictions: {len(D_basic)} (accuracy {D_basic["correct"].mean():.3f})')
D.to_csv(os.path.join(RES, 'confounding_score_per_sample.tsv'), sep='\t', index=False,
         float_format='%.4f')

# ===========================================================================
# 4. Does any score explain predictability?
# ===========================================================================
SCORES = [('Age (metadata)', 'Patient age'), ('BMI (metadata)', 'Body mass index'),
          ('Metadata atypicality', 'meta_atypicality'),
          ('Proteome covariate load', 'prot_cov_load'),
          ('Confounder-protein burden', 'conf_prot_burden'),
          ('COMBINED confounding', 'combined_conf'),
          ('Proteins measured', 'n_measured'),
          ('Signal:confounder ratio', 'signal_to_conf'),
          ('Malignancy-axis margin (+ctrl)', 'mal_axis_margin'),
          ('Random (-ctrl)', 'random_ctrl')]
CONTROLS = {'Malignancy-axis margin (+ctrl)', 'Random (-ctrl)', 'Signal:confounder ratio'}

# --- partial correlation: does the raw association survive adjusting for the
#     true class and the number of measured proteins? ---
def partial_spearman(df, col, controls=('y_mal', 'n_measured')):
    controls = tuple(c for c in controls if c != col)   # a score cannot control for itself
    if not controls:
        return np.nan, np.nan, 0
    d = df[[col, 'margin', *controls]].apply(pd.to_numeric, errors='coerce').dropna()
    if len(d) < 40:
        return np.nan, np.nan, len(d)
    R = d.rank()
    Cm = sm.add_constant(R[list(controls)].values)
    r_score = R[col].values - sm.OLS(R[col].values, Cm).fit().fittedvalues
    r_marg = R['margin'].values - sm.OLS(R['margin'].values, Cm).fit().fittedvalues
    rho, p = stats.pearsonr(r_score, r_marg)
    return rho, p, len(d)

def evaluate(df, col):
    d = df[[col, 'margin', 'correct']].apply(pd.to_numeric, errors='coerce').dropna()
    if len(d) < 30:
        return dict(n=len(d), rho=np.nan, p=np.nan, auc=np.nan)
    rho, p = stats.spearmanr(d[col], d['margin'])
    # AUC of the score for flagging MISCLASSIFIED samples
    y = 1 - d['correct'].values
    auc = roc_auc_score(y, d[col]) if len(np.unique(y)) > 1 else np.nan
    return dict(n=len(d), rho=rho, p=p, auc=auc)

print('\n' + '=' * 96)
print('Correlation with per-sample predictability (ADAPT-MS Oracle, Val1-Val4 pooled)')
print('  rho = Spearman(score, correctness margin);  AUC = score detecting misclassification')
print('=' * 96)
print(f"{'score':<28}{'n':>5}{'rho':>8}{'p':>10}{'AUC_mis':>9}{'rho_mal':>9}{'rho_ben':>9}{'rho_Basic':>11}")
res_rows = []
for label, col in SCORES:
    a = evaluate(D, col)
    a_mal = evaluate(D[D['y_mal'] == 1], col)
    a_ben = evaluate(D[D['y_mal'] == 0], col)
    a_bas = evaluate(D_basic, col)
    rp, pp, _ = partial_spearman(D, col)
    res_rows.append(dict(score=label, column=col, n=a['n'], rho=a['rho'], p=a['p'],
                         auc_mis=a['auc'], rho_malignant=a_mal['rho'], rho_benign=a_ben['rho'],
                         rho_basic=a_bas['rho'], auc_mis_basic=a_bas['auc'],
                         rho_partial=rp, p_partial=pp))
    print(f"{label:<28}{a['n']:>5}{a['rho']:>8.3f}{a['p']:>10.3g}{a['auc']:>9.3f}"
          f"{a_mal['rho']:>9.3f}{a_ben['rho']:>9.3f}{a_bas['rho']:>11.3f}")
corr = pd.DataFrame(res_rows)
corr.to_csv(os.path.join(RES, 'confounding_score_correlations.tsv'), sep='\t', index=False,
            float_format='%.4f')

# per-cohort correlation of the combined score
print('\nPer-cohort (COMBINED confounding score vs margin):')
per_coh = []
for coh in COHORTS:
    a = evaluate(D[D['cohort'] == coh], 'combined_conf')
    per_coh.append(dict(cohort=coh, **a))
    print(f"  {coh}: n={a['n']:3d}  rho={a['rho']:+.3f} (p={a['p']:.3g})  AUC_mis={a['auc']:.3f}")
per_coh = pd.DataFrame(per_coh)

# --- formal test: does the combined score add over cohort alone? ---
reg = D[['correct', 'combined_conf', 'cohort', 'y_mal']].dropna()
Xd = pd.get_dummies(reg['cohort'], drop_first=True).astype(float)
Xd['y_mal'] = reg['y_mal'].values
base = sm.Logit(reg['correct'].values, sm.add_constant(Xd.values)).fit(disp=0)
Xf = Xd.copy(); Xf['combined'] = stats.zscore(reg['combined_conf'].values)
full = sm.Logit(reg['correct'].values, sm.add_constant(Xf.values)).fit(disp=0)
lr_stat = 2 * (full.llf - base.llf)
lr_p = stats.chi2.sf(lr_stat, 1)
or_combined = np.exp(full.params[-1])
ci = np.exp(full.conf_int()[-1])
print('\nLogistic regression  correct ~ cohort + class + COMBINED(z):')
print(f'  OR per +1 SD of combined score = {or_combined:.3f} [{ci[0]:.3f}-{ci[1]:.3f}]')
print(f'  likelihood-ratio test vs cohort+class only: chi2={lr_stat:.2f}, p={lr_p:.3g}')


print('\nPartial Spearman vs margin, adjusted for true class + proteins measured:')
for label, col in SCORES:
    rho_p, p_p, n_p = partial_spearman(D, col)
    tag = '  (control)' if label in CONTROLS else ''
    print(f'  {label:<32} rho_partial={rho_p:+.3f} (p={p_p:.3g}, n={n_p}){tag}')
_pc_partial = partial_spearman(D, 'mal_axis_margin')
_comb_partial = partial_spearman(D, 'combined_conf')

# --- quintiles of the combined score ---
D['quintile'] = pd.qcut(D['combined_conf'], 5, labels=[f'Q{i}' for i in range(1, 6)])
qs = []
for q, g in D.groupby('quintile', observed=True):
    a = np.nan
    if g['y_mal'].nunique() > 1:
        a = roc_auc_score(g['y_mal'], 1 - g['p_benign'])
    lo, hi = stats.binomtest(int(g['correct'].sum()), len(g)).proportion_ci(0.95)
    qs.append(dict(quintile=str(q), n=len(g), accuracy=g['correct'].mean(),
                   acc_lo=lo, acc_hi=hi, auc=a,
                   median_score=g['combined_conf'].median()))
quint = pd.DataFrame(qs)
print('\nPredictability by quintile of the COMBINED confounding score:')
print(quint.to_string(index=False))
_acc_trend = stats.spearmanr(D['combined_conf'], D['correct'])
print(f"  Spearman(combined score, correct) = {_acc_trend.statistic:+.3f} (p={_acc_trend.pvalue:.3g})")

# ===========================================================================
# 5. FIGURE
# ===========================================================================
fig = plt.figure(figsize=(11.0, 10.2))
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.46, wspace=0.28,
                       left=0.085, right=0.975, top=0.925, bottom=0.06)

# ---- A: component agreement ----
ax = fig.add_subplot(gs[0, 0])
comp_cols = COMPONENTS + ['combined_conf']
cm = D[comp_cols].apply(pd.to_numeric, errors='coerce').corr(method='spearman')
im = ax.imshow(cm.values, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
lbl = ['Metadata\natypicality', 'Proteome\ncov. load', 'Confounder\nprot. burden', 'COMBINED']
ax.set_xticks(range(len(lbl))); ax.set_xticklabels(lbl, fontsize=6)
ax.set_yticks(range(len(lbl))); ax.set_yticklabels(lbl, fontsize=6)
for i in range(len(lbl)):
    for j in range(len(lbl)):
        ax.text(j, i, f'{cm.values[i, j]:.2f}', ha='center', va='center', fontsize=6,
                color='white' if abs(cm.values[i, j]) > 0.6 else '#333333')
ax.set_title('Do the components agree? (Spearman)', fontsize=9, pad=8)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
ax.tick_params(length=0)
add_panel_label(ax, 'A')

# ---- B: combined score distribution by cohort and class ----
ax = fig.add_subplot(gs[0, 1])
pos = 0; xt, xl = [], []
for coh in COHORTS:
    for cls, colr, off in [(0, COL_BEN, -0.16), (1, COL_MAL, 0.16)]:
        v = D.loc[(D['cohort'] == coh) & (D['y_mal'] == cls), 'combined_conf'].dropna()
        if not len(v):
            continue
        bp = ax.boxplot([v.values], positions=[pos + off], widths=0.28, patch_artist=True,
                        showfliers=False, medianprops=dict(color='black', lw=0.9))
        bp['boxes'][0].set_facecolor(colr); bp['boxes'][0].set_alpha(0.65)
        ax.scatter(np.random.normal(pos + off, 0.04, len(v)), v, s=3, color=colr, alpha=0.35, zorder=3)
    xt.append(pos); xl.append(coh); pos += 1
ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=7)
ax.set_ylabel('Combined confounding score')
ax.set_title('Combined score by cohort and true class', fontsize=9, pad=8)
ax.legend(handles=[Patch(facecolor=COL_BEN, alpha=0.65, label='Benign'),
                   Patch(facecolor=COL_MAL, alpha=0.65, label='Malignant')],
          fontsize=6, frameon=False, loc='upper right')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
add_panel_label(ax, 'B')

# ---- C: combined score vs correctness margin ----
ax = fig.add_subplot(gs[1, 0])
d = D[['combined_conf', 'margin', 'y_mal']].dropna()
ax.scatter(d['combined_conf'], d['margin'], s=9,
           c=[COL_MAL if v == 1 else COL_BEN for v in d['y_mal']], alpha=0.55, edgecolors='none')
lo = lowess(d['margin'], d['combined_conf'], frac=0.6, return_sorted=True)
ax.plot(lo[:, 0], lo[:, 1], color='black', lw=1.6, label='LOWESS')
ax.axhline(0, ls='--', lw=0.8, color='grey')
rho, p = stats.spearmanr(d['combined_conf'], d['margin'])
ax.text(0.03, 0.03, f'$\\rho$ = {rho:+.3f}  (p = {p:.2g})\nn = {len(d)}',
        transform=ax.transAxes, fontsize=7, va='bottom',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85, ec='none'))
ax.set_xlabel('Combined confounding score (rank-averaged)')
ax.set_ylabel('Correctness margin\n(+ correct / $-$ wrong)')
ax.set_title('Confounding score vs predictability', fontsize=9, pad=8)
ax.legend(fontsize=6, frameon=False, loc='upper right')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
add_panel_label(ax, 'C')

# ---- D: accuracy / AUC by quintile ----
ax = fig.add_subplot(gs[1, 1])
xq = np.arange(len(quint))
ax.bar(xq, quint['accuracy'], 0.6, color=OKABE_ITO['blue'], alpha=0.85, edgecolor='white', lw=0.5)
for i, r in quint.iterrows():
    ax.plot([xq[i]] * 2, [r['acc_lo'], r['acc_hi']], color='#333', lw=0.9)
    ax.text(xq[i], r['acc_hi'] + 0.012, f"{r['accuracy']:.2f}", ha='center', va='bottom', fontsize=6)
    ax.text(xq[i], 0.03, f"n={int(r['n'])}", ha='center', va='bottom', fontsize=5.5, color='white')
ax2 = ax.twinx()
ax2.plot(xq, quint['auc'], 'o-', color=OKABE_ITO['vermillion'], lw=1.4, ms=5, label='AUC within quintile')
ax2.set_ylabel('AUC within quintile', color=OKABE_ITO['vermillion'], fontsize=8)
ax2.tick_params(axis='y', labelcolor=OKABE_ITO['vermillion'], labelsize=6)
ax2.set_ylim(0.5, 1.0)
ax.set_xticks(xq); ax.set_xticklabels(quint['quintile'], fontsize=7)
ax.set_ylim(0, 1.05); ax.set_ylabel('Accuracy at threshold 0.5')
ax.set_xlabel('Quintile of combined confounding score (Q1 lowest $\\rightarrow$ Q5 highest)')
ax.set_title('Predictability across confounding quintiles', fontsize=9, pad=8)
ax.spines['top'].set_visible(False)
add_panel_label(ax, 'D')

# ---- E: single scores vs combined ----
ax = fig.add_subplot(gs[2, 0])
plot_order = ['Age (metadata)', 'BMI (metadata)', 'Metadata atypicality',
              'Proteome covariate load', 'Confounder-protein burden', 'COMBINED confounding',
              'Random (-ctrl)', 'Malignancy-axis margin (+ctrl)']
plot_scores = corr.set_index('score').loc[plot_order].reset_index()
xs = np.arange(len(plot_scores)); w = 0.38
cols = []
for s in plot_scores['score']:
    cols.append(OKABE_ITO['blue'] if s == 'COMBINED confounding'
                else OKABE_ITO['vermillion'] if '+ctrl' in s
                else '#CCCCCC' if '-ctrl' in s else OKABE_ITO['grey'])
ax.bar(xs - w/2, plot_scores['rho'].abs(), w, color=cols, edgecolor='white', lw=0.5,
       label='|Spearman $\\rho$| vs margin (raw)')
ax.bar(xs + w/2, plot_scores['rho_partial'].abs(), w, color=cols, alpha=0.45,
       edgecolor='white', lw=0.5, hatch='///',
       label='|$\\rho$| adjusted for class + proteins measured')
ax.set_xticks(xs)
ax.set_xticklabels([s.replace(' (', '\n(').replace(' ', '\n') for s in plot_scores['score']],
                   fontsize=5.2)
ax.set_ylabel('|Spearman $\\rho$| vs margin')
ax.set_title('Does pooling covariates help? (with controls)', fontsize=9, pad=8)
ax.legend(fontsize=5.6, frameon=False, loc='upper left')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
add_panel_label(ax, 'E')

# ---- F: ROC for flagging misclassified samples ----
ax = fig.add_subplot(gs[2, 1])
ax.plot([0, 1], [0, 1], 'k--', lw=0.6, alpha=0.4)
for label, col, colr, lw in [('Metadata atypicality', 'meta_atypicality', OKABE_ITO['sky'], 1.2),
                             ('Proteome covariate load', 'prot_cov_load', OKABE_ITO['green'], 1.2),
                             ('Confounder-prot. burden', 'conf_prot_burden', OKABE_ITO['orange'], 1.2),
                             ('COMBINED confounding', 'combined_conf', OKABE_ITO['blue'], 2.0),
                             ('Malignancy-axis margin (+ctrl)', 'mal_axis_margin', OKABE_ITO['vermillion'], 1.4),
                             ('Random (-ctrl)', 'random_ctrl', '#BBBBBB', 1.0)]:
    dd = D[[col, 'correct']].apply(pd.to_numeric, errors='coerce').dropna()
    y = 1 - dd['correct'].values
    if len(np.unique(y)) < 2:
        continue
    s = dd[col].values
    if col == 'mal_axis_margin':
        s = -s                      # a LOW independent-classifier margin should flag errors
    fpr, tpr, _ = roc_curve(y, s)
    ax.plot(fpr, tpr, color=colr, lw=lw, label=f'{label} ({roc_auc_score(y, s):.3f})')
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect('equal')
ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
ax.set_title('Flagging misclassified samples', fontsize=9, pad=8)
ax.legend(fontsize=5.8, frameon=True, framealpha=0.9, loc='lower right')
add_panel_label(ax, 'F')

fig.suptitle('EXPLORATORY  |  Pooled per-sample confounding score vs ADAPT-MS predictability '
             '(Val1-Val4; *positive control contains disease signal)', fontsize=9.5, y=0.972)
config.DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
save_figure(fig, str(config.DIAGNOSTICS / 'confounding_score'))
plt.close(fig)

# ===========================================================================
# 6. Verdict
# ===========================================================================
comb = corr.set_index('score').loc['COMBINED confounding']
pos  = corr.set_index('score').loc['Malignancy-axis margin (+ctrl)']
neg  = corr.set_index('score').loc['Random (-ctrl)']
meta = corr.set_index('score').loc['Metadata atypicality']
cand = corr[~corr['score'].isin(CONTROLS | {'COMBINED confounding'})]
best_single = cand.loc[cand['rho'].abs().idxmax()]
print('\n' + '=' * 96)
print('VERDICT')
print('=' * 96)
print(f"COMBINED score    raw rho={comb['rho']:+.3f} (p={comb['p']:.3g})  |  "
      f"adjusted rho={comb['rho_partial']:+.3f} (p={comb['p_partial']:.3g})  |  "
      f"AUC flag errors={comb['auc_mis']:.3f}")
print(f"best single       {best_single['score']}: raw rho={best_single['rho']:+.3f}, "
      f"adjusted rho={best_single['rho_partial']:+.3f}")
print(f"metadata-only     rho={meta['rho']:+.3f} (p={meta['p']:.3g})  <- pure patient covariates")
print(f"POSITIVE control  raw rho={pos['rho']:+.3f}, adjusted rho={pos['rho_partial']:+.3f}, "
      f"AUC={pos['auc_mis']:.3f}")
print(f"NEGATIVE control  raw rho={neg['rho']:+.3f}, AUC={neg['auc_mis']:.3f}")
print(f"logistic OR/SD    {or_combined:.3f} [{ci[0]:.3f}-{ci[1]:.3f}], LRT p={lr_p:.3g}")
print(f"accuracy Q1->Q5   " + " -> ".join(f"{a:.3f}" for a in quint['accuracy']))
print(f"per-cohort rho    " + ", ".join(f"{r.cohort}={r.rho:+.3f}" for r in per_coh.itertuples()))
print(f"within class      malignant rho={comb['rho_malignant']:+.3f}, "
      f"benign rho={comb['rho_benign']:+.3f}  <- opposite signs = class-confounded")
# A score only counts as USEFUL evidence that confounding degrades predictions if it
# (i) is non-zero after adjustment, (ii) points the harmful way (higher confounding ->
# worse prediction, i.e. NEGATIVE rho), (iii) keeps its sign across cohorts, and
# (iv) actually flags errors better than chance.
_nonzero = (abs(comb['rho_partial']) > 0.15) and (comb['p_partial'] < 0.05)
_harmful = comb['rho_partial'] < 0
_consistent = (per_coh['rho'] < 0).all() or (per_coh['rho'] > 0).all()
_flags_errors = comb['auc_mis'] > 0.55
print(f"\n=> statistically non-zero: {_nonzero} | harmful direction: {_harmful} | "
      f"sign consistent across cohorts: {_consistent} | flags errors: {_flags_errors}")
if _nonzero and _harmful and _consistent and _flags_errors:
    print("=> CONCLUSION: combined confounding score DOES track loss of predictability.")
elif _nonzero:
    print("=> CONCLUSION: the score correlates with the margin but NOT in a way that means")
    print("   'confounding hurts prediction' — see direction / cohort consistency / error-flagging")
    print("   above, and the class-split rho. Covariates do not degrade correctness.")
else:
    print("=> CONCLUSION: no association — covariates do not explain per-sample predictability.")
if abs(pos['rho_partial']) < 0.15:
    print("   CAUTION: the positive control is also weak, so per-sample predictability may be")
    print("   intrinsically hard to explain here; the null is suggestive, not conclusive.")
else:
    print("   The positive control is strong, so this analysis CAN detect a real per-sample")
    print("   effect -> a null for the covariate score is meaningful, not just low power.")

print('\nSaved: Figure_confounding_score.{svg,pdf,png}')
print('       results/caches/confounding_score_per_sample.tsv')
print('       results/caches/confounding_score_correlations.tsv')
