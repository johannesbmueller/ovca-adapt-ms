"""Is the held-out discovery ROC different from the pooled validation ROC?

Compares the cross-validated discovery curve with the pooled validation curve to check
that validation performance is not simply a weaker version of the training cohort.

The two estimates come from disjoint sample sets (485 held-out discovery samples vs 623
validation samples), so this is an UNPAIRED comparison. DeLong's test as usually applied
compares two curves on the SAME samples and would be wrong here; the unpaired form
    z = (AUC1 - AUC2) / sqrt(var1 + var2)
with each variance from DeLong's structural components is the correct parametric version.

Both directions of the question are answered, because they are not the same question:

  DIFFERENCE test   H0: AUC_disc = AUC_val.  A large p means "no difference detected",
                    which on its own is weak — it is also what underpowered data look like.
  EQUIVALENCE test  H0: |AUC_disc - AUC_val| >= margin.  Rejecting THIS is what actually
                    licenses the claim that performance is similar (two one-sided tests,
                    TOST). Reported for a 0.05 AUC margin and as the smallest margin the
                    data support.

Validation is pooled across the five cohorts to match the pooled discovery estimate. Because
pooling ignores cohort structure, a cohort-cluster bootstrap is reported as a sensitivity.

Reads
  config.CACHES/discovery_cv_predictions.tsv, ADAPT_MS_EN_Sequential_results.pkl

Writes
  config.CACHES/disc_vs_val_auc_test.tsv
"""
import sys, os, pickle
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

RES = str(config.CACHES)
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
MARGIN = 0.05
N_BOOT = 10000
SEED = 42


def delong_var(y, s):
    """AUC and its DeLong variance from the structural components V10 / V01."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    x, z = s[y == 1], s[y == 0]          # positives (malignant), negatives
    m, n = len(x), len(z)
    # psi(x_i, z_j) = 1 if x>z, 0.5 if tie, 0 otherwise
    psi = (x[:, None] > z[None, :]).astype(float) + 0.5 * (x[:, None] == z[None, :])
    auc = psi.mean()
    v10 = psi.mean(axis=1)               # one per positive
    v01 = psi.mean(axis=0)               # one per negative
    var = v10.var(ddof=1) / m + v01.var(ddof=1) / n
    return auc, var, m, n


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
cv = pd.read_csv(os.path.join(RES, 'discovery_cv_predictions.tsv'), sep='\t')
cv = cv[cv['mode'] == config.PRIMARY_MODE]
y_d, p_d = cv['y_mal'].values, cv['p_mal'].values

with open(str(config.CACHES / 'ADAPT_MS_EN_Sequential_results.pkl'), 'rb') as fh:
    R = pickle.load(fh)['all_results']
vy, vp, vc = [], [], []
for c in COHORTS:
    d = R[c]
    vy.append(1 - d['true_label_encoded'].values)
    vp.append(1.0 - d['probability'].values)
    vc.append(np.repeat(c, len(d)))
y_v, p_v, coh_v = np.concatenate(vy), np.concatenate(vp), np.concatenate(vc)

auc_d, var_d, m_d, n_d = delong_var(y_d, p_d)
auc_v, var_v, m_v, n_v = delong_var(y_v, p_v)
diff = auc_d - auc_v

print('=' * 90)
print(f'Held-out discovery (5-fold CV) vs pooled validation — {config.PRIMARY_LABEL} (CV mode {config.PRIMARY_MODE})')
print('=' * 90)
print(f'  discovery  AUC {auc_d:.4f}  SE {np.sqrt(var_d):.4f}   '
      f'n={m_d + n_d} ({m_d} malignant, {n_d} benign)')
print(f'  validation AUC {auc_v:.4f}  SE {np.sqrt(var_v):.4f}   '
      f'n={m_v + n_v} ({m_v} malignant, {n_v} benign)')
print(f'  difference {diff:+.4f}')

# ---------------------------------------------------------------------------
# 1. unpaired DeLong z-test (difference)
# ---------------------------------------------------------------------------
se_diff = np.sqrt(var_d + var_v)
z = diff / se_diff
p_two = 2 * stats.norm.sf(abs(z))
lo, hi = diff - 1.96 * se_diff, diff + 1.96 * se_diff
print('\n' + '=' * 90)
print('1. DIFFERENCE — unpaired DeLong z-test')
print('=' * 90)
print(f'  SE(difference) {se_diff:.4f}   z = {z:+.3f}   p = {p_two:.3f}')
print(f'  95% CI for the difference: [{lo:+.4f}, {hi:+.4f}]')
print(f'  -> {"no significant difference detected" if p_two >= 0.05 else "SIGNIFICANTLY DIFFERENT"}')

# ---------------------------------------------------------------------------
# 2. bootstrap of the difference (independent resampling of each set)
# ---------------------------------------------------------------------------
rng = np.random.RandomState(SEED)
def boot_auc(y, s, rng):
    """Class-stratified resample so both classes stay present."""
    ip = rng.choice(np.where(y == 1)[0], (y == 1).sum(), replace=True)
    ineg = rng.choice(np.where(y == 0)[0], (y == 0).sum(), replace=True)
    idx = np.concatenate([ip, ineg])
    return roc_auc_score(y[idx], s[idx])

d_boot = np.array([boot_auc(y_d, p_d, rng) - boot_auc(y_v, p_v, rng) for _ in range(N_BOOT)])
b_lo, b_hi = np.percentile(d_boot, [2.5, 97.5])
p_boot = 2 * min((d_boot <= 0).mean(), (d_boot >= 0).mean())
print('\n' + '=' * 90)
print(f'2. DIFFERENCE — bootstrap ({N_BOOT} resamples, class-stratified)')
print('=' * 90)
print(f'  mean difference {d_boot.mean():+.4f}   95% CI [{b_lo:+.4f}, {b_hi:+.4f}]   '
      f'p = {p_boot:.3f}')

# cohort-cluster sensitivity: resample validation COHORTS, not samples
uc = np.array(COHORTS)
d_clu = []
for _ in range(2000):
    pick = rng.choice(uc, len(uc), replace=True)
    idx = np.concatenate([np.where(coh_v == c)[0] for c in pick])
    if len(np.unique(y_v[idx])) < 2:
        continue
    d_clu.append(boot_auc(y_d, p_d, rng) - roc_auc_score(y_v[idx], p_v[idx]))
d_clu = np.array(d_clu)
print(f'  cohort-cluster bootstrap: mean {d_clu.mean():+.4f}  '
      f'95% CI [{np.percentile(d_clu, 2.5):+.4f}, {np.percentile(d_clu, 97.5):+.4f}]')

# ---------------------------------------------------------------------------
# 3. equivalence (TOST) — the test that actually supports "performs similarly"
# ---------------------------------------------------------------------------
print('\n' + '=' * 90)
print(f'3. EQUIVALENCE — TOST, margin +/-{MARGIN} AUC')
print('=' * 90)
p_lower = stats.norm.sf((diff - (-MARGIN)) / se_diff)      # H0: diff <= -margin
p_upper = stats.norm.cdf((diff - MARGIN) / se_diff)        # H0: diff >= +margin
p_tost = max(p_lower, p_upper)
print(f'  p(diff <= -{MARGIN}) = {p_lower:.4f}   p(diff >= +{MARGIN}) = {p_upper:.4f}')
print(f'  TOST p = {p_tost:.4f}  -> '
      f'{"EQUIVALENT within the margin" if p_tost < 0.05 else "equivalence NOT established"}')
smallest = abs(diff) + 1.96 * se_diff
print(f'  smallest margin the data support at 5%: {smallest:.4f} AUC')
print(f'  (i.e. the data rule out a discovery-validation gap larger than '
      f'{smallest:.3f} AUC)')

pd.DataFrame([
    dict(quantity=f'AUC discovery (5-fold CV, {config.PRIMARY_MODE})', value=auc_d, se=np.sqrt(var_d),
         n=m_d + n_d, note=f'{m_d} malignant / {n_d} benign'),
    dict(quantity=f'AUC validation (pooled, {config.PRIMARY_LABEL})', value=auc_v, se=np.sqrt(var_v),
         n=m_v + n_v, note=f'{m_v} malignant / {n_v} benign'),
    dict(quantity='difference (disc - val)', value=diff, se=se_diff, n=np.nan,
         note=f'95% CI [{lo:.4f}, {hi:.4f}]'),
    dict(quantity='unpaired DeLong z', value=z, se=np.nan, n=np.nan, note=f'p={p_two:.4f}'),
    dict(quantity='bootstrap difference', value=d_boot.mean(), se=d_boot.std(), n=N_BOOT,
         note=f'95% CI [{b_lo:.4f}, {b_hi:.4f}], p={p_boot:.4f}'),
    dict(quantity=f'TOST p (margin {MARGIN})', value=p_tost, se=np.nan, n=np.nan,
         note='<0.05 = equivalent within margin'),
    dict(quantity='smallest supported margin', value=smallest, se=np.nan, n=np.nan,
         note='upper bound on the true gap at 5%'),
]).to_csv(os.path.join(RES, 'disc_vs_val_auc_test.tsv'), sep='\t', index=False,
          float_format='%.5f')
print(f'\nwrote {os.path.join(RES, "disc_vs_val_auc_test.tsv")}')
