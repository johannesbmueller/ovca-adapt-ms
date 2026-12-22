"""Sequential recalibration of ADAPT-MS Basic: the primary classifier of the recal figure set.

Run with OVCA_SET=recal (see config.py). ADAPT-MS Basic is trained once on discovery and never
retrained; each validation cohort is then treated as a new deployment site whose probability
scale is first tempered by a global factor fixed on the discovery cross-validation (its
calibration slope), then shifted on the logit by one site offset, re-estimated sample by sample from the
histology labels that have come back so far (`utils/recalibration.py`):

  * prior for the offset from the OTHER sites (empirical Bayes, leave-one-site-out),
  * labels only for patients referred to surgery (recalibrated P(malignant) above the
    cutoff inherited from the other sites at 95% sensitivity),
  * labels arrive 20 samples late.

The shift is monotone within a site, so discrimination stays Basic's; calibration and every
fixed probability threshold improve. No performance claim rests on it.

Steps
  1. Seed config.CACHES (results/caches_recal) with every paper cache that does NOT depend on
     the primary classifier. Primary-derived caches are left out on purpose: the figure and
     model scripts regenerate them under OVCA_SET=recal, so a stale paper value can never
     leak into this set.
  2. ADAPT_MS_EN_Recalibrated_results.pkl <- Basic, recalibrated (read only where the
     recalibration is examined); ADAPT_MS_EN_Basic_results.pkl and the primary slot
     ADAPT_MS_EN_Sequential_results.pkl <- Basic as is (2026-12-17: every other figure and
     table reports the Basic classifier).
  3. If model_02 has run under OVCA_SET=recal (Basic mode), recalibrate its proteomics +
     O-RADS column the same way, on the O-RADS subset of Val1-Val4.
  4. Tables: per-sample offsets, priors, and raw-vs-recalibrated metrics per cohort and pooled,
     with three sensitivity arms (all labels, prior only, no delay).

Reads   results/caches/ADAPT_MS_EN_Basic_results.pkl (+ the independent paper caches)
        config.CACHES/paper_orads_v2_{cohort}_predictions.tsv (from model_02, recal set)
Writes  config.CACHES/ADAPT_MS_EN_{Sequential,Basic,Recalibrated}_results.pkl,
        paper_orads_v2_{cohort}_predictions.tsv (primary columns = raw Basic-mode output;
        recalibrated values in *_recal columns),
        recalibration_{per_sample,priors,summary}.tsv, recalibration_orads_{per_sample,summary}.tsv

Run:  OVCA_SET=recal python src/model_10_sequential_recalibration.py
"""
import os
import pickle
import re
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config  # noqa: E402
from utils import recalibration as rc  # noqa: E402

if config.FIGURE_SET != 'recal':
    sys.exit('run with OVCA_SET=recal: this script writes the recal figure set caches')

PAPER = config.RESULTS / 'caches'
OUT = config.CACHES
OUT.mkdir(parents=True, exist_ok=True)
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
ORADS_COHORTS = ['Val1', 'Val2', 'Val3', 'Val4']

# ---------------------------------------------------------------------------
# 1. seed with the caches that do not depend on the primary classifier
# ---------------------------------------------------------------------------
DERIVED = [r'^ADAPT_MS_EN_Sequential', r'^paper_orads_v2_', r'^paper_v2_orads',
           r'^figure4e_', r'^figure5_', r'^figure4_orads_clinical_rule', r'^figureS7_subgroup',
           r'^confounding_score_', r'^covariate_vs_prediction', r'^techqc_',
           r'^random_effects_summaries', r'^suppl_table_performance', r'^disc_vs_val',
           r'^pooled_vs_mean', r'^static_classifier', r'^recalibration', r'_noMtO', r'_covfilt']
n_copied = 0
for f in sorted(PAPER.iterdir()):
    if not f.is_file() or any(re.search(p, f.name) for p in DERIVED):
        continue
    if not (OUT / f.name).exists():
        shutil.copy2(f, OUT / f.name)
        n_copied += 1
print(f'seeded {n_copied} independent caches into {OUT}')

# ---------------------------------------------------------------------------
# 2. recalibrate Basic
# ---------------------------------------------------------------------------
with open(PAPER / 'ADAPT_MS_EN_Basic_results.pkl', 'rb') as fh:
    basic = pickle.load(fh)
shutil.copy2(PAPER / 'ADAPT_MS_EN_Basic_results.pkl', OUT / 'ADAPT_MS_EN_Basic_results.pkl')

# Global temperature, fixed BEFORE deployment from the held-out discovery 5-fold CV of the
# same configuration: the calibration slope of the CV predictions. It only undoes the
# elastic net's overconfidence; the site offsets below handle the shift between sites.
cv = pd.read_csv(PAPER / 'discovery_cv_predictions.tsv', sep='\t')
cv = cv[cv['mode'] == 'basic']
TEMP = rc.calibration_metrics(1 - cv['y_mal'].values, 1 - cv['p_mal'].values)['cal_slope']
print(f'discovery-CV temperature (calibration slope, n={len(cv)}): {TEMP:.3f}')

streams, frames = {}, {}
for c in COHORTS:
    r = basic['all_results'][c].sort_values('order').reset_index(drop=True)
    frames[c] = r
    ok = r['probability'].notna().values
    p_t = rc.sig(TEMP * rc.logit(r['probability'].values[ok]))
    streams[c] = (p_t, r['true_label_encoded'].values[ok].astype(float))

ARMS = {'recalibrated': dict(labels='referred', delay=rc.DELAY),
        'all labels': dict(labels='all', delay=rc.DELAY),
        'prior only': dict(labels='none', delay=rc.DELAY),
        'referred, no delay': dict(labels='referred', delay=0)}
res = {arm: rc.recalibrate_sites(streams, **kw) for arm, kw in ARMS.items()}
recal, priors = res['recalibrated']
# the raw comparison arm is scored on the untempered Basic output: express its cutoff there
priors['cutoff_raw'] = rc.sig(rc.logit(priors['cutoff_raw']) / TEMP)
print('\nleave-one-site-out priors (logit offset on P(benign)):')
print(priors.round(3).to_string())


def metrics_block(y_b, q_b, label):
    y_b, q_b = np.asarray(y_b), np.asarray(q_b)
    y_mal = (y_b == 0).astype(int)
    pred_mal = q_b < 0.5
    tp = int((pred_mal & (y_mal == 1)).sum()); fn = int((~pred_mal & (y_mal == 1)).sum())
    tn = int((~pred_mal & (y_mal == 0)).sum()); fp = int((pred_mal & (y_mal == 0)).sum())
    from sklearn.metrics import roc_auc_score
    return {'Dataset': label, 'N': len(y_b), 'N_Malignant': int(y_mal.sum()),
            'N_Benign adnexal mass': int((1 - y_mal).sum()),
            'AUC': float(roc_auc_score(y_b, q_b)), 'Sens': tp / max(tp + fn, 1),
            'Spec': tn / max(tn + fp, 1), 'Acc': (tp + tn) / len(y_b),
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn}


all_results, all_metrics, all_rocs, per_sample = {}, [], {}, []
for c in COHORTS:
    r = frames[c].copy()
    ok = r['probability'].notna().values
    rr = recal[c]
    r['probability_raw'] = r['probability']
    for col in ('q', 'offset', 'referred', 'n_labels'):
        r.loc[ok, {'q': 'probability', 'offset': 'recal_offset', 'referred': 'referred',
                   'n_labels': 'recal_n_labels'}[col]] = rr[col].values
    r['predicted_label'] = np.where(r['probability'] >= 0.5, 1, 0)
    r['confidence'] = np.maximum(r['probability'], 1 - r['probability'])
    all_results[c] = r
    d = r[ok]
    all_metrics.append(metrics_block(d['true_label_encoded'], d['probability'], c))
    fpr, tpr, thr = roc_curve(d['true_label_encoded'], d['probability'])
    all_rocs[c] = (fpr, tpr, thr)
    for arm, (out, _) in res.items():
        per_sample.append(pd.DataFrame({
            'cohort': c, 'arm': arm, 'order': d['order'].values, 'sample': d['sample'].values,
            'y_benign': d['true_label_encoded'].values, 'p_raw': d['probability_raw'].values,
            'q': out[c]['q'].values, 'offset': out[c]['offset'].values,
            'referred': out[c]['referred'].values, 'n_labels': out[c]['n_labels'].values}))

shutil.copy2(PAPER / 'ADAPT_MS_EN_Basic_results.pkl', OUT / 'ADAPT_MS_EN_Sequential_results.pkl')
with open(OUT / 'ADAPT_MS_EN_Recalibrated_results.pkl', 'wb') as fh:
    pickle.dump({'all_results': all_results, 'all_metrics': all_metrics, 'all_rocs': all_rocs,
                 'topn': basic['topn'], 'mode': 'basic+sequential_recalibration',
                 'recalibration': {'temperature': TEMP, 'delay': rc.DELAY, 'labels': 'referred',
                                   'target_sens': rc.TARGET_SENS, 'priors': priors}}, fh)
print('\nwrote ADAPT_MS_EN_Recalibrated_results.pkl; primary slot = Basic as is')

PS = pd.concat(per_sample, ignore_index=True)
PS.to_csv(OUT / 'recalibration_per_sample.tsv', sep='\t', index=False, float_format='%.6f')
priors.assign(temperature=TEMP).to_csv(OUT / 'recalibration_priors.tsv', sep='\t',
                                       float_format='%.5f')


# ---------------------------------------------------------------------------
# 4a. summary: raw vs recalibrated, per cohort and pooled
# ---------------------------------------------------------------------------
def summarise(PS, priors, arms):
    rows = []
    raw = PS[PS['arm'] == 'recalibrated']
    groups = [(c, raw[raw.cohort == c]) for c in raw.cohort.unique()] + [('Pooled', raw)]
    for name, g in groups:
        cut_raw = g['cohort'].map(priors['cutoff_raw']).values
        for arm in ['raw'] + arms:
            if arm == 'raw':
                y, q, nl = g['y_benign'].values, g['p_raw'].values, 0
                ref = q < cut_raw          # raw score, raw-scale cutoff from the other sites
            else:
                a = PS[(PS['arm'] == arm) & (PS['cohort'].isin(g['cohort'].unique()))]
                a = a.set_index(['cohort', 'sample']).loc[list(zip(g['cohort'], g['sample']))]
                y, q, ref = a['y_benign'].values, a['q'].values, a['referred'].values.astype(bool)
                nl = int(a.groupby(level=0)['n_labels'].max().sum())
            m = rc.calibration_metrics(y, q)
            mal = y == 0
            rows.append(dict(cohort=name, arm=arm, **m,
                             sens_at_cutoff=float(ref[mal].mean()),
                             spec_at_cutoff=float((~ref[~mal]).mean()),
                             referral_rate=float(ref.mean()),
                             sens_at_05=float((q[mal] < 0.5).mean()),
                             spec_at_05=float((q[~mal] >= 0.5).mean()),
                             labels_used=nl))
    return pd.DataFrame(rows)


S = summarise(PS, priors, list(ARMS))
S.to_csv(OUT / 'recalibration_summary.tsv', sep='\t', index=False, float_format='%.4f')
show = ['cohort', 'arm', 'n', 'AUC', 'Brier', 'cal_intercept', 'cal_slope', 'sens_at_cutoff',
        'spec_at_cutoff', 'referral_rate', 'sens_at_05', 'spec_at_05', 'labels_used']
print('\nraw Basic vs sequential recalibration (cal_intercept on the P(malignant) logit):')
print(S[S.arm.isin(['raw', 'recalibrated'])][show].round(3).to_string(index=False))
print('\npooled, all arms:')
print(S[S.cohort == 'Pooled'][show].round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 3. proteomics + O-RADS (Basic mode, from model_02 under OVCA_SET=recal)
# ---------------------------------------------------------------------------
files = {c: OUT / f'paper_orads_v2_{c}_predictions.tsv' for c in COHORTS}
if not all(f.exists() for f in files.values()):
    print('\nmodel_02 (recal set) output missing - O-RADS recalibration skipped')
    sys.exit(0)

prot_q = {c: all_results[c].set_index('sample')['probability'] for c in COHORTS}
V = {}
for c in COHORTS:
    d = pd.read_csv(files[c], sep='\t')
    for col in ('p_mal_prot_only', 'p_mal_prot_plus_orads'):   # idempotent re-runs
        if f'{col}_raw' not in d.columns:
            d[f'{col}_raw'] = d[col]
    order = all_results[c].set_index('sample')['order']
    d['order'] = d['sample_id'].map(order)
    V[c] = d.sort_values('order').reset_index(drop=True)

# The combined model sees the same site as the proteomics model, so its site shift is
# borrowed: the prior mean for each sample is the recalibrated proteomics offset that sample
# received (fitted on the whole cohort's referred labels), sd 1 logit. The O-RADS subset of a
# site is short (20-58 samples), too short to learn a shift of its own against a 20-sample
# delay. Referral: recalibrated combined P(benign) below the cutoff inherited from the other
# sites, or O-RADS 4-5 on ultrasound (operated on regardless of the blood test).
PROT_OFF = PS[PS['arm'] == 'recalibrated'].set_index('sample')['offset']
O_SD = 1.0
o_streams, o_meta = {}, {}
for c in ORADS_COHORTS:
    d = V[c]
    k = d['had_orads'].astype(bool) & d['p_mal_prot_plus_orads_raw'].notna()
    o_streams[c] = (rc.sig(TEMP * rc.logit(1 - d.loc[k, 'p_mal_prot_plus_orads_raw'].values)),
                    (d.loc[k, 'true_label'] == 1).astype(float).values)   # 1 = benign
    o_meta[c] = (d.loc[k, 'sample_id'].map(PROT_OFF).values.astype(float),
                 pd.to_numeric(d.loc[k, 'sample_orads'], errors='coerce').values >= 4)
o_pri = rc.site_priors(o_streams)                       # cutoffs (and EB values, for reference)
o_rec = {c: rc.recalibrate_stream(p, y, o_meta[c][0], O_SD, o_pri.loc[c, 'cutoff'],
                                  force_refer=o_meta[c][1])
         for c, (p, y) in o_streams.items()}
o_pri['cutoff_raw'] = rc.sig(rc.logit(o_pri['cutoff_raw']) / TEMP)
print('\nO-RADS subset: prior mean = proteomics site offset, sd', O_SD)
print(o_pri[['cutoff', 'cutoff_raw', 'own_full_offset', 'n']].round(3).to_string())

o_rows = []
for c in COHORTS:
    d = V[c]
    # recalibrated values go to *_recal columns; the primary columns stay the raw Basic-mode
    # output so that Figure 5 / Supplementary Figure S11 report the ADAPT-MS classifier itself
    d['p_mal_prot_only'] = d['p_mal_prot_only_raw']
    d['p_mal_prot_plus_orads'] = d['p_mal_prot_plus_orads_raw']
    d['p_mal_prot_only_recal'] = 1 - d['sample_id'].map(prot_q[c]).astype(float)
    d['p_mal_prot_plus_orads_recal'] = d['p_mal_prot_only_recal']   # no O-RADS: proteomics only
    if c in o_streams:
        k = d['had_orads'].astype(bool) & d['p_mal_prot_plus_orads_raw'].notna()
        d.loc[k, 'p_mal_prot_plus_orads_recal'] = 1 - o_rec[c]['q'].values
        o_rows.append(pd.DataFrame({
            'cohort': c, 'sample_id': d.loc[k, 'sample_id'].values,
            'y_benign': (d.loc[k, 'true_label'] == 1).astype(int).values,
            'p_raw': 1 - d.loc[k, 'p_mal_prot_plus_orads_raw'].values,
            'q': o_rec[c]['q'].values, 'offset': o_rec[c]['offset'].values,
            'referred': o_rec[c]['referred'].values, 'n_labels': o_rec[c]['n_labels'].values}))
    d.drop(columns='order').to_csv(files[c], sep='\t', index=False)
O = pd.concat(o_rows, ignore_index=True)
O['arm'] = 'recalibrated'
O.rename(columns={'sample_id': 'sample'}).to_csv(OUT / 'recalibration_orads_per_sample.tsv',
                                                  sep='\t', index=False, float_format='%.6f')
OS = summarise(O.rename(columns={'sample_id': 'sample'}), o_pri, ['recalibrated'])
OS.to_csv(OUT / 'recalibration_orads_summary.tsv', sep='\t', index=False, float_format='%.4f')
o_pri.to_csv(OUT / 'recalibration_orads_priors.tsv', sep='\t', float_format='%.5f')
print('\nproteomics + O-RADS, raw vs recalibrated:')
print(OS[show].round(3).to_string(index=False))
