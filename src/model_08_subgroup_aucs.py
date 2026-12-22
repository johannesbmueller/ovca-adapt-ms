"""Subgroup AUCs of the ADAPT-MS classifier (Basic mode), for Supplementary Figure S6 A-E.

Discrimination within prespecified clinical subgroups, each with a 2000-resample bootstrap
95% CI:

  A  menopausal status: post- vs pre-menopausal, per cohort
  B  germline mutation carrier (BRCA / Lynch / other) vs non-carrier, per cohort
  C  age 50-70, per cohort (plus each cohort in full, as the reference)
  D  BMI below 25 vs 25 and above, per cohort
  E  invasive EPITHELIAL ovarian carcinoma by FIGO stage (I-IV) against all benign masses,
     Val1-Val4 (ValRP carries no stage or histology). Only pairs from the SAME cohort enter,
     as in Figure 4B, so between-cohort score offsets do not contribute; CI from 2000
     bootstraps within cohort and class. Borderline and non-epithelial tumours, which make
     up most FIGO stage I cases, are shown by histology in Figure 4B instead. The STIC
     pre-invasive cases (n=2) are kept as before (pooled against all benign).

     Until 2026-12-17 E scored every FIGO stage regardless of histology against the benign
     masses of all five cohorts: stage I (n=26) was then 12 borderline, 8 non-epithelial,
     1 metastasis and only 5 epithelial carcinomas, and ValRP benigns (no staged cancers)
     added a cross-cohort offset -- 0.73 for "stage I" against 0.94 for epithelial I-II.

A subgroup enters only with at least 5 samples and both classes present.

The `auc` column is the MEAN OF THE BOOTSTRAP DISTRIBUTION, as in the published figure (it
differs from the point estimate by at most 0.002 here); `lo`/`hi` are the 2.5th/97.5th
percentiles. Each subgroup has its own seed, 42 + its position in the task list, so the
order in which tasks are added below is part of the method.

Reads
  config.CACHES/ADAPT_MS_EN_Basic_results.pkl; validation aligned metadata
  (in the recal set the Sequential slot holds the recalibrated stream, whose time-varying
  site offset moves within-cohort AUCs slightly -- subgroup discrimination is reported for
  the Basic-mode classifier, like the headline and Figure 4)

Writes
  config.CACHES/figureS7_subgroup_aucs.tsv   (read by figS06_subgroups_case_mix.py)
"""
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from utils.paper_utils import load_validation_metadata

warnings.filterwarnings('ignore')

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
N_BOOT = 2000


def boot_auc(y, p, seed):
    """Bootstrap mean AUC and percentile 95% CI; None if a subgroup is too small."""
    if len(np.unique(y)) < 2 or len(y) < 5:
        return None
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(N_BOOT):
        idx = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    if not aucs:
        return None
    return float(np.mean(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def stage_group(s):
    """FIGO stage -> I / II / III / IV / STIC; checked longest-first ('FIGO I' prefixes the rest)."""
    if not isinstance(s, str):
        return None
    s = s.strip()
    if 'STIC' in s:
        return 'STIC'
    for tag in ('IV', 'III', 'II', 'I'):
        if s.startswith(f'FIGO {tag}'):
            return tag
    return None


with open(config.CACHES / 'ADAPT_MS_EN_Basic_results.pkl', 'rb') as fh:
    results = pickle.load(fh)['all_results']
meta = {c: load_validation_metadata(c) for c in COHORTS}

# The cache stores true_label_encoded 0 = malignant and probability = P(benign). AUC is
# invariant to flipping both, so the pairs are used as stored.
tasks, info = {}, {}


def add(key, y, p, **kw):
    tasks[key] = (np.asarray(y, dtype=int), np.asarray(p, dtype=float))
    info[key] = dict(n=len(y), n_mal=int((np.asarray(y) == 0).sum()),
                     n_ben=int((np.asarray(y) == 1).sum()), **kw)


def subgroup(cohort, mask):
    r = results[cohort]
    sub = r[r['sample'].isin(mask.index[mask])]
    if not len(sub):
        return None
    y = sub['true_label_encoded'].astype(int).values
    return y, sub['probability'].astype(float).values


def add_subgroup(panel, cohort, label, mask):
    sg = subgroup(cohort, mask)
    if sg is None or len(sg[0]) < 5 or len(set(sg[0])) < 2:
        return
    add(f'{panel}|{cohort}|{label}', *sg, panel=panel, cohort=cohort, label=label)


# A: menopausal status
for c in COHORTS:
    m = meta[c]
    if 'Menopausal status' not in m.columns:
        continue
    add_subgroup('A', c, 'Post-meno',
                 m['Menopausal status'].str.contains('Post', case=False, na=False))
    add_subgroup('A', c, 'Pre-meno',
                 m['Menopausal status'].str.contains('Pre-menopausal', case=False, na=False))

# B: mutation carrier
for c in COHORTS:
    m = meta[c]
    if 'Mutation carrier?' not in m.columns:
        continue
    carrier = m['Mutation carrier?'].str.contains('BRCA|Lynch|Other', case=False, na=False)
    non = m['Mutation carrier?'].str.contains('No', case=False, na=False) & ~carrier
    add_subgroup('B', c, 'BRCA+/Lynch+', carrier)
    add_subgroup('B', c, 'Non-carrier', non)

# C: age 50-70
for c in COHORTS:
    m = meta[c]
    if 'Patient age' not in m.columns:
        continue
    age = pd.to_numeric(m['Patient age'], errors='coerce')
    add_subgroup('C', c, 'Age 50-70', (age >= 50) & (age <= 70))

# D: BMI
for c in COHORTS:
    m = meta[c]
    if 'Body mass index' not in m.columns:
        continue
    bmi = pd.to_numeric(m['Body mass index'], errors='coerce')
    add_subgroup('D', c, 'BMI<25', (bmi < 25) & bmi.notna())
    add_subgroup('D', c, 'BMI>=25', (bmi >= 25) & bmi.notna())

# E: epithelial carcinoma by stage vs benign masses, within-cohort pairs (Val1-Val4)
E_COH = ['Val1', 'Val2', 'Val3', 'Val4']


def epithelial_carcinoma(sub):
    return isinstance(sub, str) and sub.startswith('Malignant- ovarian epithelial')


recs = []
for c in E_COH:
    r, m = results[c], meta[c]
    m = m.reindex(r['sample'])
    for (_, row), y, p in zip(m.iterrows(), r['true_label_encoded'].astype(int), r['probability']):
        st = stage_group(row.get('Ovarian Cancer Stage')) if y == 0 else None
        recs.append(dict(cohort=c, mal=int(y == 0), s=1 - float(p),
                         stage=st if epithelial_carcinoma(row.get('Sample subcategory')) else None,
                         stic=(y == 0 and st == 'STIC')))
E = pd.DataFrame(recs)


def pair_auc(df, mal_mask):
    w = n = 0.0
    for c, g in df.groupby('cohort'):
        a = g[(g.mal == 1) & mal_mask.loc[g.index]].s.values[:, None]
        b = g[g.mal == 0].s.values[None, :]
        w += ((a > b) + .5 * (a == b)).sum(); n += a.size * b.size
    return w / n if n else np.nan


E_ROWS = [(f'Stage {st} vs all Benign', E.stage == st) for st in ('I', 'II', 'III', 'IV')]
E_ROWS.insert(0, ('Epithelial carcinoma, all stages', E.stage.notna()))
groups = {(c, k): np.where((E.cohort == c) & (E.mal == k))[0] for c in E_COH for k in (0, 1)}
rng = np.random.RandomState(42)
boot = {lab: [] for lab, _ in E_ROWS}
for _ in range(N_BOOT):
    take = np.concatenate([rng.choice(v, len(v)) for v in groups.values()])
    Eb = E.iloc[take].reset_index(drop=True)
    for lab, mk in E_ROWS:
        boot[lab].append(pair_auc(Eb, mk.iloc[take].reset_index(drop=True)))
E_OUT = []
for lab, mk in E_ROWS:
    nm = int(((E.mal == 1) & mk).sum())
    if nm < 3:
        continue
    bb = np.array(boot[lab]); bb = bb[~np.isnan(bb)]
    E_OUT.append(dict(panel='E', cohort='Within-cohort', label=lab, n=nm + int((E.mal == 0).sum()),
                      n_mal=nm, n_ben=int((E.mal == 0).sum()), auc=pair_auc(E, mk),
                      lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5)))

# STIC pre-invasive cases, pooled against every benign mass (unchanged)
stic, benign = [], []
for c in COHORTS:
    r, m = results[c], meta[c]
    benign += [(1, p) for e, p in zip(r['true_label_encoded'].astype(int), r['probability'])
               if e == 1]
    if 'Ovarian Cancer Stage' not in m.columns:
        continue
    stage_of = dict(zip(m.index, m['Ovarian Cancer Stage'].apply(stage_group)))
    for _, row in r.iterrows():
        if int(row['true_label_encoded']) == 0 and stage_of.get(row['sample']) == 'STIC':
            stic.append((0, float(row['probability'])))
if stic:
    pts = stic + benign
    add('E|Pooled|STIC vs all Benign', [t[0] for t in pts], [t[1] for t in pts],
        panel='E', cohort='Pooled', label=f'STIC (n={len(stic)}) vs all Benign')

# references: all validation pooled, and each cohort in full
y_all = np.concatenate([results[c]['true_label_encoded'].astype(int).values for c in COHORTS])
p_all = np.concatenate([results[c]['probability'].astype(float).values for c in COHORTS])
add('POOLED|Full', y_all, p_all, panel='REF', cohort='Pooled', label='All val (pooled)')
for c in COHORTS:
    r = results[c]
    add(f'FULL|{c}', r['true_label_encoded'].astype(int).values,
        r['probability'].astype(float).values, panel='REF', cohort=c, label='Full cohort')

print(f'{len(tasks)} subgroups, {N_BOOT} bootstrap resamples each ...')
rows = []
for i, (key, (y, p)) in enumerate(tasks.items()):
    b = boot_auc(y, p, 42 + i)
    d = info[key]
    rows.append(dict(panel=d['panel'], cohort=d['cohort'], label=d['label'], n=d['n'],
                     n_mal=d['n_mal'], n_ben=d['n_ben'],
                     auc=b[0] if b else np.nan, lo=b[1] if b else np.nan,
                     hi=b[2] if b else np.nan))
rows += E_OUT  # E: point estimate (not bootstrap mean), within-cohort pairs
out = config.CACHES / 'figureS7_subgroup_aucs.tsv'
pd.DataFrame(rows).to_csv(out, sep='\t', index=False, float_format='%.4f')
print(f'wrote {out}')
