"""Supplementary Data 1: de-identified protein intensity matrix and minimal metadata.

One Excel workbook referred to by the Data availability statement:
  * sheet `Protein_intensities` - protein groups (rows) x samples (columns), log10 intensities
    exactly as analysed (discovery: the filtered, batch-corrected matrix with imputed values
    reverted to missing; validation: the single-sample DIA-NN searches). Empty = not quantified.
  * sheet `Sample_metadata` - one row per sample, matched on the same sample numbers.
  * sheet `README` - column definitions.

The sample set is the 1,638 samples of Table 1 (discovery 1,022; Val1-Val4, ValRP).

De-identification: samples are renumbered S0001.. after a seeded shuffle within each cohort
(run order, plate, well and acquisition date are not recoverable); no record IDs, dates,
free-text pathology, height or weight are written; age is given in 5-year bands (top-coded
at 85+), BMI rounded to the nearest whole number, CA-125 rounded to whole U/mL.

Output: config.TABLES/Supplementary_Data_1_protein_matrix_and_metadata.xlsx
"""
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import config
from utils.paper_utils import load_discovery_data, load_validation_metadata

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
ALIGNED = config.ALIGNED_METADATA
OUT = config.TABLES / 'Supplementary_Data_1_protein_matrix_and_metadata.xlsx'
SEED = 2026

HEALTHY, BENIGN = 'Healthy control', 'Benign adnexal mass'
MALIG, METTOOV = 'Malignant/borderline', 'Metastasis to the ovary (MetToOv)'
CA125 = 'CA-125 at the time of blood collection (within 1 week)'
TREATED = ['Surgery - interval', 'NACT - On chemotherapy', 'Adjuvant chemotherapy',
           'Surveillance - Recurrence', 'Recurrence - on chemotherapy']


def norm_cat(x):
    if not isinstance(x, str):
        return None
    s = re.sub(r'\s+', ' ', x).strip().lower()
    if s.startswith('healthy'):
        return HEALTHY
    if s.startswith('benign'):
        return BENIGN
    if 'extraovarian' in s:
        return METTOOV
    if 'malignant' in s and 'borderline' in s.replace('borderlineadnexal', 'borderline '):
        return MALIG
    return None


def meno(v):
    if not isinstance(v, str):
        return np.nan
    l = re.sub(r'\s+', ' ', v).strip().lower()
    if 'surgical' in l:
        return 'Surgical menopause'
    for k, lab in (('post', 'Post-menopausal'), ('pre', 'Pre-menopausal'), ('peri', 'Peri-menopausal')):
        if l.startswith(k):
            return lab
    return np.nan


def race(v):
    if not isinstance(v, str):
        return np.nan
    l = v.lower()
    if 'white' in l:
        return 'White'
    if 'black' in l or 'african' in l:
        return 'Black or African American'
    if 'asian' in l or 'mideast' in l:
        return 'Asian'
    if 'declin' in l:
        return 'Declined'
    return 'Other or more than one'


def smoke(v):
    if not isinstance(v, str):
        return np.nan
    l = v.lower()
    if 'current' in l or l.startswith('yes'):
        return 'Current'
    if 'former' in l:
        return 'Former'
    if 'never' in l:
        return 'Never'
    return np.nan


def age_band(v):
    v = pd.to_numeric(v, errors='coerce')
    if pd.isna(v):
        return np.nan
    if v >= 85:
        return '85+'
    lo = int(v // 5 * 5)
    return f'{lo}-{lo + 4}'


def figo(v):
    s = str(v)
    m = re.match(r'FIGO\s*(IV|III|II|I)', s)
    return f'FIGO {m.group(1)}' if m else np.nan


def treated(r):
    return any(str(r.get(c, '')) == 'Checked' for c in r.index if any(t in str(c) for t in TREATED))


def stratum(r, cat):
    """Case-mix strata of Figure 4 (fig05_case_mix.py)."""
    sub = str(r.get('Sample subcategory', ''))
    if cat in (MALIG, METTOOV):
        if treated(r):
            return 'Epithelial FIGO III-IV'
        if sub.startswith('Borderline'):
            return 'Borderline'
        if 'metastasis' in sub or cat == METTOOV:
            return 'Metastasis to the ovary'
        if 'non-epithelial' in sub:
            return 'Non-epithelial'
        st = figo(r.get('Ovarian Cancer Stage'))
        return 'Epithelial FIGO I-II' if st in ('FIGO I', 'FIGO II') else 'Epithelial FIGO III-IV'
    if cat == BENIGN:
        if sub.startswith('No Pathology'):
            return 'Imaging only (no surgery)'
        if 'endometrio' in sub:
            return 'Endometriosis'
        if 'non-epithelial' in sub:
            return 'Non-epithelial'
        if 'epithelial' in sub:
            return 'Epithelial'
        return 'Extraovarian / other'
    return np.nan


def opaque_id(cohort, raw):
    return f"{cohort}_{hashlib.sha1(str(raw).encode('utf-8')).hexdigest()[:12]}"


# ------------------------------------------------------------------ samples and intensities
disc_prot, disc_meta, gene_dict = load_discovery_data()
blocks, metas = [], []
disc_meta = disc_meta.assign(_cat=disc_meta['Sample category'].map(norm_cat))
disc_meta = disc_meta[disc_meta['_cat'].notna()]
blocks.append(disc_prot.loc[disc_meta.index])
metas.append(disc_meta.assign(_cohort='Discovery'))
for c in COHORTS:
    m = load_validation_metadata(c)
    m = m.assign(_cat=m['Sample category'].map(norm_cat))
    m = m[m['_cat'].notna()]
    vp = pd.read_csv(ALIGNED / f'OvCa_{c}_prot_aligned.txt', sep='\t', index_col=0)
    miss = m.index.difference(vp.index)
    if len(miss):
        print(f'  [{c}] {len(miss)} samples without a protein row (dropped)')
    m = m.loc[m.index.intersection(vp.index)]
    blocks.append(vp.loc[m.index])
    metas.append(m.assign(_cohort=c))

M = pd.concat(metas, axis=0, sort=False)
print(pd.crosstab(M['_cohort'], M['_cat']))

# seeded shuffle within cohort, then number S0001..
order = []
rng = np.random.default_rng(SEED)
for coh in ['Discovery'] + COHORTS:
    idx = list(M.index[M['_cohort'] == coh])
    rng.shuffle(idx)
    order += [(coh, r) for r in idx]
sid = {key: f'S{i + 1:04d}' for i, key in enumerate(order)}

# ------------------------------------------------------------------ gene names
genes = {}
try:
    pg = pd.read_csv(config.RAW_PG_MATRIX, sep='\t', usecols=['Protein.Group', 'Genes'])
    genes.update(dict(zip(pg['Protein.Group'], pg['Genes'])))
except Exception as e:
    print('  pg_matrix gene map unavailable:', e)
for c in COHORTS:
    d = config.VALIDATION_DIRS[c]
    for f in sorted(os.listdir(d)):
        if f.endswith('pg_matrix.tsv'):
            g = pd.read_csv(d / f, sep='\t', usecols=['Protein.Group', 'Genes'])
            for k, v in zip(g['Protein.Group'], g['Genes']):
                genes.setdefault(k, v)
for k, v in gene_dict.items():
    if v != k:
        genes.setdefault(k, v)


def gene_of(p):
    g = genes.get(p)
    if not isinstance(g, str):
        g = genes.get(str(p).split(';')[0].split('-')[0])
    return g if isinstance(g, str) else ''


# ------------------------------------------------------------------ protein sheet
frames = []
for m, b in zip(metas, blocks):
    coh = m['_cohort'].iloc[0]
    b = b.copy()
    b.index = [sid[(coh, r)] for r in b.index]
    frames.append(b)
P = pd.concat(frames, axis=0, sort=False)
P = P.loc[[sid[k] for k in order]]
P = P.dropna(axis=1, how='all').T                 # proteins x samples
P = P.loc[sorted(P.index)].round(4)
P.insert(0, 'Genes', [gene_of(p) for p in P.index])
P.index.name = 'Protein.Group'
print(f'protein sheet: {P.shape[0]} protein groups x {P.shape[1] - 1} samples')

# ------------------------------------------------------------------ predictions (validation)
pred = pd.read_csv(config.PREDICTIONS / 'adaptms_predictions.tsv', sep='\t')
p_basic = pred[pred.method == 'Basic'].set_index('sample_id')['p_mal']
p_recal = pred[pred.method == 'Recalibrated'].set_index('sample_id')['p_mal']

# ------------------------------------------------------------------ metadata sheet
rows = []
for coh, raw in order:
    r = M[(M['_cohort'] == coh)].loc[raw]
    if isinstance(r, pd.DataFrame):
        r = r.iloc[0]
    cat = r['_cat']
    key = opaque_id(coh, raw)
    classifier = ('malignant' if cat in (MALIG, METTOOV) else 'benign' if cat == BENIGN
                  else 'not used (healthy control)')
    ca = pd.to_numeric(r.get(CA125), errors='coerce')
    bmi = pd.to_numeric(r.get('Body mass index'), errors='coerce')
    orads = pd.to_numeric(r.get('O-RADS V-2'), errors='coerce')
    sub = r.get('Sample subcategory')
    rows.append({
        'Sample': sid[(coh, raw)],
        'Cohort': coh,
        'Site': 'Roswell Park' if coh == 'ValRP' else 'University of Chicago',
        'Diagnostic category': cat,
        'Classifier class': classifier,
        'Sample subcategory': sub if isinstance(sub, str) else np.nan,
        'Case-mix stratum': stratum(r, cat) if coh != 'ValRP' else np.nan,
        'FIGO stage': figo(r.get('Ovarian Cancer Stage')) if cat in (MALIG, METTOOV) else np.nan,
        'Age band (years)': age_band(r.get('Patient age')),
        'Menopausal status': meno(r.get('Menopausal status')),
        'Race (self-reported)': race(r.get('Race')),
        'BMI (kg/m2, rounded)': round(bmi) if pd.notna(bmi) else np.nan,
        'Smoking': smoke(r.get('Smoking')),
        'Serum CA-125 (U/mL, rounded)': round(ca) if pd.notna(ca) else np.nan,
        'O-RADS score': int(orads) if pd.notna(orads) else np.nan,
        'ADAPT-MS P(malignant)': round(p_basic.get(key, np.nan), 4),
        'ADAPT-MS recalibrated P(malignant)': round(p_recal.get(key, np.nan), 4),
        'Repository sample key': key if key in p_basic.index else np.nan,
    })
META = pd.DataFrame(rows)
n_pred = META['ADAPT-MS P(malignant)'].notna().sum()
print(f'metadata: {len(META)} samples; validation predictions matched for {n_pred}')

readme = pd.DataFrame([
    ('Protein_intensities', 'Protein groups (rows; DIA-NN Protein.Group and gene names) x samples (columns). '
     'log10 intensities as analysed. Discovery: filtered (protein groups in >=4% of samples), acquisition-plate '
     'batch-corrected with ComBat, imputed values reverted to missing. Validation: one DIA-NN search per sample '
     'against the discovery spectral library, not imputed or normalised. Empty cell = not quantified. Protein-group '
     'names are given as reported by each search, so a protein can appear under two group names (e.g. A0A024R1R8 '
     'and A0A024R1R8;Q9Y2S6); ADAPT-MS matches validation to discovery features by identical names.'),
    ('Sample', 'De-identified sample number (S0001-S1638), shared by both sheets. Numbers were assigned after a '
     'random shuffle within each cohort and carry no information on run order or date.'),
    ('Cohort / Site', 'Discovery and Val1-Val4: University of Chicago; ValRP: Roswell Park (external validation).'),
    ('Diagnostic category', 'Healthy control, benign adnexal mass, malignant/borderline tumour, or metastasis to the ovary.'),
    ('Classifier class', 'Class used by the ADAPT-MS classifier (malignant = malignant/borderline + MetToOv); '
     'healthy controls were not used for classifier training or evaluation.'),
    ('Sample subcategory', 'Study database subcategory (not available for ValRP).'),
    ('Case-mix stratum', 'Malignant and benign strata as defined for Figure 4 (not available for ValRP).'),
    ('FIGO stage', 'Main FIGO stage for malignant tumours, where recorded.'),
    ('Age band', '5-year bands, top-coded at 85+.'),
    ('BMI, CA-125', 'Rounded to whole numbers. CA-125 is the clinical serum value within one week of blood collection.'),
    ('O-RADS score', 'Pre-operative O-RADS US (v2022) score, where available.'),
    ('ADAPT-MS P(malignant)', 'Predicted probability of malignancy for validation adnexal masses (raw and '
     'site-recalibrated, Supplementary Figure 5).'),
    ('Repository sample key', 'Identifier used in the de-identified prediction files of the code repository '
     '(github.com/johannesbmueller/ovca-adapt-ms, results/predictions).'),
    ('Not included', 'Record IDs, dates, raw-file names, free-text pathology, height and weight are withheld to '
     'protect patient confidentiality; raw MS data and full metadata are available on request (Data availability).'),
], columns=['Item', 'Description'])

OUT.parent.mkdir(parents=True, exist_ok=True)
with pd.ExcelWriter(OUT, engine='openpyxl') as xw:
    readme.to_excel(xw, sheet_name='README', index=False)
    META.to_excel(xw, sheet_name='Sample_metadata', index=False)
    P.to_excel(xw, sheet_name='Protein_intensities')
print('wrote', config.rel(OUT) if hasattr(config, 'rel') else OUT)
