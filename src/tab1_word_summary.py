"""Table 1 in the condensed, Word-ready form used in the manuscript.

The full Table1 (28 rows x 35 columns: every variable x 6 cohorts x 4 categories) is right
for the HTML supplement but cannot be read on a Word page. This builds the compact form
journals expect: one column per diagnostic category, pooled across all six cohorts, with a
cohort-composition block so the pooling stays transparent.

Two defects in the wide table are fixed here:
  * ValRP's 'Sample category' is spelled 'Malignant/Borderlineadnexal  mass' (no space after
    the slash, double space before 'mass'), so an exact match against the canonical label
    silently dropped its 104 malignant samples and reported ValRP as n=92 instead of 196.
    Categories are normalised before matching.
  * Several cells of the wide CSV contain a leaked pandas Series repr ('Variable\nDeclined
    4...') for the Declined / Other / smoking rows. Values here are formatted as scalars.

Reads
  discovery + validation aligned tables; config.CACHES for the derived summary

Writes
  config.TABLES/Table1_summary.{csv,html,xlsx}
"""
import os, re, sys
import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from utils.paper_utils import load_discovery_data, load_validation_metadata

OUT_TAB = str(config.TABLES)
RES = str(config.CACHES)
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

HEALTHY, BENIGN = 'Healthy control', 'Benign adnexal mass'
MALIG, METTOOV = 'Malignant/ borderline adnexal mass', 'Extraovarian malignancy'
CATS = [HEALTHY, BENIGN, MALIG, METTOOV]
SHORT = {HEALTHY: 'Healthy control', BENIGN: 'Benign adnexal mass',
         MALIG: 'Malignant/borderline', METTOOV: 'MetToOv'}

AGE, BMI = 'Patient age', 'Body mass index'
CA125 = 'CA-125 at the time of blood collection (within 1 week)'
MENO, RACE = 'Menopausal status', 'Race'


def norm_cat(x):
    """Normalise a Sample category label: collapse whitespace and case so cohort-specific
    spellings ('Malignant/Borderlineadnexal  mass') match the canonical categories."""
    if not isinstance(x, str):
        return None
    s = re.sub(r'\s+', ' ', x).strip().lower().replace('/ ', '/').replace('/', '/ ')
    for c in CATS:
        t = re.sub(r'\s+', ' ', c).strip().lower().replace('/ ', '/').replace('/', '/ ')
        if s == t:
            return c
    if 'malignant' in s and 'borderline' in s:
        return MALIG
    if 'extraovarian' in s:
        return METTOOV
    if s.startswith('benign'):
        return BENIGN
    if s.startswith('healthy'):
        return HEALTHY
    return None


# ---------------------------------------------------------------------------
# assemble one metadata frame across all cohorts
# ---------------------------------------------------------------------------
_, disc_meta, _ = load_discovery_data()
frames = [disc_meta.assign(cohort='Discovery')]
for c in COHORTS:
    m = load_validation_metadata(c)
    frames.append(m.assign(cohort=c))
M = pd.concat(frames, axis=0, ignore_index=False, sort=False)
M['cat'] = M['Sample category'].map(norm_cat)
M = M[M['cat'].notna()].copy()
print(f'pooled metadata: {len(M)} samples with a resolved diagnostic category')
print(pd.crosstab(M['cohort'], M['cat']).reindex(columns=CATS, fill_value=0).to_string())


def collapse_meno(v):
    """Match on the leading token, not on substrings: the pre-menopausal label reads
    'Pre-menopausal (Experiencing regular periods...)', and 'periods' contains 'peri', so a
    substring test for 'peri' silently reclassifies every pre-menopausal sample."""
    if not isinstance(v, str):
        return np.nan
    l = re.sub(r'\s+', ' ', v).strip().lower()
    if 'surgical' in l:
        return 'Surgical menopause'
    if l.startswith('post'):
        return 'Post-menopausal'
    if l.startswith('pre'):
        return 'Pre-menopausal'
    if l.startswith('peri'):
        return 'Peri-menopausal'
    return np.nan


def collapse_race(v):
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


def collapse_smoke(row):
    for col in M.columns:
        if 'smok' in col.lower():
            v = row.get(col)
            if isinstance(v, str):
                l = v.lower()
                if 'current' in l or l.startswith('yes'):
                    return 'Current'
                if 'former' in l:
                    return 'Former'
                if 'never' in l:
                    return 'Never'
    return np.nan


def collapse_mut(row):
    for col in M.columns:
        if 'mutation' in col.lower() or 'carrier' in col.lower():
            v = row.get(col)
            if isinstance(v, str):
                l = v.lower()
                if 'brca' in l:
                    return 'BRCA1/2'
                if 'lynch' in l:
                    return 'Lynch syndrome'
                if l.strip() in ('no', 'none', 'negative'):
                    return 'None'
    return np.nan


M['_meno'] = M[MENO].map(collapse_meno) if MENO in M.columns else np.nan
M['_race'] = M[RACE].map(collapse_race) if RACE in M.columns else np.nan
M['_smoke'] = M.apply(collapse_smoke, axis=1)
M['_mut'] = M.apply(collapse_mut, axis=1)

rows = []


def add(label, values, pval=''):
    rows.append(dict(Characteristic=label,
                     **{SHORT[c]: values.get(c, '—') for c in CATS},
                     Total=values.get('Total', '—'), p=pval))


# ---- N and cohort composition ----
n_by = {c: int((M['cat'] == c).sum()) for c in CATS}
n_by['Total'] = int(len(M))
add('No. of samples', {k: f'{v:,}' for k, v in n_by.items()})
for coh in ['Discovery'] + COHORTS:
    sub = M[M['cohort'] == coh]
    v = {c: str(int((sub['cat'] == c).sum())) for c in CATS}
    v['Total'] = str(len(sub))
    add(f'   {coh}', v)


def cont_row(label, col, fmt='{:.1f}'):
    if col not in M.columns:
        return
    x = pd.to_numeric(M[col], errors='coerce')
    vals, groups = {}, []
    for c in CATS:
        s = x[M['cat'] == c].dropna()
        groups.append(s.values)
        vals[c] = (f'{fmt.format(s.median())} [{fmt.format(s.quantile(.25))}'
                   f'–{fmt.format(s.quantile(.75))}]') if len(s) else '—'
    s = x.dropna()
    vals['Total'] = (f'{fmt.format(s.median())} [{fmt.format(s.quantile(.25))}'
                     f'–{fmt.format(s.quantile(.75))}]') if len(s) else '—'
    gg = [g for g in groups if len(g) >= 2]
    p = stats.kruskal(*gg).pvalue if len(gg) >= 2 else np.nan
    add(label, vals, fmt_p(p))


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return ''
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def cat_rows(label, col, order=None):
    if col not in M.columns:
        return
    d = M[[col, 'cat']].dropna()
    if d.empty:
        return
    tab = pd.crosstab(d[col], d['cat']).reindex(columns=CATS, fill_value=0)
    order = order or list(tab.index)
    order = [o for o in order if o in tab.index]
    try:
        p = stats.chi2_contingency(tab.loc[order].values)[1]
    except Exception:
        p = np.nan
    n_avail = {c: int(tab[c].sum()) for c in CATS}
    n_avail['Total'] = int(tab.values.sum())
    add(f'{label}, No. (%) [n evaluable {n_avail["Total"]:,}]', {}, fmt_p(p))
    for o in order:
        vals = {}
        for c in CATS:
            n = int(tab.loc[o, c]); tot = n_avail[c]
            vals[c] = f'{n} ({n / tot:.1%})' if tot else '—'
        n = int(tab.loc[o].sum())
        vals['Total'] = f'{n} ({n / n_avail["Total"]:.1%})'
        add(f'   {o}', vals)


cont_row('Age, years, median [IQR]', AGE)
cont_row('Body mass index, kg/m², median [IQR]', BMI)
cont_row('Serum CA-125, U/mL, median [IQR]', CA125, '{:.0f}')
cat_rows('Menopausal status', '_meno',
         ['Pre-menopausal', 'Peri-menopausal', 'Post-menopausal', 'Surgical menopause'])
cat_rows('Race', '_race', ['White', 'Black or African American', 'Asian',
                           'Other or more than one', 'Declined'])
cat_rows('Smoking status', '_smoke', ['Never', 'Former', 'Current'])
# Germline carrier rows removed 2026-12-30: carrier status was not recorded systematically
# (co-author request; also dropped from Supplementary Figure 6 and Figure 6).

T = pd.DataFrame(rows)
T = T.rename(columns={'p': 'P'})
print('\n' + '=' * 118)
print(T.to_string(index=False))
print('=' * 118)

os.makedirs(OUT_TAB, exist_ok=True)
T.to_csv(os.path.join(OUT_TAB, 'Table1_summary.csv'), index=False, encoding='utf-8-sig')
T.to_csv(os.path.join(RES, 'table1_summary.tsv'), sep='\t', index=False)
CAPTION = ('Table 1. Baseline characteristics of the study population, pooled across the '
           'discovery and five validation cohorts. Continuous variables are median '
           '[interquartile range] compared by Kruskal-Wallis test; categorical variables are '
           'number (percentage of samples with the variable recorded) compared by chi-square '
           'test. Percentages are computed within each column over the samples for which the '
           'variable was recorded, so denominators differ between variables; the evaluable n '
           'is given in each variable heading. Groups: healthy control (Healthy), benign '
           'adnexal mass (Benign), malignant adnexal mass (Malignant), metastasis to ovary '
           '(MetToOv). Cohorts are the University of Chicago Medical Center discovery cohort '
           '(2019–2022) and internal validation cohorts, Val1–Val4 (2022–2025), '
           'and the Roswell Park Comprehensive Cancer Center, Buffalo, NY, external '
           'validation cohort (ValRP).')
(T.style.hide(axis='index').set_caption(CAPTION)
 .set_table_styles([{'selector': 'caption',
                     'props': [('caption-side', 'top'), ('font-size', '10pt'),
                               ('text-align', 'left'), ('padding-bottom', '6px')]},
                    {'selector': 'th,td', 'props': [('font-family', 'Arial'),
                                                    ('font-size', '9pt'),
                                                    ('padding', '2px 6px')]}])
 .to_html(os.path.join(OUT_TAB, 'Table1_summary.html')))
# ---------------------------------------------------------------------------
# Excel, formatted for upload and for pasting into Word (shared style: table_builders)
# ---------------------------------------------------------------------------
from utils.table_builders import write_table_xlsx
FOOT = ('Serum CA-125 is the clinical assay; most healthy controls fall at its lower limit '
        'of detection.')
write_table_xlsx(T, os.path.join(OUT_TAB, 'Table1_summary.xlsx'), CAPTION, 'Table 1',
                 footnote=FOOT, label_width=46, col_width=21, bold_sections=True)

print(f'\nwrote Table1_summary.csv / .html / .xlsx to {OUT_TAB}')
