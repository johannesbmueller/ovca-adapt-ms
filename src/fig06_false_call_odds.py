"""Figure 6 - clinical characteristics of false calls (ADAPT-MS classifier, Basic mode).

Odds ratios for a false call at P(malignant) 0.5: (A) false positives among benign adnexal
masses, (B) false negatives among malignant tumours; discovery out-of-fold predictions plus
Val1-Val4 and ValRP. Univariate Mantel-Haenszel odds ratios stratified by cohort (BH-FDR within
panel) and one Firth-penalised multivariable logistic regression per panel with cohort fixed
effects.

Inputs beyond the standard tables are INTERNAL Record-ID-level annotation exports (pathology
free text and protocol deviations of the discovery cohort, family history, analyte). They are
not distributed; see data/README.md. Point config.ANNOT_* at them (environment variables
OVCA_ANNOT_SERRF, OVCA_ANNOT_FAMILY_1, OVCA_ANNOT_FAMILY_2, OVCA_ANNOT_FAMILY_LAB,
OVCA_ANNOT_ANALYTE). They are read with usecols only.

Writes  config.PANELS/Figure6/Figure6_error_odds.{pdf,png,svg}, config.FIGURES_OUT/Figure6.*
        config.CACHES/figure6_error_odds.tsv          (aggregate table, no per-sample rows)
        config.DIAGNOSTICS/figure6_error_odds.xlsx    (INTERNAL, per-sample, git-ignored)

Run:  OVCA_SET=recal PYTHONIOENCODING=utf-8 python src/fig06_false_call_odds.py

Development history (working-tree script): FIGURE 6 (2026-12-17): copy of _fig5_error_odds.py with the healthy-control panel dropped
(author request: benign false positives and malignant false negatives only, ADAPT-MS Basic).
Rows that only carry data for healthy women are removed.

Former header -- FIGURE 5 CANDIDATE (2026-12): odds ratios for a false call, Basic ADAPT-MS, updated metadata.
Derived from _error_enrichment_v2.py (Dec 1). Changes: Basic model only (100 features); healthy and
high-risk women re-scored with that model (_score_healthy_controls_2026_12.py), high-risk as its own
row; updated aligned metadata (Dec 2026 export, policy exclusions, serum runs out); new rows for
alcohol, surgery and tumour site; serum-analyte and "awaiting export" rows dropped; annotation
sources read with usecols only; figure drawn at the paper page size (utils.exactfig).

Original v2 description: side-by-side FP / FN, univariate +
multivariable, all categories from the clinical team's FP/FN review (mail 2026-12-01).

Three panels share ONE row list, so the odds ratio for a false call can be read across:
  A  False positive among benign adnexal masses   (scored in the paper)
  B  False negative among malignant               (scored in the paper)
  C  False positive among healthy controls        (NOT in the paper AUCs; scored separately
     with the discovery-trained model by _score_healthy_controls.py)

Per row two estimates:
  o  univariate: level vs the other KNOWN levels, Mantel-Haenszel stratified by cohort
     (cohort rows: Fisher), BH-FDR within panel
  ◆  multivariable: one Firth-penalised logistic regression per panel, error ~ predictors + cohort fixed
     effects (predictors listed in MV_* below). Discovery-only annotations (pathology-report
     flags, protocol deviations) are 0 outside discovery; with cohort fixed effects their
     coefficient is estimated within discovery only.

Call at P(malignant) 0.5. Samples: discovery out-of-fold (5-fold CV) + Val1-4 + ValRP
(ValRP: cohort only). Model shown: Basic (discovery: out-of-fold basic-mode CV).

Annotation sources (INTERNAL, Record-ID level):
  * aligned metadata (repo)                         category, pathology, stage, demographics
  * SERRF corrected Uchicago Cohort.xlsx (TCID)     discovery only: free-text pathology
      comments -> torsion / necrosis / rete / focal epithelial proliferation / low-grade
      serous; plasma protocol deviations (RBC lysis, >4 h, OR blood, cold chain, other); grade
  * clinical exports 2024-09 / 2025-01 / 2025-02    family history of ovarian / breast cancer
  * Complete_metadata_OvCa_Plasma_20251121.csv       analyte collected (plasma / serum)
Categories in the mail that are not in any export yet (incidental other cancers, very rare
tumours, rare metabolic syndromes, extraovarian on chemotherapy, cold chain broken) are kept
as rows marked "awaiting RedCap export" so the figure updates once the new export arrives.

"""
import os
import pickle
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import config  # noqa: E402

REPO = str(config.REPO_ROOT)
AL = str(config.ALIGNED_METADATA)
CACHES = str(config.CACHES)            # Basic cache + discovery CV (identical in both figure sets)
SERRF = str(config.ANNOT_SERRF_UCHICAGO)
FAM = [str(p) for p in config.ANNOT_FAMILY_HISTORY]
FAM_LAB = str(config.ANNOT_FAMILY_HISTORY_LAB)
ANALYTE = str(config.ANNOT_ANALYTE)
HEALTHY = ''                           # healthy-control panel dropped for Figure 6
FIG = str(config.PANELS / 'Figure6')
OUT = str(config.DIAGNOSTICS / 'figure6_error_odds.xlsx')   # INTERNAL: carries Record IDs
os.makedirs(FIG, exist_ok=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
VAL = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
PANEL_COHORTS = ['Discovery', 'Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
CA125 = 'CA-125 at the time of blood collection (within 1 week)'
MIN_N = 3          # below this a row is shown as n<3, not tested
PANELS = [('benign', 'A  False positive: benign adnexal mass called malignant'),
          ('malignant', 'B  False negative: malignant called benign')]

# ================================================================ predictions
def predictions(model):
    rows = []
    cv = pd.read_csv(os.path.join(CACHES, 'discovery_cv_predictions.tsv'), sep='\t')
    d = cv[cv['mode'] == {'Basic': 'basic', 'Sequential': 'oracle'}[model]]
    rows.append(pd.DataFrame({'sample': d['sample'], 'cohort': 'Discovery', 'y_mal': d.y_mal, 'p_mal': d.p_mal}))
    r = pickle.load(open(os.path.join(CACHES, f'ADAPT_MS_EN_{model}_results.pkl'), 'rb'))['all_results']
    for c in VAL:
        d = r[c]
        rows.append(pd.DataFrame({'sample': d['sample'], 'cohort': c,
                                  'y_mal': 1 - d.true_label_encoded.astype(int), 'p_mal': 1 - d.probability}))
    P = pd.concat(rows, ignore_index=True)
    P['panel'] = np.where(P.y_mal == 1, 'malignant', 'benign')
    if False and os.path.exists(HEALTHY):   # healthy panel dropped (Figure 6)
        h = pd.read_csv(HEALTHY, sep='\t')
        h = h[(h.model == 'Basic') & (h.status == 'ok')]
        P = pd.concat([P, pd.DataFrame({'sample': h['sample'], 'cohort': h.cohort, 'y_mal': 0,
                                        'p_mal': h.p_mal, 'panel': 'healthy'})], ignore_index=True)
    P = P.dropna(subset=['p_mal'])
    P['wrong'] = ((P.p_mal >= 0.5).astype(int) != P.y_mal)
    return P.reset_index(drop=True)


# ================================================================ annotation
meta = pd.concat([pd.read_csv(os.path.join(AL, f'OvCa_{c}_metadata_aligned.txt'), sep='\t', index_col=0)
                  for c in ['Discovery'] + VAL])
meta = meta[~meta.index.duplicated()]

_sc = pd.read_excel(SERRF, sheet_name=0, nrows=0).columns
ser = pd.read_excel(SERRF, sheet_name=0, usecols=[c for c in _sc if c in ('Tissue Culture ID (TCID)', 'Pathology comments',
                    'Grade', 'Mixed Histology') or 'deviations' in c])   # identifiers never read
ser['TCID'] = ser['Tissue Culture ID (TCID)'].astype(str).str.strip()
ser = ser.drop_duplicates('TCID').set_index('TCID')

_fc = ['record_id', 'fx_ovca', 'fx_brca']
fam = pd.concat([pd.read_excel(FAM[0], usecols=_fc), pd.read_csv(FAM[1], usecols=_fc, low_memory=False)])
fam = fam.groupby('record_id').max()            # 1 = yes (verified against the labelled export), 2 = unknown
fl = pd.read_csv(FAM_LAB, encoding='latin1', usecols=['Record ID ', 'Family history of ovarian cancer?',
                 'Family history of breast cancer?']).set_index('Record ID ')
for c, k in (('Family history of ovarian cancer?', 'fx_ovca'), ('Family history of breast cancer?', 'fx_brca')):
    lab = fl[c].map({'Yes': 1, 'No': 0, 'Unknown': 2}).groupby(level=0).max()
    fam = fam.combine_first(lab.rename(k).to_frame())
fam = fam.groupby(level=0).max()
fam.index = pd.to_numeric(fam.index, errors='coerce')
fam = fam[fam.index.notna()]



def yesno(mask, known):
    """True / False where known, NaN where unknown."""
    out = pd.Series(np.where(mask, 1.0, 0.0), index=mask.index)
    return out.where(known)


def annotate(P):
    M = meta.reindex(P['sample'].values).reset_index(drop=True)
    A = pd.DataFrame(index=P.index)
    disc = (P.cohort == 'Discovery').values
    redcap = (P.cohort != 'ValRP').values
    A['cohort'] = P.cohort.values
    num = lambda c: pd.to_numeric(M[c], errors='coerce')
    age, bmi = num('Patient age'), num('Body mass index')
    meno = M['Menopausal status'].astype(str).str.split(' \\(').str[0].replace('nan', np.nan)
    sub = M['Sample subcategory'].astype(str)
    path = M['Pathology'].astype(str)
    stg = M['Ovarian Cancer Stage'].astype(str)
    mut = M['Mutation carrier?']
    rid = M['Record ID ']
    # --- pathology-report / deviation annotation (discovery, via TCID)
    S = ser.reindex(M['Tissue Culture ID (TCID)'].astype(str).str.strip().values).reset_index(drop=True)
    has_s = S['Pathology comments'].notna() | S.filter(like='deviations').notna().any(axis=1)
    txt = S['Pathology comments'].fillna('').str.lower()
    neg = lambda p: txt.str.contains(p) & ~txt.str.contains(r'(no|without|negative for)\s+(\w+\s+){0,2}(' + p + ')')
    has_txt = S['Pathology comments'].notna()
    dev = lambda k: S[f'What plasma protocol deviations? (choice={k})'].eq('Checked')
    F = fam.reindex(rid.values).reset_index(drop=True)
    fh_known = F.fx_ovca.isin([0, 1]) | F.fx_brca.isin([0, 1])
    fh = F.fx_ovca.eq(1) | F.fx_brca.eq(1)

    R = {}                                                   # row id -> (section, label, series)
    def add(sec, lab, s):
        R[(sec, lab)] = pd.Series(s, index=P.index).astype(float)

    for c in ['Discovery', 'Val1', 'Val2', 'Val3', 'Val4', 'ValRP']:
        add('Cohort', c + (' (CV)' if c == 'Discovery' else ''), (P.cohort == c).astype(float))
    for lo, hi, lab in ((0, 40, '<40'), (40, 50, '40-49'), (50, 60, '50-59'), (60, 70, '60-69'), (70, 200, '>=70')):
        add('Age', lab, yesno((age >= lo) & (age < hi), age.notna()))
    for lv in ['Pre-menopausal', 'Perimenopause', 'Post-menopausal', 'Surgical menopause']:
        add('Menopausal status', lv, yesno(meno == lv, meno.notna()))
    for lo, hi, lab in ((0, 25, '<25'), (25, 30, '25-30'), (30, 35, '30-35'), (35, 40, '35-40'), (40, 200, '>=40')):
        add('BMI', lab, yesno((bmi >= lo) & (bmi < hi), bmi.notna()))
    race = M['Race']
    for lv in ['White', 'Black or African American', 'Asian/ Mideast Indian', 'More than 1 race', 'Declined']:
        add('Race', lv, yesno(race == lv, race.notna()))
    add('Lifestyle / sampling', 'Current smoker', yesno(M['Smoking'] == 'Yes- current', M['Smoking'].notna()))
    alc = M['Alcohol consumption (>1 unit per week)']
    add('Lifestyle / sampling', 'Alcohol >1 unit/week', yesno(alc == 'Yes- current', alc.isin(['Yes- current', 'No- former', 'No- never'])))
    surg = M['Did the patient have surgery?']
    add('Lifestyle / sampling', 'No surgery (diagnosis without pathology)', yesno(surg == 'No', surg.isin(['Yes', 'No'])))
    site = M['Tumor site'] if 'Tumor site' in M else pd.Series(np.nan, index=M.index)
    add('Lifestyle / sampling', 'Lesion outside the ovary (tumour site)', yesno(site.notna() & (site != 'Ovary'), site.notna()))
    fast = M['What was the Patients fasting status?']
    add('Lifestyle / sampling', 'Non-fasting', yesno(fast == 'Non-Fasting', fast.isin(['Fasting', 'Non-Fasting'])))
    # --- risk (mail items 1 and 4)
    add('Hereditary / familial risk', 'BRCA carrier', yesno(mut == 'BRCA', mut.notna()))
    add('Hereditary / familial risk', 'Lynch syndrome', yesno(mut == 'Lynch syndrome', mut.notna()))
    add('Hereditary / familial risk', 'Other mutation carrier', yesno(mut == 'Other', mut.notna()))
    add('Hereditary / familial risk', 'Family history ovarian or breast cancer', yesno(fh, fh_known))
    pc = M['pooled_category'].astype(str)
    hrc = pc.eq('High-risk')
    hr = (mut.isin(['BRCA', 'Lynch syndrome'])) | fh | sub.str.contains('risk.reducing', case=False) | hrc
    add('Hereditary / familial risk', 'Any high risk (carrier, family history, risk-reducing)',
        yesno(hr, mut.notna() | fh_known | sub.str.contains('risk.reducing', case=False) | hrc))
    add('Hereditary / familial risk', 'High-risk category (vs healthy controls)',
        yesno(hrc, pd.Series(P.panel.eq('healthy').values)))
    add('Hereditary / familial risk', 'Healthy: risk-reducing surgery / surveillance',
        yesno(sub.str.contains('risk.reducing', case=False), pd.Series(redcap)))
    # --- tumour (FN side)
    st = np.select([stg.str.match(r'FIGO I[ABC]?\d?$|FIGO IC\d'), stg.str.match('FIGO II[ABC]'),
                    stg.str.match('FIGO III'), stg.str.match('FIGO IV'), stg.str.contains('Unknown')],
                   ['I', 'II', 'III', 'IV', 'unknown'], default='')
    stk = pd.Series(st != '')
    for lv in ['I', 'II', 'III', 'IV', 'unknown']:
        add('Malignant: FIGO stage', f'Stage {lv}', yesno(pd.Series(st == lv), stk))
    bl = sub.str.startswith('Borderline')
    for lv in ['Borderline- serous', 'Borderline- mucinous', 'Borderline- STIC']:
        add('Malignant: borderline / low grade (mail item 2)', lv.replace('Borderline- ', 'Borderline ').replace('STIC', 'STIC'),
            yesno(sub == lv, pd.Series(redcap)))
    add('Malignant: borderline / low grade (mail item 2)', 'Any borderline', yesno(bl, pd.Series(redcap)))
    lgs = neg(r'low[- ]grade serous') | (path.str.startswith('Serous') & S['Grade'].astype(str).str.startswith('1'))
    add('Malignant: borderline / low grade (mail item 2)', 'Low-grade serous (pathology report / grade 1)',
        yesno(lgs, has_s | S['Grade'].notna()))
    for lv in ['Serous papillary (Ca or LMP)', 'Endometrioid (Ca or LMP)', 'Clear cell (Ca or LMP)',
               'Mucinous (Ca or LMP)', 'Granulosa cell tumor', 'Rare ovarian (sertoli, scc and other)',
               'Carcinosarcoma', 'Gastro-intestinal tumor']:
        add('Malignant: histotype', lv.replace(' (Ca or LMP)', ''), yesno(path == lv, M['Pathology'].notna()))
    for lv in ['Malignant- ovarian non-epithelial', 'Malignant- GYN metastasis to ovary', 'Malignant- non-GYN metastasis']:
        add('Malignant: histotype', lv.replace('Malignant- ', ''), yesno(sub == lv, pd.Series(redcap)))
    ca = num(CA125)
    add('Clinical markers', 'Clinical CA-125 < 35 U/mL', yesno(ca < 35, ca.notna()))
    orads = num('O-RADS V-2')
    for lv in (2, 3, 4, 5):
        add('Clinical markers', f'O-RADS {lv}', yesno(orads == lv, orads.notna()))
    # --- benign / healthy pathology (FP side)
    for lv in ['Benign- epithelial', 'Benign- endometrioma/ endometriosis', 'Benign- non-epithelial',
               'Benign- inflammation', 'Benign- extraovarian', 'No Pathology- ORADS 1/2', 'No Pathology- ORADS 3',
               'No Pathology- ORADS 4', 'Healthy- no pathology', 'Healthy- uterine pathology',
               'Healthy- benign with pathology']:
        add('Benign / healthy: subcategory', lv, yesno(sub == lv, pd.Series(redcap)))
    for lv in ['Benign- (cystadeno)fibroma', 'Benign- teratoma', 'Benign- serous cyst', 'Benign- mucinous cyst',
               'Benign- endometrioma/ endometriosis', 'Benign- inflammation/ Hydro-/ Hemato-/ Pyo-salpinx',
               'Thecoma, fibrothecoma', 'Fibroid', 'Struma ovarii', 'Benign/ common/ physiologic cysts']:
        add('Benign: pathology', lv.replace('Benign- ', '').replace(' Hydro-/ Hemato-/ Pyo-salpinx', ' / -salpinx'),
            yesno(path == lv, M['Pathology'].notna()))
    # --- mail item 5/6: pathology-report findings (discovery)
    sec = 'Pathology report findings (mail items 5-6; discovery)'
    add(sec, 'Torsion', yesno(neg(r'tors(ion|ed)'), has_txt))
    add(sec, 'Necrosis / infarction', yesno(neg(r'necro\w*|infarct\w*'), has_txt))
    add(sec, 'Haemorrhage', yesno(neg(r'hemorrhag\w*|haemorrhag\w*'), has_txt))
    add(sec, 'Rete cyst', yesno(neg(r'\brete\b'), has_txt))
    add(sec, 'Focal epithelial proliferation', yesno(neg(r'focal epithelial prolif\w*'), has_txt))
    add(sec, 'Abscess', yesno(neg(r'abscess\w*'), has_txt))
    # --- pre-analytical (mail item 2)
    sec = 'Pre-analytical (mail item 2)'
    known_dev = S.filter(like='deviations').notna().any(axis=1)
    add(sec, 'RBC lysis', yesno(dev('RBC lysis'), known_dev))
    add(sec, 'Processed > 4 h after draw', yesno(dev('Blood processed >4 hrs post blood draw'), known_dev))
    add(sec, 'Cold chain broken', yesno(dev('Cold chain broken'), known_dev))
    add(sec, 'OR blood', yesno(dev('OR blood'), known_dev))
    add(sec, 'Other protocol deviation', yesno(dev('Other'), known_dev))
    return R, dict(age=age, meno=meno, bmi=bmi, sub=sub, path=path, st=pd.Series(st), ca=ca, mut=mut, fh=fh, hr=hr,
                   txt=txt, dev=dev, neg=neg, has_txt=has_txt, S=S)


# ================================================================ tests
def univariate(P, R, panel):
    m = P.panel == panel
    out = {}
    for key, s in R.items():
        x, w, coh = s[m], P.wrong[m], P.cohort[m]
        kn = x.notna()
        n1 = int((x == 1).sum())
        rec = {'n': n1, 'errors': int(w[x == 1].sum()), 'n_known': int(kn.sum())}
        rec['error rate'] = rec['errors'] / n1 if n1 else np.nan
        rec['error rate rest'] = w[x == 0].mean() if (x == 0).any() else np.nan
        if n1 < MIN_N or (x == 0).sum() < MIN_N:
            out[key] = rec
            continue
        if key[0] == 'Cohort':
            a, b, c, d = rec['errors'], n1 - rec['errors'], int(w[x == 0].sum()), int((~w[x == 0]).sum())
            orr = ((a + .5) * (d + .5)) / ((b + .5) * (c + .5))
            se = np.sqrt(1 / (a + .5) + 1 / (b + .5) + 1 / (c + .5) + 1 / (d + .5))
            rec.update(OR=orr, lo=orr * np.exp(-1.96 * se), hi=orr * np.exp(1.96 * se),
                       p=stats.fisher_exact([[a, b], [c, d]])[1], test='Fisher')
        else:
            tabs = []
            for _, g in pd.DataFrame({'x': x[kn], 'w': w[kn], 'c': coh[kn]}).groupby('c'):
                t = np.array([[((g.x == 1) & g.w).sum(), ((g.x == 1) & ~g.w).sum()],
                              [((g.x == 0) & g.w).sum(), ((g.x == 0) & ~g.w).sum()]], float)
                if t[0].sum() > 0 and t[1].sum() > 0 and t[:, 0].sum() > 0 and t[:, 1].sum() > 0:
                    tabs.append(t + 0.5 * (t == 0).any())
            if tabs:
                stt = StratifiedTable(tabs)
                lo, hi = stt.oddsratio_pooled_confint()
                rec.update(OR=stt.oddsratio_pooled, lo=lo, hi=hi, p=stt.test_null_odds(correction=True).pvalue,
                           test=f'CMH ({len(tabs)} cohorts)')
        out[key] = rec
    T = pd.DataFrame(out).T
    T.index = pd.MultiIndex.from_tuples(T.index, names=['section', 'row'])
    ok = T['p'].notna() if 'p' in T else pd.Series(False, index=T.index)
    T['FDR'] = np.nan
    if ok.any():
        T.loc[ok, 'FDR'] = multipletests(T.loc[ok, 'p'].astype(float), method='fdr_bh')[1]
    return T


MV = {   # panel -> list of row keys used as predictors (cohort fixed effects added automatically)
    'benign': [('Menopausal status', 'Post-menopausal'), ('Menopausal status', 'Perimenopause'),
               ('Menopausal status', 'Surgical menopause'), ('Age', 'AGE10'), ('BMI', '>=40'), ('BMI', '35-40'),
               ('Race', 'Black or African American'), ('Lifestyle / sampling', 'Current smoker'),
               ('Lifestyle / sampling', 'Non-fasting'),
               ('Hereditary / familial risk', 'Any high risk (carrier, family history, risk-reducing)'),
               ('Benign / healthy: subcategory', 'Benign- epithelial'),
               ('Benign / healthy: subcategory', 'Benign- endometrioma/ endometriosis'),
               ('Benign / healthy: subcategory', 'Benign- inflammation'),
               ('Benign / healthy: subcategory', 'Benign- extraovarian'),
               ('Benign / healthy: subcategory', 'No Pathology- ORADS 1/2'),
               ('Pathology report findings (mail items 5-6; discovery)', 'Torsion'),
               ('Pathology report findings (mail items 5-6; discovery)', 'Necrosis / infarction'),
               ('Pathology report findings (mail items 5-6; discovery)', 'Rete cyst'),
               ('Pre-analytical (mail item 2)', 'RBC lysis'),
               ],
    'malignant': [('Malignant: FIGO stage', 'Stage I'), ('Malignant: FIGO stage', 'Stage II'),
                  ('Malignant: FIGO stage', 'Stage unknown'),
                  ('Malignant: borderline / low grade (mail item 2)', 'Any borderline'),
                  ('Malignant: histotype', 'Mucinous'), ('Malignant: histotype', 'ovarian non-epithelial'),
                  ('Malignant: histotype', 'GYN metastasis to ovary'), ('Malignant: histotype', 'non-GYN metastasis'),
                  ('Clinical markers', 'Clinical CA-125 < 35 U/mL'), ('Clinical markers', 'CA125_MISSING'),
                  ('Menopausal status', 'Post-menopausal'), ('Age', 'AGE10'), ('BMI', '>=40'), ('BMI', '35-40'),
                  ('Race', 'Black or African American'),
                  ('Hereditary / familial risk', 'Any high risk (carrier, family history, risk-reducing)'),
                  ('Pathology report findings (mail items 5-6; discovery)', 'Necrosis / infarction'),
                  ('Pre-analytical (mail item 2)', 'RBC lysis'),
                  ],
    'healthy': [('Menopausal status', 'Post-menopausal'), ('Age', 'AGE10'), ('BMI', '>=40'), ('BMI', '35-40'),
                ('Race', 'Black or African American'),
                ('Hereditary / familial risk', 'Any high risk (carrier, family history, risk-reducing)'),
                ('Benign / healthy: subcategory', 'Healthy- uterine pathology'),
                ('Benign / healthy: subcategory', 'Healthy- benign with pathology'),
                ('Pre-analytical (mail item 2)', 'RBC lysis'),
                ],
}


def firth_logit(y, X, maxiter=200, tol=1e-8):
    """Firth (Jeffreys-prior) penalised logistic regression; finite estimates under
    separation / small groups. Returns beta, Wald SE (from the penalised information)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    for _ in range(maxiter):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        XtWX = X.T @ (X * W[:, None])
        inv = np.linalg.pinv(XtWX)
        h = np.einsum('ij,jk,ik->i', X * np.sqrt(W)[:, None], inv, X * np.sqrt(W)[:, None])
        U = X.T @ (y - p + h * (0.5 - p))
        step = inv @ U
        mx = np.abs(step).max()
        if mx > 5:
            step *= 5 / mx
        beta += step
        if mx < tol:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    inv = np.linalg.pinv(X.T @ (X * (p * (1 - p))[:, None]))
    return beta, np.sqrt(np.diag(inv))


def multivariable(P, R, X, panel):
    """Firth logistic regression, error ~ predictors + cohort fixed effects (ValRP excluded:
    no covariates). Unknown -> 0 (plus a missing indicator for age); binary predictors with
    fewer than MIN_N positive samples are dropped."""
    m = (P.panel == panel) & (P.cohort != 'ValRP')
    y = P.wrong[m].astype(int)
    D = pd.DataFrame(index=y.index)
    for key in MV[panel]:
        if key[1] == 'AGE10':
            a = X['age'][m]
            D[key] = (a.fillna(a.median()) - 50) / 10
            if a.isna().sum() >= MIN_N:
                D[('Age', 'AGE_MISSING')] = a.isna().astype(float)
        elif key[1] == 'CA125_MISSING':
            D[key] = X['ca'][m].isna().astype(float)
        else:
            D[key] = R[key][m].fillna(0)
    keep = [k for k in D.columns if not (set(D[k].unique()) <= {0, 1}) or D[k].sum() >= MIN_N]
    D = D[keep]
    coh = pd.get_dummies(P.cohort[m], prefix='cohort', drop_first=True).astype(float)
    Z = pd.concat([pd.Series(1.0, index=y.index, name='const'),
                   D.set_axis([f'v{i}' for i in range(D.shape[1])], axis=1), coh], axis=1)
    Z = Z.loc[:, (Z.std() > 0) | (Z.columns == 'const')]
    beta, se = firth_logit(y.values, Z.values)
    bs = dict(zip(Z.columns, zip(beta, se)))
    out = {}
    for i, k in enumerate(keep):
        if f'v{i}' not in bs:
            continue
        b, s = bs[f'v{i}']
        out[k] = {'MV OR': np.exp(b), 'MV lo': np.exp(b - 1.96 * s), 'MV hi': np.exp(b + 1.96 * s),
                  'MV p': 2 * stats.norm.sf(abs(b / s))}
    info = {'n': int(len(y)), 'events': int(y.sum()), 'predictors': len(out)}
    T = pd.DataFrame(out).T
    if len(T):
        T.index = pd.MultiIndex.from_tuples(T.index, names=['section', 'row'])
    return T, info


# ================================================================ figure
def color(p, fdr):
    if pd.notna(fdr) and fdr < 0.05:
        return '#D55E00'
    if pd.notna(p) and p < 0.05:
        return '#E69F00'
    return '#8c8c8c'


def figure(model, res, infos, P, R):
    """Paper-style page (534 pt wide, Arial 7 pt) via utils.exactfig."""
    sys.path.insert(0, REPO)
    from utils import exactfig as xf
    from matplotlib.lines import Line2D
    rows = list(R.keys())
    extra = []
    for pn in res:
        if res[pn] is None:
            continue
        for k in res[pn].index:
            if k not in rows and k not in extra:
                extra.append(k)
    order = []
    for sec in dict.fromkeys([r[0] for r in rows]):
        order += [r for r in rows if r[0] == sec] + [r for r in extra if r[0] == sec]
    labels = {('Age', 'AGE10'): 'per 10 years (MV only)', ('Age', 'AGE_MISSING'): 'age missing (MV only)',
              ('Clinical markers', 'CA125_MISSING'): 'CA-125 not recorded (MV only)',
              ('Hereditary / familial risk', 'Any high risk (carrier, family history, risk-reducing)'): 'Any high risk',
              ('Hereditary / familial risk', 'High-risk category (vs healthy controls)'): 'High-risk category',
              ('Hereditary / familial risk', 'Healthy: risk-reducing surgery / surveillance'): 'Risk-reducing surgery / surveillance',
              ('Malignant: borderline / low grade (mail item 2)', 'Low-grade serous (pathology report / grade 1)'): 'Low-grade serous (report / grade 1)'}
    order = [r for r in order if r != ('Benign / healthy: subcategory', 'Benign- inflammation')]   # excluded by policy
    # Figure 6: keep only rows with data (n>0 or an MV estimate) in at least one of the two panels
    def _has(r):
        for pn, _ in PANELS:
            T = res[pn]
            if T is not None and r in T.index:
                q = T.loc[r]
                if (pd.notna(q.get('n', np.nan)) and q.get('n', 0) > 0) or pd.notna(q.get('MV OR', np.nan)):
                    return True
        return False
    order = [r for r in order if _has(r)]
    ypos, y, secpos, last = {}, 0, [], None
    for r in order:
        if r[0] != last:
            y += 0.3
            secpos.append((y, r[0]))
            y += 1
            last = r[0]
        ypos[r] = y
        y += 1
    H = y
    W, TOP, BOT = 420.0, 58.0, 44.0
    pitch = min(7.4, (781 - TOP - BOT) / H)
    PH = TOP + BOT + pitch * H
    page = xf.Page(W, PH)
    X0, AW, GAP = 168.0, 76.0, 44.0
    titles = {'benign': 'False positive\nbenign adnexal mass', 'malignant': 'False negative\nmalignant',
              'healthy': 'False positive\nhealthy and high-risk women'}
    axs = []
    for i, (pn, _) in enumerate(PANELS):
        x0 = X0 + i * (AW + GAP)
        ax = page.axes(x0, TOP, x0 + AW, TOP + pitch * H)
        axs.append(ax)
        T = res[pn]
        for sy, _ in secpos:
            ax.axhspan(sy - 0.5, sy + 0.5, color='#eeeeee', zorder=0, lw=0)
        for r in order:
            yy = ypos[r]
            rec = T.loc[r] if (T is not None and r in T.index) else pd.Series(dtype=object)
            if pd.notna(rec.get('OR', np.nan)):
                col = color(rec['p'], rec['FDR'])
                ax.errorbar(rec['OR'], yy - 0.16, xerr=[[rec['OR'] - rec['lo']], [rec['hi'] - rec['OR']]], fmt='o',
                            color=col, ms=2.4, mew=0.25, mec=xf.INK, lw=0.6, capsize=0, zorder=3)
            if pd.notna(rec.get('MV OR', np.nan)):
                sg = rec['MV p'] < 0.05
                col = '#000000' if sg else '#9a9a9a'
                ax.errorbar(rec['MV OR'], yy + 0.2, xerr=[[rec['MV OR'] - rec['MV lo']], [rec['MV hi'] - rec['MV OR']]],
                            fmt='D', color=col, mfc=col if sg else 'white', ms=2.2, mew=0.4, lw=0.5, capsize=0, zorder=3)
            n = rec.get('n', np.nan)
            if pd.notna(n) and r[1] not in labels and n > 0:
                txt = f"{int(rec['errors'])}/{int(n)}" if n >= MIN_N else f'n={int(n)}'
                ax.text(1.04, yy, txt, transform=ax.get_yaxis_transform(), va='center', fontsize=5.5,
                        color=color(rec.get('p'), rec.get('FDR')) if pd.notna(rec.get('OR', np.nan)) else '#9a9a9a')
        ax.set_xscale('log')
        ax.set_xlim(0.03, 40)
        ax.set_xticks([0.1, 1, 10])
        ax.set_xticklabels(['0.1', '1', '10'])
        ax.axvline(1, color=xf.INK, lw=0.5)
        ax.set_ylim(H - 0.3, -0.7)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_xlabel('Odds ratio (95% CI)')
        sub = P[P.panel == pn]
        page.text(x0 + AW / 2, TOP - 22, titles[pn], size=7, weight='bold', ha='center', va='baseline')
        page.text(x0 + AW / 2, TOP - 5, f'{int(sub.wrong.sum())}/{len(sub)} false calls ({sub.wrong.mean():.0%})',
                  size=6, ha='center', color='#444444')
        page.letter(x0 - 10, TOP - 34, 'AB'[i])
    ax0 = axs[0]
    for r in order:
        ax0.text(-0.06, ypos[r], labels.get(r, r[1])[:46], transform=ax0.get_yaxis_transform(), ha='right',
                 va='center', fontsize=6)
    for sy, sname in secpos:
        nm = sname.split(' (mail')[0].replace('(mail item 2)', '').replace('Benign / healthy', 'Benign').strip()
        ax0.text(-1.95, sy, nm, transform=ax0.get_yaxis_transform(), ha='left', va='center', fontsize=6.3,
                 fontweight='bold')
    leg = [Line2D([], [], marker='o', ls='', ms=3, mec=xf.INK, mew=0.25, color='#D55E00', label='univariate, FDR < 0.05'),
           Line2D([], [], marker='o', ls='', ms=3, mec=xf.INK, mew=0.25, color='#E69F00', label='univariate, p < 0.05'),
           Line2D([], [], marker='o', ls='', ms=3, mec=xf.INK, mew=0.25, color='#8c8c8c', label='univariate, n.s.'),
           Line2D([], [], marker='D', ls='', ms=2.6, color='k', label='multivariable, p < 0.05'),
           Line2D([], [], marker='D', ls='', ms=2.6, color='#9a9a9a', mfc='white', label='multivariable, n.s.')]
    page.fig.legend(handles=leg, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6, frameon=False,
                    handletextpad=0.2, columnspacing=1.0)
    for o in (os.path.join(FIG, 'Figure6_error_odds'), str(config.FIGURES_OUT / 'Figure6')):
        page.save(o)
    return page


# ================================================================ run
allres = {}
for model in ('Basic',):
    P = predictions(model)
    R, X = annotate(P)
    res, infos = {}, {}
    for pn, _ in PANELS:
        if not (P.panel == pn).any():
            res[pn] = None
            continue
        U = univariate(P, R, pn)
        Mv, info = multivariable(P, R, X, pn)
        res[pn] = U.join(Mv, how='outer') if len(Mv) else U
        infos[pn] = info
        print(f'{model} {pn}: {info}')
    figure(model, res, infos, P, R)
    allres[model] = (res, infos, P, R)

# ---------------------------------------------------------------- outputs
res, infos, P, R = allres['Basic']
pd.set_option('display.width', 250, 'display.max_colwidth', 60)
for pn, _ in PANELS:
    if res[pn] is None:
        continue
    T = res[pn]
    show = T[(T['p'].astype(float) < 0.05) | (T.get('MV p', pd.Series(1, index=T.index)).astype(float) < 0.05)]
    print(f'\n== Basic, {pn}')
    print(show[['n', 'errors', 'error rate', 'error rate rest', 'OR', 'p', 'FDR'] +
               [c for c in ['MV OR', 'MV p'] if c in T]].astype(float).round(3).to_string())
agg = []
for pn, _ in PANELS:
    if res[pn] is not None:
        t_ = res[pn].reset_index()
        t_.insert(0, 'panel', pn)
        agg.append(t_)
pd.concat(agg).to_csv(os.path.join(CACHES, 'figure6_error_odds.tsv'), sep='\t', index=False)
print('wrote', os.path.join(CACHES, 'figure6_error_odds.tsv'), '(aggregate counts and odds ratios only)')
ann = pd.DataFrame({f'{k[0]} | {k[1]}': v for k, v in R.items()})
ann.insert(0, 'Record ID', meta['Record ID '].reindex(P['sample'].values).values)
ann.insert(1, 'sample', P['sample'].values)
ann.insert(2, 'panel', P.panel.values)
ann.insert(3, 'P(malignant) Basic', P.p_mal.values)
ann.insert(4, 'false call', P.wrong.values)
with pd.ExcelWriter(OUT) as xw:
    pd.DataFrame({'Item': ['Purpose', 'Panels', 'Univariate', 'Multivariable', 'Sources', 'Caveats'],
                  'Description': [
                      'Clinical subgroups in which ADAPT-MS false calls are over/under-represented; all categories from the '
                      'clinical FP/FN review (mail 2026-12-01) that exist in any export.',
                      'Benign FP and malignant FN from the paper (discovery CV + validation); no healthy panel.',
                      'Level vs other known levels; Mantel-Haenszel stratified by cohort; BH-FDR within panel.',
                      'Firth-penalised logistic regression per panel with cohort fixed effects (ValRP excluded: no covariates); predictors with < 3 positive samples dropped.',
                      'Aligned metadata; SERRF Uchicago export (discovery pathology comments + protocol deviations, via TCID); '
                      'clinical exports 2024-09/2025-01/2025-02 (family history); Complete_metadata 2025-11-21 (analyte).',
                      'Pathology-report flags are keyword searches of free text (negations like "no necrosis" removed). '
                      'Serum = serum ticked as collected for that visit, not necessarily the aliquot measured. '
                      'Current metadata, before the 2026-12 RedCap re-review.']}).to_excel(xw, 'README', index=False)
    for model, (res_, infos_, _, _) in allres.items():
        for pn, _ in PANELS:
            if res_[pn] is not None:
                res_[pn].to_excel(xw, f'{model[:3]}_{pn}')
    ann.to_excel(xw, 'Per_sample_annotation', index=False)
print('written')
