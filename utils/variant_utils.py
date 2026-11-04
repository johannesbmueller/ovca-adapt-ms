"""
Shared sample-selection filters for the two alternative (sensitivity) analyses of
Figures 3 and 4:

  variant 'noMtO'   — Benign vs Malignant only: drop the MetToOv ('Extraovarian
                      malignancy') category from BOTH classes / all cohorts, so
                      the malignant class is malignant/borderline adnexal mass
                      only (no metastasis-to-ovary).

  variant 'covfilt' — covariate-homogeneous subgroup:
                        * post-menopausal (incl. surgical menopause), AND
                        * BMI 18.5-29.9 kg/m2 (normal + overweight; drops
                          underweight <18.5 and obese >=30), AND
                        * age within a realistic fixed window 30-80 (outliers only).
                      Applied to discovery training AND validation. Malignant
                      class stays pooled (Malignant + MetToOv). ValRP has no clinical
                      covariates and is kept UNFILTERED (flagged).

The filter is expressed at the level of a single metadata row so every consumer
(classifier, ORADS pipeline, Supplementary Figure S4E) applies it identically.
"""
import numpy as np
import pandas as pd

BMI_LO, BMI_HI = 18.5, 29.9        # normal + overweight; drop underweight & obese
AGE_LO, AGE_HI = 30, 80            # realistic fixed window (outliers only)
MTO_CATEGORY = 'Extraovarian malignancy'
BENIGN = 'Benign adnexal mass'
MALIGNANT = 'Malignant'          # pooled_category value

VARIANTS = {
    'noMtO':   {'suffix': 'noMtO',
                'title': 'Benign vs Malignant (MetToOv excluded)'},
    'covfilt': {'suffix': 'covfilt',
                'title': 'Covariate-homogeneous subgroup (post-menopausal, BMI 18.5-29.9, age 30-80)'},
}


def _num(x):
    return pd.to_numeric(x, errors='coerce')


def is_post(status):
    """Post-menopausal, including surgical menopause (physiologically post)."""
    s = str(status)
    return s.startswith('Post-menopausal') or s == 'Surgical menopause'


def compute_age_bounds(disc_meta):
    """Per pooled-class age bounds = [Q1-1.5*IQR, Q3+1.5*IQR], computed on the
    discovery binary samples that already pass the post-menopausal + normal-BMI
    filter. Returns {pooled_category: (lo, hi)}."""
    mb = disc_meta[disc_meta['pooled_category'].isin([MALIGNANT, BENIGN])].copy()
    mb['__bmi'] = _num(mb['Body mass index'])
    mb['__age'] = _num(mb['Patient age'])
    f = mb[mb['Menopausal status'].map(is_post) & mb['__bmi'].between(BMI_LO, BMI_HI)]
    bounds = {}
    for cls, g in f.groupby('pooled_category'):
        q1, q3 = g['__age'].quantile([.25, .75])
        iqr = q3 - q1
        bounds[cls] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))
    return bounds


def keep_row(variant, *, sample_category, pooled_category, cohort,
             bmi=np.nan, age=np.nan, meno=None, age_bounds=None):
    """Return True if a sample with these metadata values is kept under `variant`.

    Missing covariates (NaN BMI/age) evaluate to False under 'covfilt' (a sample
    can't be confirmed to meet the criteria), EXCEPT ValRP which is kept as-is.
    """
    if variant in (None, '', 'main'):
        return True
    if variant == 'noMtO':
        return sample_category != MTO_CATEGORY
    if variant == 'covfilt':
        if cohort == 'ValRP':
            return True                      # no covariates available -> unfiltered
        if not is_post(meno):
            return False
        b = _num(bmi)
        if not (BMI_LO <= b <= BMI_HI):      # NaN -> False
            return False
        a = _num(age)
        if not (AGE_LO <= a <= AGE_HI):      # NaN -> False; fixed realistic window
            return False
        return True
    raise ValueError(f'unknown variant: {variant}')


def filter_discovery_index(variant, disc_meta, age_bounds=None):
    """Index of discovery samples to KEEP for training under `variant`."""
    if variant in (None, '', 'main'):
        return disc_meta.index
    keep = disc_meta.apply(
        lambda r: keep_row(variant,
                           sample_category=r.get('Sample category'),
                           pooled_category=r.get('pooled_category'),
                           cohort='Discovery',
                           bmi=r.get('Body mass index'),
                           age=r.get('Patient age'),
                           meno=r.get('Menopausal status'),
                           age_bounds=age_bounds),
        axis=1)
    return disc_meta.index[keep]
