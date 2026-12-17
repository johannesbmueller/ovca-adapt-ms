"""Single-protein comparators: every protein scored on its own, benign vs malignant.

For each protein measured in at least 20 discovery samples, the direction (higher = malignant
or lower = malignant) is fixed on DISCOVERY. Each validation cohort is then scored on the
samples that measured the protein (no imputation), giving a per-cohort and a pooled AUC. A
validation AUC below 0.5 therefore means the discovery direction did not replicate.

Values come from the aligned single-sample matrices -- the same data ADAPT-MS consumes.

Two malignant definitions: withMtO (Malignant incl. metastasis to the ovary, as in the
paper) and noMtO.

Reads   discovery data, validation aligned tables (paper_utils loaders: policy exclusions,
        plasma runs only)
Writes  config.CACHES/singleprotein_validation_auc_{withMtO,noMtO}.tsv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config  # noqa
from utils.paper_utils import load_discovery_data, load_validation_metadata  # noqa

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
BENIGN, MTO = 'Benign adnexal mass', 'Extraovarian malignancy'
WFDC2, MUC16 = 'Q14508', 'Q8WXI7'
MIN_DISC, MIN_VAL, MIN_CLS = 20, 15, 4


def labels(meta, incl_mto):
    """Benign 0 / malignant 1; NaN for everything else (and for MetToOv if excluded)."""
    pooled = meta['pooled_category']
    sc = meta['Sample category'] if 'Sample category' in meta.columns else pooled
    y = pd.Series(np.nan, index=meta.index)
    y[pooled == BENIGN] = 0
    mal = pooled == 'Malignant'
    if not incl_mto:
        mal = mal & (sc != MTO)
    y[mal] = 1
    return y


def auc_dir(y, x, sign):
    ok = x.notna()
    if ok.sum() < MIN_VAL or (y[ok] == 1).sum() < MIN_CLS or (y[ok] == 0).sum() < MIN_CLS:
        return np.nan, int(ok.sum())
    return roc_auc_score(y[ok], sign * x[ok]), int(ok.sum())


def main():
    prot_df, meta_df, gene_dict = load_discovery_data()
    Xd_all = prot_df.apply(pd.to_numeric, errors='coerce')
    valmeta = {}
    for c in COHORTS:
        vp = pd.read_csv(config.ALIGNED_METADATA / f'OvCa_{c}_prot_aligned.txt', sep='\t',
                         index_col=0).apply(pd.to_numeric, errors='coerce')
        valmeta[c] = (vp, load_validation_metadata(c))

    for tag, incl in [('withMtO', True), ('noMtO', False)]:
        yd = labels(meta_df, incl).dropna().astype(int)
        Xd = Xd_all.loc[yd.index]
        val = {}
        for c in COHORTS:
            vp, mc = valmeta[c]
            y = labels(mc, incl).dropna()
            idx = vp.index.intersection(y.index)
            val[c] = (vp.loc[idx], y.loc[idx].astype(int))
        Xv_all = pd.concat([val[c][0] for c in COHORTS])
        yv_all = pd.concat([val[c][1] for c in COHORTS])
        print(f'{tag}: discovery {int(yd.sum())} mal / {int((yd == 0).sum())} ben; validation n={len(yv_all)}',
              flush=True)

        rows = []
        for col in Xd.columns:
            xd = Xd[col]
            ok = xd.notna()
            if ok.sum() < MIN_DISC or yd[ok].nunique() < 2:
                continue
            disc_auc = roc_auc_score(yd[ok], xd[ok])
            sign = 1.0 if disc_auc >= 0.5 else -1.0
            rec = {'Protein': col, 'Gene': gene_dict.get(col, col), 'disc_auc': disc_auc, 'sign': sign}
            if col in Xv_all.columns:
                rec['val_auc_overall'], rec['val_n'] = auc_dir(yv_all, Xv_all[col], sign)
                for c in COHORTS:
                    vp, y = val[c]
                    rec[f'auc_{c}'], rec[f'n_{c}'] = (auc_dir(y, vp[col], sign) if col in vp.columns
                                                      else (np.nan, 0))
            rows.append(rec)
        df = (pd.DataFrame(rows).dropna(subset=['val_auc_overall'])
              .sort_values('val_auc_overall', ascending=False).reset_index(drop=True))
        df['completeness'] = df['val_n'] / len(yv_all)
        df.to_csv(config.CACHES / f'singleprotein_validation_auc_{tag}.tsv', sep='\t', index=False,
                  float_format='%.4f')
        for g, pid in [('WFDC2 (HE4)', WFDC2), ('MUC16 (CA-125)', MUC16)]:
            m = df.index[df['Protein'] == pid]
            if len(m):
                r = df.loc[m[0]]
                print(f'  {g}: rank {m[0] + 1}/{len(df)}, pooled validation AUC {r.val_auc_overall:.3f} '
                      f'(n={int(r.val_n)})', flush=True)


if __name__ == '__main__':
    main()
