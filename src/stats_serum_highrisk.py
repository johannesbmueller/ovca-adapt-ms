"""Serum runs and high-risk women, scored with the discovery-trained model.

Two questions outside the main (plasma, benign vs malignant) analysis:

  1. Serum. Some validation runs were measured from serum instead of plasma. They are kept
     out of the main analysis and scored here: does the plasma-trained classifier still
     separate benign from malignant in serum, and are serum scores shifted? Patients with a
     plasma AND a serum run give a paired comparison.
  2. High-risk women (known mutation, risk-reducing surgery, surveillance; no cancer). In the
     triage setting the relevant error is a woman without cancer being called malignant. Are
     high-risk women called malignant more often than healthy controls?

Every sample is scored by the same STATIC model (trained once on the full discovery binary
set, no sequential growth), so all groups -- benign, malignant, healthy, high-risk, plasma,
serum -- are compared like for like. Two feature counts: Basic (config.TOPN_BASIC) and
the Sequential feature count (config.TOPN_SEQUENTIAL, static).

Reads   discovery data, validation aligned metadata (include_serum=True), per-run matrices
Writes  config.CACHES/serum_highrisk_scores.tsv, serum_highrisk_summary.tsv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config  # noqa
from utils.paper_utils import (load_discovery_data, load_validation_metadata, get_validation_dir,  # noqa
                               is_serum_run, delong_auc_var)
from utils.SequentialOvCaClassifierV2 import SequentialOvCaClassifierV2  # noqa

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4']
GROUPS = ['Benign adnexal mass', 'Malignant', 'Healthy control', 'High-risk']
MODELS = {'Basic': config.TOPN_BASIC, 'Sequential (static)': config.TOPN_SEQUENTIAL}


def load_runs(cohort, meta):
    out = {}
    d = get_validation_dir(cohort)
    for f in os.listdir(d):
        if not f.endswith('mzML.pg_matrix.tsv'):
            continue
        t = pd.read_csv(os.path.join(d, f), sep='\t')
        if len(t) < 100:
            continue
        t = t.iloc[:, np.r_[0, 5]]
        name = t.columns[1].split('/')[-1].split('\\')[-1].replace('.mzML', '')
        if name in meta.index:
            out[name] = np.log10(t.set_index('Protein.Group').iloc[:, 0]).replace([np.inf, -np.inf], np.nan)
    return out


def main():
    prot, meta, _ = load_discovery_data()
    rows, info = {}, []
    for c in COHORTS:
        m = load_validation_metadata(c, include_serum=True)
        m = m[m.pooled_category.isin(GROUPS)]
        serum = is_serum_run(m)
        for name, s in load_runs(c, m).items():
            rows[name] = s
            info.append({'sample': name, 'cohort': c, 'group': m.loc[name, 'pooled_category'],
                         'analyte': 'Serum' if serum[name] else 'Plasma',
                         'record': m.loc[name, 'Record ID ']})
    # discovery healthy + high-risk (never in training)
    for name in meta.index[meta.pooled_category.isin(['Healthy control', 'High-risk'])]:
        rows[name] = pd.to_numeric(prot.loc[name], errors='coerce')
        info.append({'sample': name, 'cohort': 'Discovery', 'group': meta.loc[name, 'pooled_category'],
                     'analyte': 'Plasma', 'record': meta.loc[name, 'Record ID ']})
    info = pd.DataFrame(info).set_index('sample')
    print(info.groupby(['cohort', 'analyte', 'group']).size().unstack().fillna(0).astype(int).to_string(), flush=True)

    out = []
    for lab, topn in MODELS.items():
        clf = SequentialOvCaClassifierV2(prot_df=prot, cat_df=meta, between='pooled_category', mode='basic',
                                         penalty='elasticnet', C=1.0, l1_ratio=0.9, update_features_every=10,
                                         min_features_for_fit=5, knn_neighbors=5, random_state=42)
        clf.prepare_discovery_data('Malignant', 'Benign adnexal mass')
        clf.select_features(n_runs=10, topn_features=topn)
        for i, (name, s) in enumerate(rows.items()):
            p, av, st = clf._predict_one(s)
            out.append({'sample': name, 'model': lab, 'p_mal': 1 - p if st == 'ok' else np.nan,
                        'n_features': len(av)})
            if i % 200 == 0:
                print(lab, i, len(rows), flush=True)
    sc = pd.DataFrame(out).join(info, on='sample')
    sc.to_csv(config.CACHES / 'serum_highrisk_scores.tsv', sep='\t', index=False)
    summarise(sc)


def summarise(sc):
    from scipy.stats import mannwhitneyu, fisher_exact, wilcoxon
    from statsmodels.stats.contingency_tables import StratifiedTable
    res = []
    for model, g in sc.groupby('model'):
        g = g.dropna(subset=['p_mal'])
        # --- 1. serum: AUC benign vs malignant per analyte (Val3/Val4, where serum exists)
        for an in ('Plasma', 'Serum'):
            h = g[(g.analyte == an) & g.cohort.isin(['Val3', 'Val4']) & g.group.isin(GROUPS[:2])]
            if h.group.nunique() == 2:
                y = (h.group == 'Malignant').astype(int).values
                auc, var = delong_auc_var(y, h.p_mal.values)
                res.append({'model': model, 'analysis': f'AUC benign vs malignant, {an} (Val3+Val4)',
                            'n': len(h), 'value': auc, 'ci_lo': auc - 1.96 * np.sqrt(var),
                            'ci_hi': auc + 1.96 * np.sqrt(var)})
            for grp in GROUPS[:2]:
                x = g[(g.analyte == an) & g.cohort.isin(['Val3', 'Val4']) & (g.group == grp)]
                res.append({'model': model, 'analysis': f'median P(mal) {grp}, {an} (Val3+Val4)',
                            'n': len(x), 'value': x.p_mal.median()})
        # paired plasma/serum runs of the same patient
        pr = g[g.cohort.isin(['Val3', 'Val4'])].pivot_table(index='record', columns='analyte', values='p_mal',
                                                             aggfunc='mean').dropna()
        if len(pr) >= 5:
            res.append({'model': model, 'analysis': 'paired serum - plasma P(mal), median difference',
                        'n': len(pr), 'value': (pr.Serum - pr.Plasma).median(),
                        'p': wilcoxon(pr.Serum, pr.Plasma).pvalue,
                        'note': f'Spearman r = {pr.Serum.corr(pr.Plasma, method="spearman"):.2f}'})
        # --- 2. high-risk vs healthy (plasma, non-cancer women): called malignant at 0.5
        h = g[(g.analyte == 'Plasma') & g.group.isin(['Healthy control', 'High-risk'])]
        for grp in ('Healthy control', 'High-risk', 'Benign adnexal mass'):
            x = g[(g.analyte == 'Plasma') & (g.group == grp) & (g.cohort != 'Discovery')]
            res.append({'model': model, 'analysis': f'called malignant (P>=0.5), {grp}, validation plasma',
                        'n': len(x), 'value': (x.p_mal >= 0.5).mean()})
        tabs = []
        for c, gc in h.groupby('cohort'):
            t = pd.crosstab(gc.group == 'High-risk', gc.p_mal >= 0.5).reindex(index=[True, False], columns=[True, False],
                                                                            fill_value=0)
            if (t.sum(1) > 0).all():
                tabs.append(t.values + 0.5 * (t.values == 0).any())
        if tabs:
            st = StratifiedTable(tabs)
            res.append({'model': model, 'analysis': 'high-risk vs healthy, odds of being called malignant (MH, by cohort)',
                        'n': len(h), 'value': st.oddsratio_pooled, 'ci_lo': st.oddsratio_pooled_confint()[0],
                        'ci_hi': st.oddsratio_pooled_confint()[1], 'p': st.test_null_odds().pvalue})
        res.append({'model': model, 'analysis': 'high-risk vs healthy, P(mal) Mann-Whitney (all cohorts)',
                    'n': len(h), 'value': h[h.group == 'High-risk'].p_mal.median() - h[h.group == 'Healthy control'].p_mal.median(),
                    'p': mannwhitneyu(h[h.group == 'High-risk'].p_mal, h[h.group == 'Healthy control'].p_mal).pvalue,
                    'note': 'value = median difference'})
    r = pd.DataFrame(res)
    r.to_csv(config.CACHES / 'serum_highrisk_summary.tsv', sep='\t', index=False)
    pd.set_option('display.width', 250)
    print(r.round(3).to_string(index=False))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'summary':
        summarise(pd.read_csv(config.CACHES / 'serum_highrisk_scores.tsv', sep='\t'))
    else:
        main()
