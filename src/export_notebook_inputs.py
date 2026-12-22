"""Export the committed notebook inputs from the git-ignored prediction caches.

The notebooks used to read `results/caches/*.pkl` directly. Those caches are git-ignored
(they carry per-sample rows keyed by the raw MS filename, which encodes acquisition date,
plate and well), so a fresh clone could not run notebooks 04, 05 or 06 at all.

This script writes everything those notebooks need to `results/predictions/`, which IS
committed:

  * per-sample tables are **de-identified** — the raw filename is replaced by an opaque
    `<cohort>_<12 hex>` id, and no clinical covariate is carried over. The id is a
    deterministic hash of the raw name, so the same sample keeps the same id in every
    exported table and the Figure-3 joins still work.
  * protein-level and aggregate tables are copied as they are; they contain no
    patient-level information.

Run after regenerating any classifier cache:

    python src/export_notebook_inputs.py

Reads
  config.CACHES/*.pkl and the aggregate tables listed below

Writes
  config.RESULTS/predictions/  (per-sample de-identified tables, copied aggregates,
  MANIFEST.json)
"""
import hashlib
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
CACHES = Path(str(config.CACHES))
OUT = Path(str(config.PREDICTIONS))
OUT.mkdir(parents=True, exist_ok=True)

# Methods to export, and the cache each comes from. Only the two that appear in the
# manuscript are required; the rest are exported when their cache happens to exist.
METHODS = [
    ('Sequential', 'ADAPT_MS_EN_Sequential_results.pkl', True),
    ('Basic', 'ADAPT_MS_EN_Basic_results.pkl', True),
    ('Sequential_predicted', 'ADAPT_MS_EN_Sequential_predicted_results.pkl', False),
    ('Sequential_clinical', 'ADAPT_MS_EN_Sequential_clinical_results.pkl', False),
    ('Recalibrated', 'ADAPT_MS_EN_Recalibrated_results.pkl', False),   # site recalibration (OVCA_SET=recal)
]

TOPN_GRID = [5, 20, 50, 75, 100, 125, 150, 200]
MODES = ['basic', 'oracle']


def opaque_id(cohort, raw_name):
    """Stable, non-reversible id for one sample.

    sha1 of the raw run name, truncated. Deterministic, so every exported table refers to
    a given sample by the same id and the comparator joins in Figure 3 still line up; but
    the acquisition date, plate and well embedded in the filename do not travel with it.
    """
    h = hashlib.sha1(str(raw_name).encode('utf-8')).hexdigest()[:12]
    return f'{cohort}_{h}'


def export_adaptms():
    """Per-sample ADAPT-MS predictions, one row per (method, cohort, sample)."""
    rows, id_map = [], {}
    for method, fname, required in METHODS:
        p = CACHES / fname
        if not p.exists():
            if required:
                print(f'  MISSING required cache {fname} - run notebook 03 first')
            continue
        with open(p, 'rb') as fh:
            results = pickle.load(fh)['all_results']
        for cohort in COHORTS:
            if cohort not in results:
                continue
            r = results[cohort]
            for raw, enc, prob in zip(r['sample'].values,
                                      r['true_label_encoded'].values,
                                      r['probability'].values):
                sid = id_map.setdefault((cohort, raw), opaque_id(cohort, raw))
                # caches store 0 = malignant and P(benign); the paper convention is
                # 1 = malignant and P(malignant)
                rows.append({'sample_id': sid, 'cohort': cohort, 'method': method,
                             'y_mal': int(1 - int(enc)),
                             'p_mal': float(1.0 - float(prob))})
    df = pd.DataFrame(rows)
    out = OUT / 'adaptms_predictions.tsv'
    df.to_csv(out, sep='\t', index=False, float_format='%.6f')
    print(f'  {out.name}: {len(df)} rows, methods {sorted(df["method"].unique())}')
    return id_map


def export_orads(id_map):
    """Proteomics-only and proteomics+O-RADS predictions from the Figure-3 O-RADS run."""
    frames = []
    for cohort in COHORTS:
        p = CACHES / f'paper_orads_v2_{cohort}_predictions.tsv'
        if not p.exists():
            print(f'  {p.name} missing - cohort skipped')
            continue
        d = pd.read_csv(p, sep='\t')
        d['cohort'] = cohort
        frames.append(d)
    if not frames:
        return
    v2 = pd.concat(frames, ignore_index=True)
    keep = ['sample_id', 'cohort', 'y_mal', 'had_orads', 'status',
            'p_mal_prot_only', 'p_mal_prot_plus_orads']
    v2['y_mal'] = (v2['true_label'] == 0).astype(int)   # this file: malignant = 0
    # sample_id holds the raw run name in the cache; swap it for the opaque id
    v2['sample_id'] = [id_map.get((c, s), opaque_id(c, s))
                       for c, s in zip(v2['cohort'], v2['sample_id'])]
    out = OUT / 'orads_predictions.tsv'
    v2[[c for c in keep if c in v2.columns]].to_csv(out, sep='\t', index=False,
                                                    float_format='%.6f')
    print(f'  {out.name}: {len(v2)} rows, {int(v2["had_orads"].sum())} with an O-RADS score')


def export_proxy_roma(id_map):
    p = CACHES / 'proxy_roma_predictions.tsv'
    if not p.exists():
        print('  proxy_roma_predictions.tsv missing')
        return
    d = pd.read_csv(p, sep='\t')
    d['y_mal'] = (d['true_label'] == 1).astype(int)     # this file: malignant = 1
    if 'sample_id' in d.columns and 'cohort' in d.columns:
        d['sample_id'] = [id_map.get((c, s), opaque_id(c, s))
                          for c, s in zip(d['cohort'], d['sample_id'])]
    out = OUT / 'proxy_roma_predictions.tsv'
    d[[c for c in ('sample_id', 'cohort', 'y_mal', 'p_mal') if c in d.columns]].to_csv(
        out, sep='\t', index=False, float_format='%.6f')
    print(f'  {out.name}: {len(d)} rows')


def export_topn_pooled_roc():
    """Pooled-validation scores per feature count, for the pooled-ROC-by-feature-count panels.

    Those panels otherwise open all sixteen topn pickles. Only the pooled label/score
    pairs are needed, and they carry no identifier at all.
    """
    rows = []
    for mode in MODES:
        for n in TOPN_GRID:
            p = CACHES / f'ADAPT_MS_V2_topn{n}_{mode}_results.pkl'
            if not p.exists():
                continue
            with open(p, 'rb') as fh:
                results = pickle.load(fh)['all_results']
            for cohort in COHORTS:
                if cohort not in results:
                    continue
                r = results[cohort]
                for enc, prob in zip(r['true_label_encoded'].values,
                                     r['probability'].values):
                    rows.append({'mode': mode, 'topn': n, 'cohort': cohort,
                                 'y_mal': int(1 - int(enc)),
                                 'p_mal': float(1.0 - float(prob))})
    if not rows:
        print('  no topn pickles found - the pooled-ROC panels will fall back to the caches')
        return
    df = pd.DataFrame(rows)
    out = OUT / 'topn_pooled_scores.tsv'
    df.to_csv(out, sep='\t', index=False, float_format='%.6f')
    print(f'  {out.name}: {len(df)} rows over {df["topn"].nunique()} feature counts')


COPY_AS_IS = [
    ('topn_grid_metrics.tsv', 'per-cohort metrics per feature count (aggregate)'),
    ('figureS7_subgroup_aucs.tsv', 'subgroup AUCs (aggregate)'),
    ('figure4e_feature_usage.tsv', 'per-protein feature usage'),
    ('figure4e_summary.json', 'feature-usage summary'),
    ('figure3_confounding.tsv', 'per-protein confounding table'),
    ('figure3_coexp_module_go.json', 'module enrichment terms'),
]


def copy_aggregates():
    for name, what in COPY_AS_IS:
        src = CACHES / name
        if not src.exists():
            print(f'  {name} missing - skipped')
            continue
        shutil.copy2(src, OUT / name)
        print(f'  {name}: copied ({what})')


def main():
    print(f'exporting notebook inputs -> {OUT}')
    print('\nper-sample tables (de-identified):')
    id_map = export_adaptms()
    export_orads(id_map)
    export_proxy_roma(id_map)
    export_topn_pooled_roc()
    print('\naggregate / protein-level tables (copied):')
    copy_aggregates()

    # a manifest so a reader knows what each file is and how it was de-identified
    manifest = {
        'generated_by': 'src/export_notebook_inputs.py',
        'purpose': ('committed inputs for notebooks 04-06, so the repository can be run '
                    'without the git-ignored results/caches/ pickles'),
        'deidentification': ('per-sample tables replace the raw MS run name with '
                            'sha1(raw_name)[:12] prefixed by cohort; no clinical '
                            'covariate is exported. The mapping is not reversible from '
                            'this repository.'),
        'convention': '1 = malignant, p_mal = P(malignant)',
        'files': sorted(p.name for p in OUT.iterdir() if p.name != 'MANIFEST.json'),
    }
    (OUT / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'\nwrote MANIFEST.json; {len(manifest["files"])} files in {OUT}')


if __name__ == '__main__':
    main()
