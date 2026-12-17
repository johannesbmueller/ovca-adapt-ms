"""Run ADAPT-MS across the feature-count grid, both configurations.

Sweeps topn = 5..200 for the Basic and Sequential ("oracle") modes. Each (topn, mode) task
is independent -- its own relaxed feature list, training set and output pickle -- so they
run concurrently in a multiprocessing Pool. Resume-aware: a task whose pickle already
exists is skipped and only re-aggregated.

The two grid winners are the paper's headline caches and are copied to fixed names:
topn=config.TOPN_SEQUENTIAL oracle -> ADAPT_MS_EN_Sequential_results.pkl,
topn=config.TOPN_BASIC basic -> ..._Basic_...

Reads
  discovery + validation aligned tables (paper_utils loaders)

Writes
  config.CACHES/ADAPT_MS_V2_topn{n}_{mode}_results.pkl
  config.CACHES/topn_grid_{summary,mean_auc,{mode}_per_cohort}.tsv
"""
import os
import sys
import time
import pickle
import warnings
from pathlib import Path
from multiprocessing import Pool, set_start_method
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

CATEGORY1 = 'Malignant'
CATEGORY2 = 'Benign adnexal mass'
BETWEEN = 'pooled_category'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
TOPN_GRID = [5, 20, 50, 75, 100, 125, 150, 200]
MODES = ['basic', 'oracle']

OUT_DIR = Path(str(config.CACHES))
RES_DIR = OUT_DIR
RES_DIR.mkdir(parents=True, exist_ok=True)

# How many concurrent workers. 8 is conservative on a 16-physical-core box,
# leaves headroom for IO, scikit-learn internal threading, etc.
N_WORKERS = 8


def _load_val_samples(cohort: str) -> list:
    """Load per-sample DIA-NN .pg_matrix.tsv files for a cohort."""
    from utils.paper_utils import load_validation_metadata, get_validation_dir
    m = load_validation_metadata(cohort)
    raw_dir = get_validation_dir(cohort)
    samples = []
    for fname in os.listdir(raw_dir):
        if not fname.endswith('mzML.pg_matrix.tsv'):
            continue
        fpath = os.path.join(raw_dir, fname)
        try:
            d = pd.read_csv(fpath, sep='\t')
        except Exception:
            continue
        if len(d) < 100:
            continue
        d = d.iloc[:, np.r_[0, 5]]
        d.columns = ['Protein.Group', d.columns[1].split('/')[-1]]
        d = d.set_index('Protein.Group')
        d = np.log10(d)
        d = d.T
        sample_name = d.index[0]
        if '.mzML' in sample_name:
            sample_name = sample_name.replace('.mzML', '')
        if sample_name not in m.index:
            continue
        true_label = m.loc[sample_name][BETWEEN]
        if true_label in [CATEGORY1, CATEGORY2]:
            samples.append({'name': sample_name, 'data': d, 'label': true_label})
    return samples


def _run_one(args):
    """Run a single (topn, mode) combination. Returns dict summary."""
    topn, mode, wid = args
    # Limit sklearn/numpy internal threading so workers don't oversubscribe
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['OPENBLAS_NUM_THREADS'] = '2'
    os.environ['MKL_NUM_THREADS'] = '2'

    from utils.paper_utils import load_discovery_data
    from utils.SequentialOvCaClassifierV2 import SequentialOvCaClassifierV2

    out_pkl = OUT_DIR / f'ADAPT_MS_V2_topn{topn}_{mode}_results.pkl'
    if out_pkl.exists():
        return {'topn': topn, 'mode': mode, 'status': 'cached', 'elapsed': 0.0}

    t0 = time.time()
    prot_df, meta_df, _ = load_discovery_data()

    clf = SequentialOvCaClassifierV2(
        prot_df=prot_df, cat_df=meta_df, between=BETWEEN,
        mode=mode, penalty='elasticnet', C=1.0, l1_ratio=0.9,
        update_features_every=10, min_features_for_fit=5,
        knn_neighbors=5, random_state=42,
    )
    clf.prepare_discovery_data(CATEGORY1, CATEGORY2)
    clf.select_features(n_runs=10, topn_features=topn)

    all_results, all_metrics, all_rocs = {}, [], {}
    for cohort in COHORTS:
        samples = _load_val_samples(cohort)
        results = clf.classify_validation_set(
            samples, dataset_name=cohort,
            n_runs=10, topn_features=topn, progress=False)
        metrics, roc = clf.calculate_metrics(results, dataset_name=cohort)
        all_results[cohort] = results
        all_metrics.append(metrics)
        all_rocs[cohort] = roc

    with open(out_pkl, 'wb') as fh:
        pickle.dump({'all_results': all_results, 'all_metrics': all_metrics,
                     'all_rocs': all_rocs, 'topn': topn, 'mode': mode}, fh)

    elapsed = time.time() - t0
    aucs = [m.get('AUC', np.nan) for m in all_metrics]
    mean_auc = float(np.nanmean(aucs)) if aucs else np.nan

    # Print to stdout so monitor sees it (each worker writes; lines may interleave but the line tag identifies the task)
    per = ' '.join(f'{m["Dataset"]}={m.get("AUC", float("nan")):.3f}' for m in all_metrics)
    print(f'[done topn={topn:>3} mode={mode:6s}] '
          f'mean AUC={mean_auc:.4f} | {per} | {elapsed:.0f}s | wid={wid}',
          flush=True)
    return {'topn': topn, 'mode': mode, 'status': 'done', 'elapsed': elapsed,
            'mean_auc': mean_auc, 'aucs': aucs}


def _aggregate_summary():
    """Reload all pkls, write summary TSVs."""
    rows = []
    for topn in TOPN_GRID:
        for mode in MODES:
            pkl_path = OUT_DIR / f'ADAPT_MS_V2_topn{topn}_{mode}_results.pkl'
            if not pkl_path.exists():
                continue
            with open(pkl_path, 'rb') as fh:
                d = pickle.load(fh)
            for m in d['all_metrics']:
                cohort = m['Dataset']
                results = d['all_results'].get(cohort)
                n_classified = int(results['status'].eq('ok').sum()) if results is not None else 0
                n_total = len(results) if results is not None else 0
                rows.append({
                    'topn': topn, 'mode': mode, 'cohort': cohort,
                    'n': int(m.get('N', 0)),
                    'n_skipped': n_total - n_classified,
                    'auc': float(m.get('AUC', np.nan)),
                    'sens': float(m.get('Sens', np.nan)),
                    'spec': float(m.get('Spec', np.nan)),
                    'n_features_used_median':
                        float(results.loc[results['status'] == 'ok', 'n_features_used'].median())
                        if (results is not None and (results['status'] == 'ok').any()) else np.nan,
                })
    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / 'topn_grid_summary.tsv', sep='\t', index=False, float_format='%.4f')

    if len(df):
        pivot = df.groupby(['topn', 'mode'])['auc'].mean().unstack('mode').round(4)
        pivot.to_csv(RES_DIR / 'topn_grid_mean_auc.tsv', sep='\t', float_format='%.4f')
        print('\n--- Mean AUC across cohorts per (topn, mode) ---')
        print(pivot.to_string())

        for mode in MODES:
            sub = df[df['mode'] == mode]
            if not len(sub):
                continue
            p = sub.pivot(index='topn', columns='cohort', values='auc').round(4)
            p.to_csv(RES_DIR / f'topn_grid_{mode}_per_cohort.tsv', sep='\t', float_format='%.4f')
            print(f'\n--- AUC per cohort × topn ({mode}) ---')
            print(p.to_string())
    return df


if __name__ == '__main__':
    set_start_method('spawn', force=True)  # safer on Windows + sklearn

    tasks = [(topn, mode, i) for i, (topn, mode) in enumerate(
        [(t, m) for t in TOPN_GRID for m in MODES])]
    # Filter out already-done (so we don't even spawn for cached ones)
    pending = [t for t in tasks
               if not (OUT_DIR / f'ADAPT_MS_V2_topn{t[0]}_{t[1]}_results.pkl').exists()]
    cached_count = len(tasks) - len(pending)
    print(f'Tasks: total={len(tasks)} cached={cached_count} pending={len(pending)} '
          f'workers={N_WORKERS}')

    if pending:
        t_start = time.time()
        with Pool(N_WORKERS) as pool:
            for r in pool.imap_unordered(_run_one, pending):
                # already printed inside _run_one
                pass
        print(f'\nAll workers done in {(time.time() - t_start) / 60:.1f} min')

    print('\nAggregating summary...')
    df = _aggregate_summary()
    import shutil
    for (n, mode), name in {(config.TOPN_SEQUENTIAL, 'oracle'): 'Sequential', (config.TOPN_BASIC, 'basic'): 'Basic'}.items():
        src = OUT_DIR / f'ADAPT_MS_V2_topn{n}_{mode}_results.pkl'
        if src.exists():
            shutil.copyfile(src, OUT_DIR / f'ADAPT_MS_EN_{name}_results.pkl')
            print(f'  {src.name} -> ADAPT_MS_EN_{name}_results.pkl')
    print('\nDONE.')
