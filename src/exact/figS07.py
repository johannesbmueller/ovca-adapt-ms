"""Supplementary Figure S7 at final size: the ADAPT-MS classifier against the feature count.

Single-classifier layout (2026-12-20; the Sequential columns were dropped). Not a replica of
an .ai: the geometry below is the starting point for the curated Illustrator file. The
stand-alone panels (`src/figS07_feature_count.py`) and notebook 06 call `load`, `_metric` and
`_roc` from here, so they draw exactly what the page shows.

  Row 1  A  AUC against top-N: validation cohorts, validation mean, discovery 5-fold CV
            (pooled out-of-fold, band = +/- 1 SD across folds)
         B  the same restricted to epithelial ovarian carcinoma against benign masses
            (same classifier and predictions; Val1-Val4, ValRP has no histology) -- added
            2026-12-22
  Row 2  C  pooled ROC per top-N, discovery 5-fold CV (out-of-fold)
         D  pooled ROC per top-N, five validation cohorts
         E  pooled ROC per top-N, epithelial carcinoma vs benign, Val1-Val4
  Row 3  F-I  sensitivity, specificity, PPV and NPV at threshold 0.5, same curves as A
  Shared legend under row 3.

Data: `config.CACHES/ADAPT_MS_V2_topn{n}_basic_results.pkl` (model_01) and
`config.CACHES/discovery_cv_topn_{summary,predictions}.tsv` (stats_discovery_cv_topn.py).

Writes config.FIGURES_OUT/Supplementary_Figure_S07.{pdf,png}

Run:  OVCA_SET=recal PYTHONIOENCODING=utf-8 python src/exact/figS07.py
"""
import os
import pickle
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter, NullLocator  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from utils import exactfig as xf  # noqa: E402
from utils import nbutils  # noqa: E402

warnings.filterwarnings('ignore')

W, H = 500.0, 500.0
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
TOPN_GRID = [5, 20, 50, 75, 100, 125, 150, 200]
COL = {'Val1': '#0072b2', 'Val2': '#56b4e9', 'Val3': '#009e73', 'Val4': '#e69f00',
       'ValRP': '#cc79a7'}
INK, DISC = '#000000', '#7f7f7f'
EDGE_C = '#231f20'
LINE_LW, LINE_A, MEAN_LW, DISC_LW = 1.1, 0.85, 1.6, 1.4
MARK = 3.0
FS, FS_SMALL, FS_LET = 7.0, 6.0, 9.0
XLIM = (5 / 40 ** 0.05, 200 * 40 ** 0.05)

# spine boxes (x0, y0, x1, y1) in page points, top-left origin
RECT = {'A': (40, 26, 215, 156), 'B': (285, 26, 460, 156),
        'C': (40, 200, 160, 320), 'D': (205, 200, 325, 320), 'E': (370, 200, 490, 320),
        'F': (40, 364, 120, 444), 'G': (158, 364, 238, 444), 'H': (276, 364, 356, 444),
        'I': (394, 364, 474, 444)}
METRIC = {'A': ('AUC', 'AUC'), 'B': ('AUC', 'AUC, epithelial carcinoma vs benign'),
          'F': ('Sens', 'Sensitivity'), 'G': ('Spec', 'Specificity'),
          'H': ('PPV', 'PPV'), 'I': ('NPV', 'NPV')}
EPI_COH = ['Val1', 'Val2', 'Val3', 'Val4']
TREATED = ['Surgery - interval', 'NACT - On chemotherapy', 'Adjuvant chemotherapy',
           'Surveillance - Recurrence', 'Recurrence - on chemotherapy']


def _is_epi_carcinoma(r):
    """Epithelial carcinoma as in the case-mix figure (src/fig05_case_mix.py, strata
    'epi I-II' + 'epi III-IV'): not borderline, metastasis or non-epithelial; treated cases
    count as epithelial there, as they do here."""
    sub = str(r['Sample subcategory'])
    if any(str(r.get(c, '')) == 'Checked' for c in r.index if any(t in c for t in TREATED)):
        return True
    return not (sub.startswith('Borderline') or 'metastasis' in sub or 'non-epithelial' in sub)


def load_epithelial(pooled_by_n):
    """Epithelial-carcinoma-vs-benign AUC per top-N: discovery CV (pooled out-of-fold and
    fold mean/SD) and Val1-Val4 (per cohort, mean, pooled ROC)."""
    import pandas as pd
    from utils.paper_utils import load_discovery_data, load_validation_metadata
    _, meta, _ = load_discovery_data()
    pr = pd.read_csv(config.CACHES / 'discovery_cv_topn_predictions.tsv', sep='\t')
    sub = meta['Sample subcategory'].reindex(pr['sample']).astype(str).values
    keep = (pr.y_mal.values == 0) | (sub == 'Malignant- ovarian epithelial')
    pr = pr[keep]
    disc = {'AUC': [], 'AUC_fold_mean': [], 'AUC_fold_sd': [], 'roc': {}}
    for n in TOPN_GRID:
        g = pr[pr.topn == n]
        disc['AUC'].append(roc_auc_score(g.y_mal, g.p_mal))
        f = [roc_auc_score(h.y_mal, h.p_mal) for _, h in g.groupby('fold')]
        disc['AUC_fold_mean'].append(np.mean(f)); disc['AUC_fold_sd'].append(np.std(f, ddof=1))
        disc['roc'][n] = (g.y_mal.values, g.p_mal.values)
    disc['n_mal'] = int((pr[pr.topn == TOPN_GRID[0]].y_mal == 1).sum())
    disc['n_ben'] = int((pr[pr.topn == TOPN_GRID[0]].y_mal == 0).sum())
    epi_mask = {}
    val = {c: [] for c in EPI_COH + ['Mean']}
    roc = {}
    for n in TOPN_GRID:
        with open(config.CACHES / f'ADAPT_MS_V2_topn{n}_basic_results.pkl', 'rb') as fh:
            r = pickle.load(fh)['all_results']
        ys, ps, per = [], [], []
        for c in EPI_COH:
            d = r[c]
            y = 1 - d['true_label_encoded'].values
            p = 1 - d['probability'].values
            if c not in epi_mask:
                m = load_validation_metadata(c).reindex(d['sample'].values)
                epi_mask[c] = np.array([yy == 0 or _is_epi_carcinoma(row)
                                        for (_, row), yy in zip(m.iterrows(), y)])
            k = epi_mask[c]
            a = roc_auc_score(y[k], p[k])
            val[c].append(a); per.append(a)
            ys.append(y[k]); ps.append(p[k])
        val['Mean'].append(float(np.mean(per)))
        roc[n] = (np.concatenate(ys), np.concatenate(ps))
    n_val = (int(sum((roc[TOPN_GRID[0]][0] == 1))), int(sum((roc[TOPN_GRID[0]][0] == 0))))
    return dict(disc=disc, val=val, roc=roc, n_val=n_val)


def load():
    metrics = {c: {m: [] for m in ('AUC', 'Sens', 'Spec', 'PPV', 'NPV')}
               for c in COHORTS + ['Mean']}
    pooled = {}
    for n in TOPN_GRID:
        with open(config.CACHES / f'ADAPT_MS_V2_topn{n}_basic_results.pkl', 'rb') as fh:
            d = pickle.load(fh)
        per = {m: [] for m in metrics['Mean']}
        for met in d['all_metrics']:
            c = met['Dataset']
            if c not in COHORTS:
                continue
            tp, tn, fp, fn = met['TP'], met['TN'], met['FP'], met['FN']
            vals = {'AUC': met.get('AUC', np.nan),
                    'Sens': tp / (tp + fn) if tp + fn else np.nan,
                    'Spec': tn / (tn + fp) if tn + fp else np.nan,
                    'PPV': tp / (tp + fp) if tp + fp else np.nan,
                    'NPV': tn / (tn + fn) if tn + fn else np.nan}
            for m in per:
                metrics[c][m].append(vals[m])
                per[m].append(vals[m])
        for m in per:
            metrics['Mean'][m].append(float(np.nanmean(per[m])))
        r = d['all_results']
        y = np.concatenate([1 - r[c]['true_label_encoded'].values for c in COHORTS if c in r])
        p = np.concatenate([1 - r[c]['probability'].values for c in COHORTS if c in r])
        pooled[n] = (y, p)
    disc = nbutils.figS7_discovery_cv(config.CACHES, TOPN_GRID)
    disc_roc = nbutils.figS7_discovery_roc(config.CACHES, TOPN_GRID)
    if disc is None or disc_roc is None:
        raise SystemExit('run src/stats_discovery_cv_topn.py first')
    return dict(metrics=metrics, pooled=pooled, disc=disc, disc_roc=disc_roc,
                epi=load_epithelial(pooled))


def _x_axis(ax, sparse=False):
    ax.set_xscale('log')
    ax.set_xlim(*XLIM)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(TOPN_GRID)
    shown = {5, 20, 50, 100, 200} if sparse else set(TOPN_GRID)
    ax.set_xticklabels([str(t) if t in shown else '' for t in TOPN_GRID], fontsize=FS_SMALL,
                       rotation=45, ha='right', rotation_mode='anchor')


def _metric(ax, data, key):
    metric, pretty = METRIC[key]
    M, D = data['metrics'], data['disc']
    cohorts = COHORTS
    if key == 'B':
        E = data['epi']
        M = {c: {'AUC': E['val'][c]} for c in EPI_COH + ['Mean']}
        D = E['disc']
        cohorts = EPI_COH
    for c in cohorts:
        ax.plot(TOPN_GRID, M[c][metric], '-', color=COL[c], lw=LINE_LW, alpha=LINE_A,
                marker='o', markersize=MARK, markerfacecolor=COL[c], markeredgecolor=EDGE_C,
                markeredgewidth=0.25, zorder=3, clip_on=False)
    ax.plot(TOPN_GRID, M['Mean'][metric], '-', color=INK, lw=MEAN_LW, zorder=4, clip_on=False)
    if metric == 'AUC':
        m, sd = np.asarray(D['AUC_fold_mean']), np.asarray(D['AUC_fold_sd'])
        ax.fill_between(TOPN_GRID, m - sd, m + sd, color=DISC, alpha=0.18, lw=0, zorder=1)
    ax.plot(TOPN_GRID, D[metric], '--', color=DISC, lw=DISC_LW, marker='s', markersize=MARK,
            markerfacecolor=DISC, markeredgecolor=EDGE_C, markeredgewidth=0.25, zorder=5,
            clip_on=False)
    _x_axis(ax, sparse=metric != 'AUC')
    ax.set_xlabel('Features per split (top-N)', fontsize=FS)
    ax.set_ylabel(pretty, fontsize=FS)
    if metric == 'AUC':
        lo = np.floor(min(np.nanmin(M[c]['AUC']) for c in cohorts) * 20) / 20
        if key == 'B':
            lo = min(lo, 0.70)      # room for the two notes under the curves
        ax.set_ylim(max(lo, 0.5), 1.0)
        ax.set_yticks(np.round(np.arange(max(lo, 0.5), 1.001, 0.05), 2))
        dv, mv = np.asarray(D['AUC']), np.asarray(M['Mean']['AUC'])
        k = TOPN_GRID.index(config.TOPN_BASIC)
        ax.axvline(config.TOPN_BASIC, color=INK, ls=':', lw=0.7, zorder=2)
        ax.text(config.TOPN_BASIC * 1.04, ax.get_ylim()[1] - 0.004, f'used: {config.TOPN_BASIC}',
                fontsize=FS_SMALL, va='top', ha='left', color=INK)
        if key == 'B':
            ax.text(0.03, 0.03, f'discovery CV: {D["n_mal"]} carcinomas vs {D["n_ben"]} benign\n'
                    f'validation Val1-Val4: {data["epi"]["n_val"][0]} vs {data["epi"]["n_val"][1]}',
                    transform=ax.transAxes, fontsize=FS_SMALL, ha='left', va='bottom', color='#333')
        ax.text(0.03, 0.03 if key == 'A' else 0.16,
                f'at {config.TOPN_BASIC}: discovery CV {dv[k]:.3f} (max {np.nanmax(dv):.3f})\n'
                f'at {config.TOPN_BASIC}: validation mean {mv[k]:.3f} (max {np.nanmax(mv):.3f})',
                transform=ax.transAxes, fontsize=FS_SMALL, ha='left', va='bottom', color='#333')
    else:
        ax.set_ylim(0, 1.02)
        ax.set_yticks(np.round(np.arange(0, 1.01, 0.2), 1))
    ax.grid(True, which='major', color='#b0b0b0', alpha=0.3, lw=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', labelsize=FS_SMALL)


def _roc(ax, pooled, title, ylabel=True):
    cmap = plt.get_cmap('viridis')
    ax.plot([0, 1], [0, 1], '--', color=INK, lw=0.5, alpha=0.4, zorder=1)
    handles = []
    for i, n in enumerate(TOPN_GRID):
        if n not in pooled:
            continue
        y, p = pooled[n]
        ok = np.isfinite(y) & np.isfinite(p)
        fpr, tpr, _ = roc_curve(y[ok], p[ok])
        col = cmap(i / (len(TOPN_GRID) - 1))
        ax.plot(fpr, tpr, lw=1.0, color=col, zorder=2)
        handles.append(Line2D([], [], color=col, lw=1.2,
                              label=f'{n} ({roc_auc_score(y[ok], p[ok]):.3f})'))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    t = np.round(np.arange(0, 1.01, 0.2), 1)
    ax.set_xticks(t)
    ax.set_yticks(t)
    ax.tick_params(labelsize=FS_SMALL)
    if not ylabel:
        ax.set_yticklabels([])
    ax.set_xlabel('False positive rate', fontsize=FS)
    if ylabel:
        ax.set_ylabel('True positive rate', fontsize=FS)
    ax.set_title(title, fontsize=FS, pad=3)
    ax.legend(handles=handles, title='top-N (AUC)', title_fontsize=FS_SMALL, fontsize=FS_SMALL,
              loc='lower right', ncol=2, handlelength=1.0, columnspacing=0.6,
              labelspacing=0.2, borderaxespad=0.1)


def _legend(page):
    hs = [Line2D([], [], color=COL[c], lw=LINE_LW, marker='o', markersize=MARK,
                 markerfacecolor=COL[c], markeredgecolor=EDGE_C, markeredgewidth=0.25, label=c)
          for c in COHORTS]
    hs.append(Line2D([], [], color=INK, lw=MEAN_LW, label='Validation mean'))
    hs.append(Line2D([], [], color=DISC, lw=DISC_LW, ls='--', marker='s', markersize=MARK,
                     markeredgecolor=EDGE_C, markeredgewidth=0.25,
                     label='Discovery 5-fold CV (A, B: band = ±1 SD across folds)'))
    page.fig.legend(handles=hs, loc='center', ncol=7, fontsize=FS, frameon=False,
                    bbox_to_anchor=(0.5, 1 - 488 / H), handlelength=1.6, columnspacing=1.0)


def build(data=None):
    data = data if data is not None else load()
    page = xf.Page(W, H)
    for k in 'ABFGHI':
        _metric(page.axes(*RECT[k]), data, k)
    _roc(page.axes(*RECT['C']), data['disc_roc'],
         f'Discovery 5-fold CV (n={data["disc"]["n"]})')
    _roc(page.axes(*RECT['D']), data['pooled'],
         f"Validation, pooled (n={len(data['pooled'][TOPN_GRID[0]][0])})", ylabel=False)
    E = data['epi']
    _roc(page.axes(*RECT['E']), E['roc'],
         f'Validation, epithelial vs benign (n={sum(E["n_val"])})', ylabel=False)
    for k, (x0, y0, _, _) in RECT.items():
        dx = 34 if k in 'ABFGHI' else (32 if k == 'C' else 8)
        page.letter(x0 - dx, y0 - 8, k)
    _legend(page)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S07')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
