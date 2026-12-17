"""Figure 5 -- case mix explains the between-cohort differences in discrimination.

  A  malignant case mix per internal validation cohort (share of histological strata)
  B  benign case mix per internal validation cohort
  C  discrimination per stratum: each malignant stratum against all benign masses, and each
     benign stratum against all malignant masses; only pairs from the SAME cohort enter, so
     between-cohort score offsets never contribute (95% CI: 2000 bootstraps within cohort
     and class)
  D  predicted probability of malignancy (ADAPT-MS Basic) by stratum, Val1-Val4 pooled
  E  per-cohort AUC for all cases vs epithelial ovarian cancer against all benign masses,
     with DerSimonian-Laird random-effects summary and I2
  F  observed AUC vs AUC standardised to the pooled Val1-Val4 case mix (each cohort's own
     stratum-pair AUCs; pairs missing in a cohort are borrowed from the other cohorts)

ValRP has no histological subcategories and cannot be stratified; it is not shown.
(Calibration panels were tried here as G-H on 2026-12-17 and returned to Supplementary Figure
S12 when the sequential recalibration was demoted to the supplement.)

Strata
  malignant  epithelial FIGO I-II | epithelial FIGO III-IV | metastasis to the ovary |
             borderline | non-epithelial   (2 treated and 1 stage-unknown epithelial case
             are counted as III-IV)
  benign     imaging only (no surgery) | endometriosis | non-epithelial | epithelial |
             extraovarian / other

Classifier: ADAPT-MS Basic (config.CACHES/ADAPT_MS_EN_Basic_results.pkl), the headline model.
Writes  config.PANELS/Figure5/{A..F}_*.{svg,pdf,png}
        config.FIGURES_OUT/Figure5.{pdf,png}
        config.CACHES/figure5_casemix_{strata,stratum_auc,heterogeneity,standardised}.tsv
"""
import os
import pickle
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from utils.paper_utils import (set_lancet_style, save_panel, load_validation_metadata,  # noqa: E402
                               delong_auc_var, random_effects_auc, COHORT_COLORS,
                               POOLED_COLORS)

warnings.filterwarnings('ignore')
set_lancet_style()
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 8,
                     'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})

FIG = 'Figure5'
COH = ['Val1', 'Val2', 'Val3', 'Val4']
TREATED = ['Surgery - interval', 'NACT - On chemotherapy', 'Adjuvant chemotherapy',
           'Surveillance - Recurrence', 'Recurrence - on chemotherapy']
MAL = ['epi I-II', 'epi III-IV', 'metastasis', 'borderline', 'non-epithelial']
BEN = ['imaging only', 'endometriosis', 'non-epithelial', 'epithelial', 'extraovarian/other']
MAL_LAB = {'epi I-II': 'Epithelial, FIGO I-II', 'epi III-IV': 'Epithelial, FIGO III-IV',
           'metastasis': 'Metastasis to ovary', 'borderline': 'Borderline',
           'non-epithelial': 'Non-epithelial'}
BEN_LAB = {'imaging only': 'Imaging only (no surgery)', 'endometriosis': 'Endometriosis',
           'non-epithelial': 'Non-epithelial', 'epithelial': 'Epithelial',
           'extraovarian/other': 'Extraovarian / other'}
MAL_COL = {'epi I-II': '#F4A582', 'epi III-IV': '#D55E00', 'metastasis': '#CC79A7',
           'borderline': '#7F7F7F', 'non-epithelial': '#C8C8C8'}
BEN_COL = {'imaging only': '#B8E0D2', 'endometriosis': '#66C2A4', 'non-epithelial': '#009E73',
           'epithelial': '#00664F', 'extraovarian/other': '#7F7F7F'}
EPI = ['epi I-II', 'epi III-IV']
B = 2000


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def mal_stratum(r):
    sub = str(r['Sample subcategory'])
    if any(str(r.get(c, '')) == 'Checked' for c in r.index if any(t in c for t in TREATED)):
        return 'epi III-IV'
    if sub.startswith('Borderline'):
        return 'borderline'
    if 'metastasis' in sub:
        return 'metastasis'
    if 'non-epithelial' in sub:
        return 'non-epithelial'
    st = str(r['Ovarian Cancer Stage'])
    if st.startswith('FIGO III') or st.startswith('FIGO IV'):
        return 'epi III-IV'
    if st.startswith('FIGO I'):
        return 'epi I-II'
    return 'epi III-IV'


def ben_stratum(r):
    sub = str(r['Sample subcategory'])
    if sub.startswith('No Pathology'):
        return 'imaging only'
    if 'endometrio' in sub:
        return 'endometriosis'
    if 'non-epithelial' in sub:
        return 'non-epithelial'
    if 'epithelial' in sub:
        return 'epithelial'
    return 'extraovarian/other'


def load():
    with open(config.CACHES / 'ADAPT_MS_EN_Basic_results.pkl', 'rb') as fh:
        R = pickle.load(fh)['all_results']
    rows = []
    for c in COH:
        d = R[c]
        p = pd.DataFrame({'sample': d['sample'].values, 'cohort': c,
                          'y': 1 - d['true_label_encoded'].values,
                          's': 1 - d['probability'].values})
        m = load_validation_metadata(c).reindex(p['sample'])
        p['stratum'] = [mal_stratum(r) if y == 1 else ben_stratum(r)
                        for (_, r), y in zip(m.iterrows(), p['y'])]
        rows.append(p)
    return pd.concat(rows, ignore_index=True)


D = load()


def pair_table(V):
    out = []
    for c, g in V.groupby('cohort'):
        M, Bn = g[g.y == 1], g[g.y == 0]
        for i, gi in M.groupby('stratum'):
            for j, gj in Bn.groupby('stratum'):
                a, b = gi.s.values[:, None], gj.s.values[None, :]
                out.append(dict(cohort=c, mal=i, ben=j,
                                wins=((a > b) + .5 * (a == b)).sum(), n=a.size * b.size))
    return pd.DataFrame(out)


def stratum_auc(V):
    P = pair_table(V)
    gm = P.groupby('mal')[['wins', 'n']].sum()
    gb = P.groupby('ben')[['wins', 'n']].sum()
    return (gm.wins / gm.n), (gb.wins / gb.n)


# stratum AUC + within-cohort/class bootstrap
am, ab = stratum_auc(D)
rng = np.random.RandomState(42)
bm, bb = [], []
idx = {(c, y): np.where((D.cohort == c) & (D.y == y))[0] for c in COH for y in (0, 1)}
for _ in range(B):
    take = np.concatenate([rng.choice(v, len(v)) for v in idx.values()])
    x, z = stratum_auc(D.iloc[take])
    bm.append(x); bb.append(z)
bm, bb = pd.DataFrame(bm), pd.DataFrame(bb)
SA = pd.concat([
    pd.DataFrame({'class': 'malignant', 'stratum': MAL, 'auc': am.reindex(MAL).values,
                  'lo': bm[MAL].quantile(.025).values, 'hi': bm[MAL].quantile(.975).values,
                  'n': [int(((D.y == 1) & (D.stratum == s)).sum()) for s in MAL]}),
    pd.DataFrame({'class': 'benign', 'stratum': BEN, 'auc': ab.reindex(BEN).values,
                  'lo': bb[BEN].quantile(.025).values, 'hi': bb[BEN].quantile(.975).values,
                  'n': [int(((D.y == 0) & (D.stratum == s)).sum()) for s in BEN]})])

# heterogeneity: all vs epithelial cancer vs benign
HET = {}
for name, keep in (('all', None), ('epithelial', EPI)):
    per = {}
    for c in COH:
        g = D[D.cohort == c]
        if keep is not None:
            g = g[(g.y == 0) | g.stratum.isin(keep)]
        a, v = delong_auc_var(g.y, g.s)
        lo, hi = a - 1.96 * np.sqrt(v), min(1.0, a + 1.96 * np.sqrt(v))
        per[c] = dict(auc=a, var=v, lo=lo, hi=hi, n_mal=int(g.y.sum()), n_ben=int((g.y == 0).sum()))
    re = random_effects_auc([per[c]['auc'] for c in COH], [per[c]['var'] for c in COH])
    HET[name] = (per, re)

# standardisation to the pooled case mix
P = pair_table(D)
pool_w = D[D.y == 1].stratum.value_counts(normalize=True)
pool_v = D[D.y == 0].stratum.value_counts(normalize=True)


def auc_tab(sub):
    g = sub.groupby(['mal', 'ben'])[['wins', 'n']].sum()
    return g.wins / g.n


allp = auc_tab(P)
STD = []
for c in COH:
    own, oth = auc_tab(P[P.cohort == c]), auc_tab(P[P.cohort != c])

    def get(i, j):
        for t in (own, oth, allp):
            if (i, j) in t.index:
                return t[(i, j)]
        return np.nan
    std = sum(pool_w[i] * pool_v[j] * get(i, j) for i in pool_w.index for j in pool_v.index)
    g = D[D.cohort == c]
    STD.append(dict(cohort=c, observed=roc_auc_score(g.y, g.s), standardised=std))
STD = pd.DataFrame(STD)

counts = D.groupby(['cohort', 'y', 'stratum']).size().unstack('cohort').fillna(0).astype(int)
counts.to_csv(config.CACHES / 'figure5_casemix_strata.tsv', sep='\t')
SA.to_csv(config.CACHES / 'figure5_casemix_stratum_auc.tsv', sep='\t', index=False,
          float_format='%.4f')
pd.DataFrame([dict(subset=k, cohort=c, **v) for k, (per, _) in HET.items() for c, v in per.items()] +
             [dict(subset=k, cohort='RE summary', auc=re['auc'], lo=re['lo'], hi=re['hi'],
                   I2=re['I2']) for k, (_, re) in HET.items()]) \
    .to_csv(config.CACHES / 'figure5_casemix_heterogeneity.tsv', sep='\t', index=False,
            float_format='%.4f')
STD.to_csv(config.CACHES / 'figure5_casemix_standardised.tsv', sep='\t', index=False,
           float_format='%.4f')


# ---------------------------------------------------------------------------
# drawers
# ---------------------------------------------------------------------------
def _stack(ax, cls, order, col, lab):
    y = 1 if cls == 'malignant' else 0
    ys = np.arange(len(COH))[::-1]
    for yv, c in zip(ys, COH):
        g = D[(D.cohort == c) & (D.y == y)].stratum.value_counts()
        n = g.sum()
        left = 0
        for s in order:
            w = g.get(s, 0) / n
            if w > 0:
                ax.barh(yv, w, left=left, color=col[s], edgecolor='white', lw=0.5, height=0.72)
                if g.get(s, 0) >= 2 and w >= 0.08:
                    ax.text(left + w / 2, yv, str(g[s]), ha='center', va='center', fontsize=5.5,
                            color='white' if s in ('epi III-IV', 'borderline', 'epithelial',
                                                   'non-epithelial', 'extraovarian/other',
                                                   'metastasis') and col[s] not in ('#C8C8C8',)
                            else '#222222')
            left += w
        ax.text(1.02, yv, f'n={n}', va='center', fontsize=6)
    ax.set_yticks(ys)
    ax.set_yticklabels(COH)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f'Share of {cls} cases')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(handles=[Patch(color=col[s], label=lab[s]) for s in order], frameon=False,
              fontsize=5.5, ncol=2, loc='lower left', bbox_to_anchor=(-0.02, 1.0),
              handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)


def draw_mal_mix(ax):
    _stack(ax, 'malignant', MAL, MAL_COL, MAL_LAB)


def draw_ben_mix(ax):
    _stack(ax, 'benign', BEN, BEN_COL, BEN_LAB)


def draw_stratum_auc(ax):
    rows = [('malignant', s) for s in MAL] + [None] + [('benign', s) for s in BEN]
    ys = np.arange(len(rows))[::-1]
    labels = []
    for yv, r in zip(ys, rows):
        if r is None:
            labels.append('')
            continue
        cls, s = r
        q = SA[(SA['class'] == cls) & (SA.stratum == s)].iloc[0]
        col = (MAL_COL if cls == 'malignant' else BEN_COL)[s]
        ec = '#555555' if col in ('#C8C8C8', '#B8E0D2', '#F4A582') else col
        ax.hlines(yv, q.lo, q.hi, color=ec, lw=1.0)
        ax.plot(q.auc, yv, 'o', ms=4.5, mfc=col, mec=ec, mew=0.6)
        ax.text(1.01, yv, f'{q.auc:.2f}', va='center', fontsize=5.5,
                transform=ax.get_yaxis_transform())
        labels.append(f"{(MAL_LAB if cls == 'malignant' else BEN_LAB)[s]} ({q.n})")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=5.5)
    ax.axvline(0.5, color='#999999', lw=0.6, ls=':')
    ax.set_xlim(0.3, 1.0)
    ax.set_xticks([0.4, 0.7, 1.0])
    ax.set_xlabel('AUC (within-cohort)')
    yb = ys[len(MAL)]
    ax.text(0.31, ys[0] + 0.9, 'Malignant vs all benign', fontsize=5.5, fontweight='bold')
    ax.text(0.31, yb - 0.1, 'Benign vs all malignant', fontsize=5.5, fontweight='bold',
            va='center')
    ax.set_ylim(ys[-1] - 0.7, ys[0] + 1.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def draw_scores(ax):
    rows = [('benign', s) for s in BEN] + [('malignant', s) for s in MAL]
    rs = np.random.RandomState(0)
    for k, (cls, s) in enumerate(rows):
        y = 1 if cls == 'malignant' else 0
        v = D[(D.y == y) & (D.stratum == s)].s.values
        col = (MAL_COL if cls == 'malignant' else BEN_COL)[s]
        ec = '#555555' if col in ('#C8C8C8', '#B8E0D2', '#F4A582') else 'none'
        ax.scatter(k + rs.uniform(-0.22, 0.22, len(v)), v, s=6, color=col, edgecolor=ec,
                   lw=0.3, alpha=0.85, zorder=2)
        if len(v):
            ax.hlines(np.median(v), k - 0.32, k + 0.32, color='#222222', lw=1.1, zorder=3)
    ax.axhline(0.5, color='#231f20', lw=0.8, ls=(0, (2.2, 1)))
    ax.axvline(len(BEN) - 0.5, color='#bbbbbb', lw=0.6)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([(BEN_LAB if c == 'benign' else MAL_LAB)[s] for c, s in rows],
                       rotation=45, ha='right', fontsize=5.5, rotation_mode='anchor')
    ax.set_ylabel('P(malignant)')
    ax.set_ylim(-0.02, 1.02)
    ax.text(len(BEN) / 2 - 0.5, 1.05, 'Benign', ha='center', fontsize=6.5,
            color=POOLED_COLORS['Benign'], fontweight='bold', transform=ax.transData)
    ax.text(len(BEN) + len(MAL) / 2 - 0.5, 1.05, 'Malignant', ha='center', fontsize=6.5,
            color=POOLED_COLORS['Malignant'], fontweight='bold', transform=ax.transData)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def draw_forest(ax):
    ys_all, labels = [], []
    y0 = 0
    spec = [('all', 'All cases', '#0072B2', 'o'), ('epithelial', 'Epithelial cancer', '#D55E00', 's')]
    yv = 2 * (len(COH) + 1) + 1
    for name, lab, col, mk in spec:
        per, re = HET[name]
        for c in COH:
            q = per[c]
            ax.hlines(yv, q['lo'], q['hi'], color=col, lw=1.0)
            ax.plot(q['auc'], yv, mk, ms=4, color=col, mec='white', mew=0.4)
            ax.text(1.005, yv, f"{q['auc']:.2f}", va='center', fontsize=5.5,
                    transform=ax.get_yaxis_transform())
            ys_all.append(yv); labels.append(f'{c} {q["n_mal"]}/{q["n_ben"]}')
            yv -= 1
        ax.fill([re['lo'], re['auc'], min(re['hi'], 1.0), re['auc']],
                [yv, yv + 0.32, yv, yv - 0.32], color=col, lw=0)
        ax.text(1.005, yv, f"{re['auc']:.3f}\nI²={re['I2']:.0f}%", va='center', fontsize=5.5,
                fontweight='bold', transform=ax.get_yaxis_transform(), linespacing=0.95)
        ys_all.append(yv); labels.append('Summary' + (', all' if name == 'all' else ', epith.'))
        yv -= 1.6
    ax.set_yticks(ys_all)
    ax.set_yticklabels(labels, fontsize=5.5)
    ax.axvline(0.5, color='#999999', lw=0.6, ls=':')
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel('AUC (95% CI)')
    ax.legend(handles=[plt.Line2D([], [], color=c, marker=m, lw=1, ms=4, label=l)
                       for _, l, c, m in spec], frameon=False, fontsize=5.5, loc='lower left',
              bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.1, handlelength=1.4,
              columnspacing=0.8)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def draw_standardised(ax):
    ys = np.arange(len(COH))[::-1]
    for yv, (_, r) in zip(ys, STD.iterrows()):
        ax.plot([r.observed, r.standardised], [yv, yv], color='#bbbbbb', lw=1.0, zorder=1)
        ax.plot(r.observed, yv, 'o', ms=4.5, color=COHORT_COLORS[r.cohort], mec='white',
                mew=0.4, zorder=2)
        ax.plot(r.standardised, yv, 'D', ms=4, mfc='white', mec=COHORT_COLORS[r.cohort],
                mew=1.0, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels(COH, fontsize=6)
    ax.set_xlim(0.6, 1.0)
    ax.set_xlabel('AUC')
    ax.text(0.03, 0.02, f'SD across cohorts\nobserved {STD.observed.std():.3f}\n'
            f'standardised {STD.standardised.std():.3f}', transform=ax.transAxes, fontsize=5.5,
            va='bottom', linespacing=1.0)
    ax.legend(handles=[plt.Line2D([], [], color='#555555', marker='o', lw=0, ms=4, label='Observed'),
                       plt.Line2D([], [], color='#555555', marker='D', mfc='white', lw=0, ms=4,
                                  label='Pooled case mix')],
              frameon=False, fontsize=5.5, loc='lower left', bbox_to_anchor=(-0.05, 1.0),
              ncol=1, borderaxespad=0.1, handlelength=1.0)
    ax.set_ylim(-1.6, len(COH) - 0.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


SPECS = [('A', 'malignant_case_mix', (2.6, 1.9), draw_mal_mix),
         ('B', 'benign_case_mix', (2.6, 1.9), draw_ben_mix),
         ('C', 'stratum_auc', None, draw_stratum_auc),
         ('D', 'score_by_stratum', None, draw_scores),
         ('E', 'forest_all_vs_epithelial', None, draw_forest),
         ('F', 'casemix_standardised_auc', None, draw_standardised)]

# C-F sit in ONE row (author request 2026-12-17): identical axes height and a common x-axis
# baseline. Geometry in inches: (left edge of the axes on the page, axes width).
W = 183 / 25.4
ROW_H, ROW_Y = 1.85, 1.15           # axes height; bottom of the axes above the page bottom
ROW = {'C': (1.32, 0.74), 'D': (2.80, 1.28), 'E': (4.88, 0.74), 'F': (6.32, 0.74)}
PAD = (1.40, 0.55, 0.45, 1.15)      # panel files: room left, top, right, bottom (inches)
for letter, name, size, fn in SPECS:
    if size is None:                 # fixed axes box so the panels align 1:1 in Illustrator
        w = ROW[letter][1]
        fig = plt.figure(figsize=(PAD[0] + w + PAD[2], PAD[3] + ROW_H + PAD[1]))
        fig.add_axes([PAD[0] / fig.get_figwidth(), PAD[3] / fig.get_figheight(),
                      w / fig.get_figwidth(), ROW_H / fig.get_figheight()])
        fn(fig.axes[0])
        fig.axes[0].tick_params(labelsize=6)
        fig.axes[0].xaxis.label.set_size(7); fig.axes[0].yaxis.label.set_size(7)
    else:
        fig, ax = plt.subplots(figsize=size)
        fn(ax)
        fig.tight_layout()
    save_panel(fig, FIG, letter, name)
print(f'panels -> {config.PANELS / FIG}')

# ---------------------------------------------------------------------------
# assembled page (183 mm wide) -- a layout proposal; the paper figure is assembled by hand.
# Row 1: A, B (case-mix bars). Row 2: C-F with a shared x-axis baseline.
# ---------------------------------------------------------------------------
H = 6.35
fig = plt.figure(figsize=(W, H))
g1 = fig.add_gridspec(1, 2, left=0.08, right=0.95, top=1 - 0.62 / H, bottom=1 - 2.05 / H,
                      wspace=0.35)
axes = {'A': fig.add_subplot(g1[0, 0]), 'B': fig.add_subplot(g1[0, 1])}
for letter, (x0, w) in ROW.items():
    axes[letter] = fig.add_axes([x0 / W, ROW_Y / H, w / W, ROW_H / H])
for letter, name, size, fn in SPECS:
    fn(axes[letter])
    if size is None:
        axes[letter].tick_params(labelsize=6)
        axes[letter].xaxis.label.set_size(7); axes[letter].yaxis.label.set_size(7)
for letter, ax in axes.items():
    bb = ax.get_position()
    if letter in 'AB':
        x, y = bb.x0 - 0.06, bb.y1 + 0.40 / H
    else:                            # row 2: letters on one line above the row
        x = {'C': 0.03, 'D': 2.40 / W, 'E': 4.02 / W, 'F': 5.98 / W}[letter]
        y = (ROW_Y + ROW_H + 0.45) / H
    fig.text(x, y, letter, fontsize=9, fontweight='bold', ha='left', va='bottom')
out = config.FIGURES_OUT / 'Figure5'
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out.with_suffix('.pdf'))
fig.savefig(out.with_suffix('.png'), dpi=300)
print(f'page -> {out}.pdf/.png')

pd.set_option('display.width', 200)
print(counts.to_string())
print(SA.round(3).to_string(index=False))
for k, (per, re) in HET.items():
    print(k, {c: round(v['auc'], 3) for c, v in per.items()},
          'RE %.3f [%.3f-%.3f] I2 %.0f' % (re['auc'], re['lo'], re['hi'], re['I2']))
print(STD.round(3).to_string(index=False))
