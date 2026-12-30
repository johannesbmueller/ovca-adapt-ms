"""Shared drawers for the sequential site-recalibration panels (Supplementary Figure S5,
recal figure set). Data are read once at import from config.CACHES.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config
from utils.paper_utils import COHORT_COLORS, METHOD_COLORS

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
C_RAW, C_CAL = METHOD_COLORS['basic'], METHOD_COLORS['oracle']
DIAG = dict(color='#231f20', lw=0.8, ls=(0, (2.22, 0.96)), zorder=1)
DELAY = 20

PS = pd.read_csv(config.CACHES / 'recalibration_per_sample.tsv', sep='\t')
PS = PS[PS['arm'] == 'recalibrated']
S = pd.read_csv(config.CACHES / 'recalibration_summary.tsv', sep='\t')
PRI = pd.read_csv(config.CACHES / 'recalibration_priors.tsv', sep='\t', index_col=0)
TEMP = float(PRI['temperature'].iloc[0])
OP = pd.read_csv(config.CACHES / 'recalibration_orads_per_sample.tsv', sep='\t')
OS = pd.read_csv(config.CACHES / 'recalibration_orads_summary.tsv', sep='\t')


def _get(df, cohort, arm, col):
    return float(df[(df['cohort'] == cohort) & (df['arm'] == arm)][col].iloc[0])


# ---------------------------------------------------------------------------
# panel drawers (each takes an axes, so one code path serves panels and the page)
# ---------------------------------------------------------------------------
def draw_offsets(ax):
    for c in COHORTS:
        g = PS[PS['cohort'] == c].sort_values('order')
        # the fitted site shift, sign flipped to the P(malignant) logit
        x = np.arange(1, len(g) + 1)
        ax.plot(x, -g['offset'].values, color=COHORT_COLORS[c], lw=1.2, label=c,
                drawstyle='steps-post')
        ax.hlines(-PRI.loc[c, 'own_full_offset'], 1, len(g), color=COHORT_COLORS[c],
                  lw=0.7, ls=(0, (1, 1.5)))
    ax.axvspan(0, DELAY, color='#eeeeee', zorder=0, lw=0)
    ax.text(DELAY / 2, 0.97, 'prior\nonly', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=6, color='#555555')
    ax.axhline(0, color='#999999', lw=0.6)
    ax.set_xscale('log')
    ax.set_xlim(1, 200)
    ax.set_xlabel('Samples received at the site')
    ax.set_ylabel('Site offset (logit, malignant)')
    ax.legend(frameon=False, fontsize=6, loc='upper right', handlelength=1.2, ncol=2,
              columnspacing=0.8, bbox_to_anchor=(1.0, 1.0))
    ax.set_ylim(top=0.95)


def _reliability(ax, y_mal, p_mal, color, label, n_bins=10, marker='o'):
    q = pd.qcut(p_mal, n_bins, labels=False, duplicates='drop')
    xs, ys, lo, hi = [], [], [], []
    for b in np.unique(q):
        m = q == b
        n, k = m.sum(), y_mal[m].sum()
        ph = k / n
        z = 1.96
        den = 1 + z * z / n
        cen = (ph + z * z / (2 * n)) / den
        half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        xs.append(p_mal[m].mean()); ys.append(ph); lo.append(cen - half); hi.append(cen + half)
    xs, ys = np.array(xs), np.array(ys)
    ax.vlines(xs, lo, hi, color=color, lw=0.8, alpha=0.7)
    ax.plot(xs, ys, color=color, lw=1.2, marker=marker, ms=3.2, mec='white', mew=0.4,
            label=label)


def draw_reliability(ax, df, summ, title=None):
    y = 1 - df['y_benign'].values
    _reliability(ax, y, 1 - df['p_raw'].values, C_RAW,
                 f"ADAPT-MS, raw\n(Brier {_get(summ, 'Pooled', 'raw', 'Brier'):.3f})")
    _reliability(ax, y, 1 - df['q'].values, C_CAL,
                 f"ADAPT-MS, recalibrated\n(Brier {_get(summ, 'Pooled', 'recalibrated', 'Brier'):.3f})",
                 marker='s')
    ax.plot([0, 1], [0, 1], **DIAG)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('Predicted probability (malignant)')
    ax.set_ylabel('Observed fraction malignant')
    ax.legend(frameon=False, fontsize=5.5, loc='upper left', handlelength=1.4,
              borderaxespad=0.1)
    if title:
        ax.set_title(title, fontsize=7, pad=3)


def draw_dumbbell(ax, col, xlabel, ref=None, xlim=None, fmt='{:.2f}'):
    ys = np.arange(len(COHORTS) + 1)[::-1]
    names = COHORTS + ['Pooled']
    for yv, c in zip(ys, names):
        a, b = _get(S, c, 'raw', col), _get(S, c, 'recalibrated', col)
        ax.plot([a, b], [yv, yv], color='#bbbbbb', lw=1.0, zorder=1)
        ax.plot(a, yv, 'o', color=C_RAW, ms=4, mec='white', mew=0.4, zorder=2)
        ax.plot(b, yv, 's', color=C_CAL, ms=4, mec='white', mew=0.4, zorder=3)
    if ref is not None:
        ax.axvline(ref, color='#999999', lw=0.6, ls=':')
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.set_ylim(-0.6, len(names) - 0.4)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)


def brier_by_class():
    """Class-wise Brier per cohort and pooled, raw vs recalibrated (from the per-sample table).

    Malignant: mean (1 - P(malignant))^2 over malignant samples; benign: mean P(malignant)^2
    over benign samples. The overall Brier is their prevalence-weighted sum.
    """
    rows = []
    for c in COHORTS + ['Pooled']:
        d = PS if c == 'Pooled' else PS[PS['cohort'] == c]
        mal = (d['y_benign'] == 0).to_numpy()
        for arm, col in (('raw', 'p_raw'), ('recalibrated', 'q')):
            pm = 1 - d[col].to_numpy()                       # P(malignant)
            rows.append(dict(cohort=c, arm=arm, n_mal=int(mal.sum()), n_ben=int((~mal).sum()),
                             Brier=float(np.mean((pm - (mal * 1.0)) ** 2)),
                             Brier_mal=float(np.mean((1 - pm[mal]) ** 2)),
                             Brier_ben=float(np.mean(pm[~mal] ** 2))))
    return pd.DataFrame(rows)


BC = brier_by_class()
C_MAL, C_BEN = '#D55E00', '#8c8c8c'   # benign line grey (co-author request 2026-12-30)


def draw_brier_by_class(ax):
    """Panel D: Brier score split by true class, as two side-by-side sub-axes
    (malignant | benign) sharing the cohort axis. Colour = method only (raw blue circle,
    recalibrated orange square, as in B/C/E/F); class is given by the sub-axis title
    (2026-12-30: one colour code per panel, co-author request)."""
    names = COHORTS + ['Pooled']
    ys = np.arange(len(names))[::-1].astype(float)
    ax.axis('off')
    xmax = BC[['Brier_mal', 'Brier_ben']].to_numpy().max() * 1.08
    subs = []
    for k, (key, title) in enumerate((('Brier_mal', 'Malignant'), ('Brier_ben', 'Benign'))):
        sa = ax.inset_axes([0.0 + k * 0.54, 0.0, 0.46, 1.0])
        for yv, c in zip(ys, names):
            a, b = _get(BC, c, 'raw', key), _get(BC, c, 'recalibrated', key)
            sa.plot([a, b], [yv] * 2, color='#b0b0b0', lw=1.0, zorder=1)
            sa.plot(a, yv, 'o', color=C_RAW, ms=3.5, mec='white', mew=0.4, zorder=2)
            sa.plot(b, yv, 's', color=C_CAL, ms=3.5, mec='white', mew=0.4, zorder=3)
        sa.set_ylim(-0.6, len(names) - 0.4)
        sa.set_xlim(0, max(0.6, xmax))
        sa.set_xticks([0, 0.25, 0.5])
        sa.set_xticklabels(['0', '', '0.5'])
        sa.set_yticks(ys)
        if k == 0:
            sa.set_yticklabels(names)
            sa.get_yticklabels()[-1].set_fontweight('bold')
        else:
            sa.set_yticklabels([])
        sa.set_title(title, fontsize=7, pad=2)
        for sp in ('top', 'right'):
            sa.spines[sp].set_visible(False)
        subs.append(sa)
    ax.text(0.5, -0.17, 'Brier score, by true class', transform=ax.transAxes, ha='center',
            va='top', fontsize=plt.rcParams['axes.labelsize'])
    h = [Line2D([], [], marker='o', ls='', color=C_RAW, ms=3.5),
         Line2D([], [], marker='s', ls='', color=C_CAL, ms=3.5)]
    ax.legend(h, ['ADAPT-MS, raw', 'ADAPT-MS, recalibrated'], frameon=False, fontsize=6,
              ncol=1, loc='lower left', bbox_to_anchor=(0.0, 1.08), handletextpad=0.3,
              handlelength=1.2, labelspacing=0.2, borderaxespad=0.1)


def draw_operating(ax):
    """Panel G: sensitivity and specificity at 0.5, four distinct colours
    (raw: dark / light blue; recalibrated: vermilion / orange)."""
    names = COHORTS + ['Pooled']
    x = np.arange(len(names))
    w = 0.2
    bars = [('raw', 'sens_at_05', '#0072B2', 'ADAPT-MS, raw: sensitivity'),
            ('raw', 'spec_at_05', '#56B4E9', 'ADAPT-MS, raw: specificity'),
            ('recalibrated', 'sens_at_05', '#D55E00', 'ADAPT-MS, recalibrated: sensitivity'),
            ('recalibrated', 'spec_at_05', '#E69F00', 'ADAPT-MS, recalibrated: specificity')]
    for k, (arm, col, colr, _lab) in enumerate(bars):
        ax.bar(x + (k - 1.5) * w, [_get(S, c, arm, col) for c in names], w, color=colr, lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('At P(malignant) = 0.5')
    h = [plt.Rectangle((0, 0), 1, 1, color=b[2]) for b in bars]
    ax.legend(h, [b[3] for b in bars], frameon=False, fontsize=5.5, ncol=1, loc='lower left',
              bbox_to_anchor=(0.0, 1.0), handlelength=1.0, labelspacing=0.15,
              borderaxespad=0.1)


def legend_dumbbell(ax):
    h = [Line2D([], [], marker='o', ls='', color=C_RAW, ms=4),
         Line2D([], [], marker='s', ls='', color=C_CAL, ms=4)]
    ax.legend(h, ['ADAPT-MS, raw', 'ADAPT-MS, recalibrated'], frameon=False, fontsize=6, ncol=2,
              loc='lower center', bbox_to_anchor=(0.5, 1.0), handletextpad=0.3,
              columnspacing=0.8)


