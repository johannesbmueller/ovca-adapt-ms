"""Shared drawers for the sequential-recalibration panels (Supplementary Figure S12 and
Figure 5 G-H, recal figure set). Data are read once at import from config.CACHES.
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
              columnspacing=0.8, bbox_to_anchor=(1.0, 0.86))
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
                 f"Basic, raw  (Brier {_get(summ, 'Pooled', 'raw', 'Brier'):.3f})")
    _reliability(ax, y, 1 - df['q'].values, C_CAL,
                 f"Recalibrated  (Brier {_get(summ, 'Pooled', 'recalibrated', 'Brier'):.3f})",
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


def draw_operating(ax):
    names = COHORTS + ['Pooled']
    x = np.arange(len(names))
    w = 0.2
    for j, (arm, col_) in enumerate([('raw', C_RAW), ('recalibrated', C_CAL)]):
        sens = [_get(S, c, arm, 'sens_at_05') for c in names]
        spec = [_get(S, c, arm, 'spec_at_05') for c in names]
        ax.bar(x + (2 * j - 1.5) * w, sens, w, color=col_, lw=0)
        ax.bar(x + (2 * j - 0.5) * w, spec, w, color=col_, alpha=0.45, lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('At P(malignant) = 0.5')
    h = [plt.Rectangle((0, 0), 1, 1, color=C_RAW), plt.Rectangle((0, 0), 1, 1, color=C_CAL),
         plt.Rectangle((0, 0), 1, 1, color='#777777'),
         plt.Rectangle((0, 0), 1, 1, color='#777777', alpha=0.45)]
    ax.legend(h, ['Basic, raw', 'Recalibrated', 'sensitivity', 'specificity'],
              frameon=False, fontsize=6, ncol=2, loc='upper center',
              bbox_to_anchor=(0.5, 1.22), handlelength=1.0, columnspacing=0.8)


def legend_dumbbell(ax):
    h = [Line2D([], [], marker='o', ls='', color=C_RAW, ms=4),
         Line2D([], [], marker='s', ls='', color=C_CAL, ms=4)]
    ax.legend(h, ['Basic, raw', 'Recalibrated'], frameon=False, fontsize=6, ncol=2,
              loc='lower center', bbox_to_anchor=(0.5, 1.0), handletextpad=0.3,
              columnspacing=0.8)


