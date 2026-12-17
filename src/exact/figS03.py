"""Supplementary Figure S3, drawn at final size to match the curated Illustrator file.

Replica of `manuscript/supplement/Supplementary_Figure_S03.ai` (artboard = page 1,
534 x 781 pt): axes rectangle, row pitch, ticks, grid, term-label font, bubble size scale
and outline, colour-bar geometry and odds-ratio legend were measured from the .ai with
`utils.aispec`. Only data-derived content (terms, clusters, bubble sizes/colours, colour
range, the "OR >= 50" cap key) comes from the enrichment result.

The .ai has no panel letter and no title; neither is drawn.

Data: same as `src/figS03_cluster_enrichment.py` (ANOVA on the discovery set, Ward
clusters, Enrichr GO_Biological_Process_2023 via nbutils.figS3_enrichment). That query
sends the five cluster gene-symbol lists to the Enrichr web service. To avoid repeating it,
the significant-term table is cached at CACHE (written after a live query, read if present).

Writes config.MANUSCRIPT/figures_updated/Supplementary_Figure_S03.{pdf,png}

Run:  PYTHONIOENCODING=utf-8 python src/exact/figS03.py
"""
import os
import re
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from utils import exactfig as xf  # noqa: E402

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Measured from the .ai (points, top-left origin)
# ---------------------------------------------------------------------------
AI = config.SUPPLEMENT / 'Supplementary_Figure_S03.ai'
AI_PAGE = 1
W, H = 533.896, 781.479
CACHE = config.CACHES / 'figS3_enrichment_sig.tsv'

BLACK = '#000000'
SPINE_LW, TICK_LEN = 0.8, 3.1
FS_TICK, FS_XLAB = 7.0, 9.0
RECT = (224.81, 12.55, 472.83, 510.48)
ROW_TOP_PAD, ROW_BOT_PAD = 0.68, 1.20      # rows of margin above the first / below the last
XPAD = 0.6
GRID_C, GRID_A, GRID_LW = '#b0b0b0', 0.20, 0.5
TOP_N = 5
OR_CAP = 50
OR_SCALE = 8.28                 # bubble AREA (pt^2) per odds-ratio unit (8 x 1.035 in the .ai)
BUB_A, BUB_EDGE_W = 0.85, 0.4
XLAB = (351.7, 533.5)           # 'ANOVA cluster' centre x, baseline
XTICK_BASE = 522.2
CBAR = (478.8, 129.53, 491.5, 383.5)
CB_TICK_LEN = 3.05
CB_LAB = (511.7, 257.0)         # baseline x, centre y (rotated)
LEG_TITLE = (488.1, 395.2)
LEG_MX = 486.18
LEG_ROWS = [409.45, 425.66, 441.88, 458.09, 474.83]      # marker centres
LEG_BASE = [411.4, 427.6, 443.8, 460.1, 476.2]          # label baselines
LEG_TX = 501.3
LEG_FACE, LEG_EDGE_W = '#808080', 0.3


YTICK_DY = 0.35                 # term labels sit this much higher than matplotlib puts them


def _nudge(texts, page, dx=0.0, dy=0.0):
    """Shift text artists by (dx, dy) page points (dy > 0 = up)."""
    from matplotlib.transforms import ScaledTranslation
    off = ScaledTranslation(dx / 72, dy / 72, page.fig.dpi_scale_trans)
    for t in texts:
        t.set_transform(t.get_transform() + off)


def _area(orv):
    return np.clip(orv, None, OR_CAP) * OR_SCALE


def prepare(enr_sig, top_n=TOP_N):
    """Same selection as panels_suppl.figS3_bubble: top-n terms per cluster by adj. p."""
    top = enr_sig.sort_values('Adjusted P-value').groupby('Cluster').head(top_n).copy()
    if 'Odds Ratio' in top.columns:
        top['OR'] = pd.to_numeric(top['Odds Ratio'], errors='coerce')
    elif 'Combined Score' in top.columns:
        top['OR'] = pd.to_numeric(top['Combined Score'], errors='coerce')
    else:
        top['OR'] = 1.0
    top['-log10_padj'] = -np.log10(top['Adjusted P-value'].clip(lower=1e-20))
    top['Term_short'] = top['Term'].apply(
        lambda t: re.sub(r'\s*\((?:GO:\d+|R-HSA-\d+|WP\d+)\)\s*$', '', str(t)).strip())
    return top.sort_values(['Cluster', 'Adjusted P-value']).reset_index(drop=True)


def panel_A(ax, enr_sig, page):
    top = prepare(enr_sig)
    n = len(top)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(SPINE_LW)
        ax.spines[s].set_color(BLACK)
    ax.tick_params(axis='both', length=TICK_LEN, width=SPINE_LW, color=BLACK,
                   labelcolor=BLACK, labelsize=FS_TICK, direction='out')
    ax.tick_params(axis='y', pad=1.9)
    ax.tick_params(axis='x', pad=3.6)
    ax.patch.set_alpha(0)

    sc = ax.scatter(top['Cluster'], range(n), s=_area(top['OR']), c=top['-log10_padj'],
                    cmap='viridis', edgecolors=BLACK, linewidths=BUB_EDGE_W, alpha=BUB_A,
                    zorder=3, clip_on=False)
    clusters = sorted(top['Cluster'].unique())
    ax.set_xticks(clusters)
    ax.set_xlim(min(clusters) - XPAD, max(clusters) + XPAD)
    ax.set_ylim(n - 1 + ROW_BOT_PAD, -ROW_TOP_PAD)
    ax.set_yticks(range(n))
    ax.set_yticklabels(top['Term_short'].values)
    _nudge(ax.get_yticklabels(), page, dy=YTICK_DY)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=GRID_C, alpha=GRID_A, linewidth=GRID_LW)
    page.text(*XLAB, 'ANOVA cluster', size=FS_XLAB, ha='center', color=BLACK)

    # colour bar
    cax = page.axes(*CBAR)
    cb = page.fig.colorbar(sc, cax=cax)
    cb.outline.set_linewidth(SPINE_LW)
    cb.outline.set_edgecolor(BLACK)
    cax.yaxis.set_major_locator(MaxNLocator(integer=True))
    cax.tick_params(length=CB_TICK_LEN, width=SPINE_LW, color=BLACK, labelsize=FS_TICK,
                    labelcolor=BLACK, pad=3.6)
    page.text(*CB_LAB, '$-$log$_{10}$(adj. p-value)', size=FS_TICK, ha='center',
              rotation=90, rotation_mode='anchor', color=BLACK)

    # odds-ratio legend (same area mapping as the bubbles)
    page.text(*LEG_TITLE, 'Odds Ratio', size=FS_TICK, color=BLACK)
    ors = top['OR'].dropna()
    keys = [v for v in (2, 5, 10, 20, 50) if v <= max(2, ors.max())] or [round(ors.max())]
    import matplotlib.lines as mlines
    for i, orv in enumerate(keys[:len(LEG_ROWS)]):
        capped = orv >= OR_CAP and ors.max() > OR_CAP
        y = LEG_ROWS[i]
        page.fig.add_artist(mlines.Line2D(
            [LEG_MX / page.w], [1 - y / page.h], transform=page.fig.transFigure,
            marker='o', linestyle='none', markersize=np.sqrt(_area(orv)),
            markerfacecolor=LEG_FACE, markeredgecolor=BLACK, markeredgewidth=LEG_EDGE_W))
        lab = f'OR \u2265 {orv}' if capped else f'OR = {orv}'
        page.text(LEG_TX, LEG_BASE[i], lab, size=FS_TICK, color=BLACK)


def load():
    if CACHE.exists():
        return pd.read_csv(CACHE, sep='\t')
    from utils.paper_utils import load_discovery_data, AnovaPlotter, CATEGORY_ORDER
    from utils import nbutils
    prot_df, meta_df, gene_dict = load_discovery_data()
    anova = AnovaPlotter(prot_df, meta_df, category_col='Sample category',
                         gene_dict=gene_dict)
    anova.run(categories=CATEGORY_ORDER, q_threshold=0.01)
    enr_sig = nbutils.figS3_enrichment(anova, prot_df, meta_df, gene_dict)
    if len(enr_sig):
        enr_sig.to_csv(CACHE, sep='\t', index=False)
    return enr_sig


def build(data=None):
    data = data if data is not None else load()
    if not len(data):
        raise SystemExit('no enrichment results (Enrichr unreachable?)')
    page = xf.Page(W, H)
    panel_A(page.axes(*RECT), data, page)
    return page


def main():
    page = build()
    stem = page.save(config.FIGURES_OUT / 'Supplementary_Figure_S03')
    print('wrote', stem.with_suffix('.pdf'), stem.with_suffix('.png'))
    return stem


if __name__ == '__main__':
    main()
