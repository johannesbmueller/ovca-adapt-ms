"""Figure 2 -- the discovery plasma proteome, panel by panel.

  A  ANOVA heatmap across the four diagnostic categories, with cluster annotation
  B  volcano, benign adnexal mass vs malignant
  C  volcano, benign adnexal mass vs extraovarian malignancy (MetToOv)
  D  fold-change comparison of the two contrasts
  E-H  four marker proteins across the diagnostic categories

Statistics are Welch t-tests with Benjamini-Hochberg FDR throughout (`VolcanoPlotter`),
and a one-way ANOVA across the four categories for panel A (`AnovaPlotter`).

Each panel is drawn by the builder in `utils/panels.py` that the notebook calls, and is
saved on its own -- the figures in the paper were assembled from these panels.

Reads
  discovery aligned tables (paper_utils.load_discovery_data)

Writes
  config.PANELS/Figure2/{A..H}_*.{svg,pdf,png}
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

import pandas as pd
import matplotlib.pyplot as plt

from utils.paper_utils import (set_lancet_style, save_panel, load_discovery_data,
                               AnovaPlotter, VolcanoPlotter, CATEGORY_ORDER)
from utils import panels

set_lancet_style()

FIG = 'Figure2'
MARKERS = [('TGFBI', 'TGFBI'),
           ('WFDC2', 'WFDC2 (HE4)'),
           ('LRG1',  'LRG1'),
           ('MUC16', 'MUC16 (CA-125)')]

# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
prot_df, meta_df, gene_dict = load_discovery_data()
print(f'{prot_df.shape[0]} samples x {prot_df.shape[1]} protein groups')

# One protein group per gene for the marker panels: genes map to several protein
# groups, and the first one carrying the gene name is the one the paper reports.
gene_to_pg = {}
for pg, gene in gene_dict.items():
    if pg in prot_df.columns:
        gene_to_pg.setdefault(gene, pg)
missing = [g for g, _ in MARKERS if g not in gene_to_pg]
if missing:
    print(f'   marker genes not quantified, panels skipped: {missing}')

# ---------------------------------------------------------------------------
# 2. Statistics
# ---------------------------------------------------------------------------
# Panel A: one-way ANOVA over all four diagnostic categories.
anova = AnovaPlotter(prot_df, meta_df, category_col='Sample category', gene_dict=gene_dict)
anova_results = anova.run(categories=CATEGORY_ORDER, q_threshold=0.01)

# Panels B and C: the two pairwise contrasts against benign adnexal mass.
volcano_mam = VolcanoPlotter(prot_df, meta_df, category_col='Sample category', gene_dict=gene_dict)
res_mam = volcano_mam.run('Benign adnexal mass', 'Malignant/ borderline adnexal mass')
volcano_eom = VolcanoPlotter(prot_df, meta_df, category_col='Sample category', gene_dict=gene_dict)
res_eom = volcano_eom.run('Benign adnexal mass', 'Extraovarian malignancy')

print(f"ANOVA q<0.01              : {(anova_results['qValue'] < 0.01).sum()} of {len(anova_results)}")
print(f"Benign vs Malignant q<0.05: {(res_mam['qValue'] < 0.05).sum()}")
print(f"Benign vs MetToOv  q<0.05 : {(res_eom['qValue'] < 0.05).sum()}")

# ---------------------------------------------------------------------------
# 3. Panels
# ---------------------------------------------------------------------------
print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')

# A: proteins in dendrogram order as columns, categories as rows; the cluster bar
# above the heatmap carries the five ANOVA clusters used again in Suppl. Fig. S3.
fig, clusters = panels.fig2_anova_heatmap(anova, meta_df, n_clusters=5, q_threshold=0.01)
save_panel(fig, FIG, 'A', 'anova_heatmap')
print('   cluster sizes:', pd.Series(clusters).value_counts().sort_index().to_dict())

# B and C: the malignant contrast is drawn vertically, the MetToOv contrast
# horizontally, so the pair reads across the assembled figure.
save_panel(panels.fig2_volcano(res_mam, 'Benign vs Malignant', 'B'),
           FIG, 'B', 'volcano_benign_vs_malignant')
save_panel(panels.fig2_volcano(res_eom, 'Benign vs MetToOv', 'C', orientation='horizontal'),
           FIG, 'C', 'volcano_benign_vs_mettoov')

# D: do the two contrasts move the same proteins in the same direction?
fig, merged, r, p = panels.fig2_fc_scatter(volcano_mam, volcano_eom)
save_panel(fig, FIG, 'D', 'fold_change_comparison')
print(f'   Pearson r = {r:.3f}, p = {p:.2e}')
print('   ', merged['sig_cat'].value_counts().to_dict())

# B, C and D together, arranged as in the published figure (B and C share D's axes).
# Saved at its exact drawing size (no tight crop): the assembler places it by its frame.
fig = panels.fig2_bcd_composite(res_mam, res_eom, merged, r)
for fmt in ('pdf', 'png'):
    fig.savefig(config.PANELS / FIG / f'BCD_composite.{fmt}', dpi=300, transparent=True)
plt.close(fig)
print(f'  {FIG}/BCD_composite')

# E-H: the individual markers, in the order they appear in the manuscript.
for letter, (gene, label) in zip('EFGH', MARKERS):
    if gene not in gene_to_pg:
        continue
    save_panel(panels.fig2_marker_box(prot_df, meta_df, gene_to_pg[gene], label, letter),
               FIG, letter, f'marker_{gene}')

print('\nFigure 2 panels complete.')
