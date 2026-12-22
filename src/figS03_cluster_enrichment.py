"""Supplementary Figure S3 -- GO enrichment of the ANOVA co-regulation clusters.

  A  bubble plot of the enriched GO Biological Process terms, one row per term, sized by
     odds ratio and coloured by -log10 adjusted p. A cluster with no term at FDR<0.05
     (cluster 5) is shown with its best terms in grey, marked n.s.

The clusters are the five drawn on Figure 2 A, so the ANOVA is rerun here with identical
settings rather than reloaded from a cache, and each cluster's gene set is sent to Enrichr.

Each panel is drawn by the builder in `utils/panels_suppl.py` that the notebook calls, and
is saved on its own -- the figures in the paper were assembled from these panels.

Reads
  discovery aligned tables; config.DISCOVERY_CACHES/figS3_enrichment_all.tsv (Enrichr is queried
  over the network when the cache is absent)

Writes
  config.PANELS/SupplFigureS03/A_go_enrichment.{svg,pdf,png}
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import (set_lancet_style, save_panel, load_discovery_data,
                               AnovaPlotter, CATEGORY_ORDER)
import pandas as pd

from utils import panels_suppl as suppl

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS03'

prot_df, meta_df, gene_dict = load_discovery_data()

# Same ANOVA and same q threshold as Figure 2 A, so the clusters are the published ones.
anova = AnovaPlotter(prot_df, meta_df, category_col='Sample category', gene_dict=gene_dict)
res = anova.run(categories=CATEGORY_ORDER, q_threshold=0.01)
n_sig = int((res['qValue'] < 0.01).sum())
n_clu = len(anova.mean_expr_.dropna())
print(f'ANOVA q<0.01: {n_sig} of {len(res)}; clustered (mean in every category): {n_clu}')

# ALL terms per cluster (not only FDR<0.05), so a cluster with no significant term --
# cluster 5 in the current data -- is still shown, greyed and marked n.s.
# The table is cached; delete the cache to re-query Enrichr.
CACHE = config.DISCOVERY_CACHES / 'figS3_enrichment_all.tsv'   # same under OVCA_SET=recal
if CACHE.exists():
    enr_all = pd.read_csv(CACHE, sep='\t')
else:
    enr_all = suppl.figS3_enrichment_all(anova, gene_dict)
    enr_all.to_csv(CACHE, sep='\t', index=False)
top = suppl.figS3_select(enr_all)
for cl, g in top.groupby('Cluster'):
    print(f"  cluster {cl}: {'FDR<0.05' if g['sig'].all() else 'n.s. (best terms shown)'}"
          f" -- {len(g)} terms")

print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')
save_panel(suppl.figS3_bubble(top), FIG, 'A', 'go_enrichment')

print('\nSupplementary Figure S3 panels complete.')
