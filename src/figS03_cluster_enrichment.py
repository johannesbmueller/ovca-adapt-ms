"""Supplementary Figure S3 -- GO enrichment of the ANOVA co-regulation clusters.

  A  bubble plot of the enriched GO Biological Process terms, one row per term, sized by
     odds ratio and coloured by the cluster it came from

The clusters are the five drawn on Figure 2 A, so the ANOVA is rerun here with identical
settings rather than reloaded from a cache, and each cluster's gene set is sent to Enrichr.

Each panel is drawn by the builder in `utils/panels_suppl.py` that the notebook calls, and
is saved on its own -- the figures in the paper were assembled from these panels.

Reads
  discovery aligned tables (Enrichr is queried over the network on first run)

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
from utils import panels_suppl as suppl, nbutils

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS03'

prot_df, meta_df, gene_dict = load_discovery_data()

# Same ANOVA and same q threshold as Figure 2 A, so the clusters are the published ones.
anova = AnovaPlotter(prot_df, meta_df, category_col='Sample category', gene_dict=gene_dict)
anova.run(categories=CATEGORY_ORDER, q_threshold=0.01)
enr_sig = nbutils.figS3_enrichment(anova, prot_df, meta_df, gene_dict)

print(f'\nwriting panels -> {config.PANELS / FIG}')
save_panel(suppl.figS3_bubble(enr_sig), FIG, 'A', 'go_enrichment')

print('\nSupplementary Figure S3 panels complete.')
