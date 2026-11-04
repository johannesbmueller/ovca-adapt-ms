"""Supplementary Figure S4 -- biological subgroups and covariate structure of the proteome.

  A  volcano, epithelial benign vs malignant
  B  volcano, non-epithelial benign vs malignant
  C  fold-change comparison of the two contrasts
  D  CD276 across the four biological subgroups
  E  co-expression network of the metadata-significant proteins, coloured by module
  F  malignancy significance, crude vs covariate-adjusted
  G  malignancy vs the largest covariate partial eta-squared, per protein
  H  LUM vs BMI      I  CPN2 vs BMI      J  VCAM1 vs age   (LOWESS with bootstrap band)

STRING is used as the enrichment interface that annotates the co-expression modules in
panel E.

Panels F and G read the per-protein confounding table, so run
`model_05_confounding_table.py` first. The module enrichment behind E is cached; the first
run of a new module set calls the STRING enrichment API.

Each panel is drawn by the builder in `utils/panels_suppl.py` that the notebook calls, and
is saved on its own -- the figures in the paper were assembled from these panels.

Reads
  discovery aligned tables; config.CACHES/figure3_confounding.tsv,
  figure3_coexp_module_go.json  (cache stems keep their historical numbering)

Writes
  config.PANELS/SupplFigureS04/{A..J}_*.{svg,pdf,png}
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

import pandas as pd

from utils.paper_utils import (set_lancet_style, save_panel, load_discovery_data,
                               VolcanoPlotter, OKABE_ITO_LIST)
from utils import panels_suppl as suppl, nbutils

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS04'
# Covariates tested against every protein for the network and the confounding panels.
CAT_COVARIATES = ['Sample category', 'Race', 'Menopausal status']
CONT_COVARIATES = ['Patient age', 'Body mass index']
# H/I/J: protein, covariate column, axis label, panel letter, bootstrap seed.
LOWESS_PANELS = [('LUM',   'Body mass index', 'BMI', 'H', 0),
                 ('CPN2',  'Body mass index', 'BMI', 'I', 1),
                 ('VCAM1', 'Patient age',     'Age', 'J', 2)]

# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
prot_df, meta_df, gene_dict = load_discovery_data()
X = prot_df.apply(pd.to_numeric, errors='coerce')
print(f'Discovery: {prot_df.shape[0]} samples x {prot_df.shape[1]} proteins')

# ---------------------------------------------------------------------------
# 2. Epithelial / non-epithelial contrasts (A-D)
# ---------------------------------------------------------------------------
# Adds the `bio_group` column: {epithelial, non-epithelial} x {benign, malignant}.
print(nbutils.assign_bio_groups(meta_df))

vp_epi = VolcanoPlotter(prot_df, meta_df, category_col='bio_group', gene_dict=gene_dict)
res_epi = vp_epi.run('Epithelial benign', 'Epithelial malignant')
vp_nonepi = VolcanoPlotter(prot_df, meta_df, category_col='bio_group', gene_dict=gene_dict)
res_nonepi = vp_nonepi.run('Non-epithelial benign', 'Non-epithelial malignant')
print(f"epithelial     : {(res_epi['qValue'] < 0.05).sum()} sig (q<0.05)")
print(f"non-epithelial : {(res_nonepi['qValue'] < 0.05).sum()} sig (q<0.05)")

# ---------------------------------------------------------------------------
# 3. Covariate structure (E-G)
# ---------------------------------------------------------------------------
# Which proteins track ANY metadata parameter, and which parameter dominates each.
qmap = nbutils.metadata_significance(X, meta_df, CAT_COVARIATES, CONT_COVARIATES)
expr, dom_param = nbutils.significant_gene_matrix(X, gene_dict, qmap, q=0.01)
print(f'metadata-significant proteins (q<0.01): {expr.shape[1]}')

# Co-expression network over exactly those proteins, Louvain modules, cached enrichment.
G, comms, pos = nbutils.coexpression_graph(expr, corr_thresh=0.55, resolution=0.3,
                                           min_community=10, seed=42)
terms = nbutils.module_enrichment(comms, config.CACHES / 'figure3_coexp_module_go.json')
print(f'network: {G.number_of_nodes()} nodes, {len(comms)} modules')
for ci, com in enumerate(comms):
    print(f"  M{ci} (n={len(com)}): {terms.get(str(ci), '')}")

# Per-protein partial eta-squared, crude and covariate-adjusted.
conf = pd.read_csv(config.CACHES / 'figure3_confounding.tsv', sep='\t')
cov_colors = dict(zip(['Age', 'BMI', 'Race', 'Menopause'], OKABE_ITO_LIST[:4]))
print(f"{len(conf)} proteins | covariate-dominated: "
      f"{(conf['top_cov_eta2'] > conf['eta2_malignancy']).sum()}")

# ---------------------------------------------------------------------------
# 4. Panels
# ---------------------------------------------------------------------------
print(f'\nwriting panels -> {config.PANELS / FIG}')

save_panel(suppl.figS4_volcano(res_epi, 'Epithelial (B vs M)', 'A'),
           FIG, 'A', 'volcano_epithelial')
save_panel(suppl.figS4_volcano(res_nonepi, 'Non-epithelial (B vs M)', 'B'),
           FIG, 'B', 'volcano_non_epithelial')
save_panel(suppl.figS4_fc_scatter(vp_epi, vp_nonepi),
           FIG, 'C', 'fold_change_comparison')

# D: CD276 is the one marker that separates the subgroups in both directions, so its
# two q-values are annotated onto the panel.
pg = nbutils.find_col(X, gene_dict, 'CD276')
fig, counts = suppl.figS4_bio_box(prot_df, meta_df, pg, 'CD276',
                                  res_epi.set_index('Protein').loc[pg, 'qValue'],
                                  res_nonepi.set_index('Protein').loc[pg, 'qValue'])
save_panel(fig, FIG, 'D', 'CD276_by_subgroup')
print('   ', counts)

save_panel(suppl.figS4_network(G, comms, pos, dom_param, qmap, terms),
           FIG, 'E', 'coexpression_network')

# F before G: the builders carry those letters by default and the manuscript orders them
# that way -- adjustment first, then the variance partition.
fig, n_lost = suppl.figS4_crude_vs_adjusted(conf)
save_panel(fig, FIG, 'F', 'crude_vs_adjusted')
print(f'   {n_lost}/{len(conf)} proteins lose malignancy significance after adjustment')

fig, order = suppl.figS4_confounding(conf, cov_colors)
save_panel(fig, FIG, 'G', 'confounding_eta2')
for name in order:
    s = conf.loc[conf['top_covariate'] == name, 'top_cov_eta2']
    print(f'   {name:<10} median {s.median():.4f}  '
          f'IQR {s.quantile(.25):.4f}-{s.quantile(.75):.4f}  n={len(s)}')

# H-J: single proteins against the covariate that drives them, to show the effect is
# smooth and monotone rather than an artefact of the grouping.
for gene, cov_col, xlabel, letter, seed in LOWESS_PANELS:
    save_panel(suppl.figS4_lowess(X, meta_df, gene_dict, gene, cov_col, xlabel, letter,
                                  seed=seed),
               FIG, letter, f'{gene}_vs_{xlabel.lower()}')

print('\nSupplementary Figure S4 panels complete.')
