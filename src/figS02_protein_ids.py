"""Supplementary Figure S2 -- protein identifications per sample and their overlap.

  A  protein groups identified per sample, by cohort
  B  UpSet view of which cohorts share which protein groups

The two cohort groups were searched differently, and the figure makes that explicit:

  DISCOVERY   two-step search -- a library-free DIA-NN search of the whole set, then a
              re-search against the project spectral library built from it, so it benefits
              from cross-run evidence and match-between-runs.
  VALIDATION  each sample searched INDIVIDUALLY against that library -- the single-sample
              deployment scenario ADAPT-MS is built for, with no cross-sample information.

That difference is why validation samples identify fewer protein groups per run, and it is
exactly why the classifier has to tolerate a variable, sample-specific feature space
instead of assuming a fixed panel.

Counting: discovery uses the working analysis matrix (after the per-run QC and the
protein-group completeness filter), validation the per-sample search output.

Needs the raw DIA-NN outputs; without them the script reports that and stops.

Reads
  discovery aligned tables; config.VALIDATION_DIRS (per-sample *.pg_matrix.tsv)

Writes
  config.PANELS/SupplFigureS02/{A,B}_*.{svg,pdf,png}
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import set_lancet_style, save_panel, load_discovery_data
from utils import panels_suppl as suppl, nbutils

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS02'
COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

prot_df, meta_df, gene_dict = load_discovery_data()
# the 1,022 analysed discovery samples (the matrix also carries 39 high-risk / excluded /
# surveillance samples that are not analysed; fixed 2026-12-30, was n=1061)
_keep = meta_df['pooled_category'].isin(['Healthy control', 'Benign adnexal mass', 'Malignant'])
prot_df = prot_df.loc[_keep[_keep].index]

# Counts per sample and the cohort intersection pattern, in one pass over the raw outputs.
s2 = nbutils.figS2_inputs(prot_df, COHORTS, config.VALIDATION_DIRS)
if s2 is None:
    print('raw DIA-NN per-sample outputs unavailable - see data/README.md')
    sys.exit(0)

print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')
save_panel(suppl.figS2_ids_per_sample(s2['df'], s2['order']),
           FIG, 'A', 'ids_per_sample')
save_panel(suppl.figS2_upset(s2['top_int'], s2['keys'], s2['distinct_pg'],
                             s2['n_patterns'], s2['n_core'], s2['n_union']),
           FIG, 'B', 'cohort_overlap_upset')

print('\nSupplementary Figure S2 panels complete.')
