"""Supplementary Figure S1 -- batch-correction quality control by PCA.

The same projection is shown before and after ComBat, coloured three ways, then three
marker proteins on the corrected projection:

  A-C  uncorrected proteome, by diagnostic category / acquisition time / plate and batch
  D-F  ComBat-corrected proteome, the same three colourings
  G-I  corrected projection coloured by CRP, FGG and CD96 intensity

The point of A-F is that plate and acquisition structure dominates before correction and
disappears after it, while the diagnostic separation survives. G-I show that the structure
that remains tracks biology -- inflammation, coagulation, lymphocyte content -- rather than
batch.

All nine views share one KNN-imputation and one PCA fit per matrix.

Each panel is drawn by the builder in `utils/panels_suppl.py` that the notebook calls, and
is saved on its own -- the figures in the paper were assembled from these panels.

Reads
  discovery aligned tables; config.DISCOVERY_PROT_UNCORRECTED

Writes
  config.PANELS/SupplFigureS01/{A..I}_*.{svg,pdf,png}
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import (set_lancet_style, save_panel, load_discovery_data,
                               CATEGORY_ORDER)
from utils import nbutils

warnings.filterwarnings('ignore')
set_lancet_style()

FIG = 'SupplFigureS01'
# Three proteins that explain most of the spread remaining after correction.
MARKER_PANELS = [('CRP', 'G'), ('FGG', 'H'), ('CD96', 'I')]

prot_df, meta_df, gene_dict = load_discovery_data()
# Analysis set only: the four diagnostic categories (n=1,022 of the 1,061 measured runs).
# High-risk / excluded / surveillance samples are never analysed, so they are left out of
# the PCA, the session counts and the marker panels as well.
keep = meta_df['Sample category'].isin(CATEGORY_ORDER)
prot_df, meta_df = prot_df.loc[keep], meta_df.loc[keep]
print(f'{prot_df.shape[0]} samples x {prot_df.shape[1]} protein groups')

# Returns an object holding both projections plus the plate -> ComBat-batch map and the
# acquisition dates parsed out of the run names.
pca = nbutils.figS1_pca(prot_df, meta_df, gene_dict, config.DISCOVERY_PROT_UNCORRECTED)

print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')
for which, letters in [('uncorrected', 'ABC'), ('corrected', 'DEF')]:
    save_panel(pca.by_category(which, letters[0]), FIG, letters[0], f'{which}_by_category')
    save_panel(pca.by_time(which, letters[1]),     FIG, letters[1], f'{which}_by_acquisition')
    save_panel(pca.by_plate(which, letters[2]),    FIG, letters[2], f'{which}_by_plate')

for gene, letter in MARKER_PANELS:
    save_panel(pca.by_protein(gene, letter), FIG, letter, f'corrected_by_{gene}')

print('\nSupplementary Figure S1 panels complete.')
