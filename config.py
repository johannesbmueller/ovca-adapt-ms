"""
Central path configuration for the OvCa ADAPT-MS repository.

All repository-internal paths are derived from this file's location, so the repo
is relocatable. External raw-data locations (patient clinical data and raw
DIA-NN outputs) are NOT distributed with this repository (see data/README.md);
set the placeholders at the bottom to reproduce the processing steps from raw.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# --- repo-internal (present in the repository) ---
UTILS            = REPO_ROOT / 'utils'
SRC              = REPO_ROOT / 'src'
NOTEBOOKS        = REPO_ROOT / 'notebooks'
DATA             = REPO_ROOT / 'data'
DATA_RAW         = DATA / 'raw'            # gitignored; obtain per data/README.md
DATA_CURATED     = DATA / 'curated'        # gitignored; produced by step 00
ALIGNED_METADATA = DATA_CURATED / 'aligned_metadata'
RESULTS          = REPO_ROOT / 'results'
CACHES           = RESULTS / 'caches'      # gitignored; per-sample prediction caches
# One file per subpanel, grouped by figure; the figures in the paper were assembled
# from these panels.
PANELS           = RESULTS / 'panels'
# Figures that are not manuscript panels: diagnostics and supporting analyses.
DIAGNOSTICS      = RESULTS / 'diagnostics'
# Manuscript files (not distributed with the code).
MANUSCRIPT       = REPO_ROOT / 'manuscript'
FIGURES          = MANUSCRIPT / 'figures'      # figure files, incl. the Figure 3A schematic
SUPPLEMENT       = MANUSCRIPT / 'supplement'   # Supplementary_Figure_S01..S11
TABLES           = MANUSCRIPT / 'tables'       # Table1 (+ per-cohort)

# --- Data-table locations -------------------------------------------------------
# Git-ignored (patient-level and large). Obtain them per data/README.md and place them
# at these paths; every script and notebook reads them through this module, so nothing
# else needs editing.
REDCAP_EXPORT       = DATA_RAW / 'redcap' / 'clinical_metadata_merged.csv'
DISCOVERY_PROT      = DATA_RAW / 'discovery' / 'OvCa_discovery_filtered_final_prot_20251128.txt'
DISCOVERY_PROT_UNCORRECTED = DATA_RAW / 'discovery' / 'OvCa_discovery_filtered_final_prot_uncorrected_20251128.txt'
DISCOVERY_META      = DATA_RAW / 'discovery' / 'OvCa_discovery_filtered_final_metadata_20251128.txt'
RAW_PG_MATRIX       = DATA_RAW / 'diann' / 'report.pg_matrix.tsv'   # full-study, gene mapping
# Published plasma-QC marker panels (platelet / erythrocyte / PBMC sheets), used for the
# contamination indices in Supplementary Figure S7. Obtain per data/README.md.
CONTAMINATION_PANELS = DATA_RAW / '44321_2025_309_MOESM7_ESM.xlsx'
VALIDATION_DIRS     = {c: DATA_RAW / 'diann' / c
                       for c in ('Val1', 'Val2', 'Val3', 'Val4', 'ValRP')}
# ValRP (external Roswell Park cohort) does not come through RedCap: its sample categories
# live in the site's own spreadsheet, matched to runs via a plate/well list. Without both,
# _align_metadata.py skips ValRP and builds only four validation cohorts.
VALRP_METADATA_XLSX = DATA_RAW / 'redcap' / 'valrp_sample_categories.xlsx'
VALRP_RAW_FILES_CSV = DATA_RAW / 'redcap' / 'valrp_raw_files.csv'
