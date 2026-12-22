"""
Central path configuration for the OvCa ADAPT-MS repository.

All repository-internal paths are derived from this file's location, so the repo
is relocatable. External raw-data locations (patient clinical data and raw
DIA-NN outputs) are NOT distributed with this repository (see data/README.md);
set the placeholders at the bottom to reproduce the processing steps from raw.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def rel(path):
    """Path relative to the repository root, for printing (falls back to the path as given)."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)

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
# Discovery-only caches (Figure 2, Supplementary Figures S1-S4: enrichment, STRING modules,
# confounding table). These figures do not depend on the classifier, so this path does NOT
# move with OVCA_SET -- a recal run reads the same caches and never re-queries Enrichr/STRING.
DISCOVERY_CACHES = RESULTS / 'caches'
# One file per subpanel, grouped by figure; the figures in the paper were assembled
# from these panels.
PANELS           = RESULTS / 'panels'
# Figures that are not manuscript panels: diagnostics and supporting analyses.
DIAGNOSTICS      = RESULTS / 'diagnostics'
# Manuscript files (not distributed with the code).
MANUSCRIPT       = REPO_ROOT / 'manuscript'
FIGURES          = MANUSCRIPT / 'figures'      # figure files, incl. the Figure 3A schematic
SUPPLEMENT       = MANUSCRIPT / 'supplement'   # curated Supplementary_Figure_S01..S11.ai (original numbering)
TABLES           = MANUSCRIPT / 'tables'       # Table1 (+ per-cohort)
# A re-analysis can write its tables elsewhere, leaving the manuscript's copies untouched.
import os as _os
if _os.environ.get('OVCA_TABLES_DIR'):
    TABLES = Path(_os.environ['OVCA_TABLES_DIR'])
    TABLES.mkdir(parents=True, exist_ok=True)

# --- Headline classifier settings -----------------------------------------------
# Relaxed-feature-list size (top-N per split) of the two ADAPT-MS configurations. Read
# from the feature-count sweep (model_01): both lie on the AUC plateau from ~75 features.
TOPN_BASIC = 100
TOPN_SEQUENTIAL = 150

# De-identified prediction tables (export_notebook_inputs.py); the notebooks read these.
PREDICTIONS = RESULTS / 'predictions'
# Final-layout figures drawn by src/exact/ (never the curated .ai files in FIGURES).
FIGURES_OUT = MANUSCRIPT / 'figures_updated'

# --- Figure set -----------------------------------------------------------------
# Default set: the earlier analysis with ADAPT-MS Sequential (oracle) as primary configuration,
# kept for reference. OVCA_SET=recal is the published set: it rebuilds every figure from the
# Basic-mode classifier -- called simply "the ADAPT-MS classifier" in the paper and in every
# figure label -- with a sequential logit-shift recalibration of its output as a supplementary
# analysis (model_10_sequential_recalibration.py): discrimination is the classifier's own,
# the recalibration only moves the probability scale per site. Every path that
# a figure, table or derived cache is written to moves to a *_recal sibling, so the two
# sets never overwrite each other. Run model_02 and model_10 first (see PIPELINE.md).
FIGURE_SET = _os.environ.get('OVCA_SET', '').strip()
PRIMARY_MODE = 'oracle'                    # discovery-CV mode shown with the primary curve
PRIMARY_TOPN = TOPN_SEQUENTIAL
PRIMARY_LABEL = 'ADAPT-MS Sequential (oracle)'
PRIMARY_SHORT = 'Seq.'
PRIMARY_NAME = 'Sequential'
if FIGURE_SET == 'recal':
    CACHES = RESULTS / 'caches_recal'
    PANELS = RESULTS / 'panels_recal'
    DIAGNOSTICS = RESULTS / 'diagnostics_recal'
    PREDICTIONS = RESULTS / 'predictions_recal'
    FIGURES_OUT = MANUSCRIPT / 'figures_recal'
    if not _os.environ.get('OVCA_TABLES_DIR'):
        TABLES = RESULTS / 'tables_recal'
    PRIMARY_MODE = 'basic'
    PRIMARY_TOPN = TOPN_BASIC
    # 2026-12-17: the primary slot (ADAPT_MS_EN_Sequential_results.pkl) holds the Basic-mode
    # classifier; the recalibrated stream is ADAPT_MS_EN_Recalibrated_results.pkl and appears
    # only where the recalibration itself is examined (Supplementary Figure S5, and as a
    # labelled comparison row in tables). Displayed as plain "ADAPT-MS" (2026-12-22).
    PRIMARY_LABEL = 'ADAPT-MS'
    PRIMARY_SHORT = 'ADAPT-MS'
    PRIMARY_NAME = 'ADAPT-MS'
elif FIGURE_SET:
    raise ValueError(f'unknown OVCA_SET {FIGURE_SET!r} (expected "" or "recal")')

# Second configuration in the method-comparison tables (label, cache file)
SECOND_CONFIG = (('ADAPT-MS, recalibrated', 'ADAPT_MS_EN_Recalibrated_results.pkl')
                 if FIGURE_SET == 'recal' else ('ADAPT-MS Basic', 'ADAPT_MS_EN_Basic_results.pkl'))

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
# contamination indices in Supplementary Figure S10. Obtain per data/README.md.
CONTAMINATION_PANELS = DATA_RAW / '44321_2025_309_MOESM7_ESM.xlsx'
# INTERNAL Record-ID-level annotation exports used only by Figure 6 (fig06_false_call_odds.py):
# discovery pathology free text + protocol deviations, family history, analyte. Not distributed;
# override each location with the environment variable named in the call (see data/README.md).
_ann = lambda env, name: Path(_os.environ.get(env, DATA_RAW / 'annotations' / name))
ANNOT_SERRF_UCHICAGO     = _ann('OVCA_ANNOT_SERRF', 'serrf_uchicago_cohort.xlsx')
ANNOT_FAMILY_HISTORY     = [_ann('OVCA_ANNOT_FAMILY_1', 'clinical_export_2024-09.xlsx'),
                            _ann('OVCA_ANNOT_FAMILY_2', 'clinical_export_2025-01.csv')]
ANNOT_FAMILY_HISTORY_LAB = _ann('OVCA_ANNOT_FAMILY_LAB', 'clinical_export_2025-02.csv')
ANNOT_ANALYTE            = _ann('OVCA_ANNOT_ANALYTE', 'complete_metadata_analyte.csv')
VALIDATION_DIRS     = {c: DATA_RAW / 'diann' / c
                       for c in ('Val1', 'Val2', 'Val3', 'Val4', 'ValRP')}
# ValRP (external Roswell Park cohort) does not come through RedCap: its sample categories
# live in the site's own spreadsheet, matched to runs via a plate/well list. Without both,
# _align_metadata.py skips ValRP and builds only four validation cohorts.
VALRP_METADATA_XLSX = DATA_RAW / 'redcap' / 'valrp_sample_categories.xlsx'
VALRP_RAW_FILES_CSV = DATA_RAW / 'redcap' / 'valrp_raw_files.csv'
