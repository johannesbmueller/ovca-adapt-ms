# Pipeline: run order

Run order of every step that produces a figure, table or intermediate result of the paper.
All paths resolve through [`config.py`](config.py); run the scripts from `src/`. The notebooks
in `notebooks/` walk through the same analysis and call the same functions — see
[`README.md`](README.md).

**Published figure set.** The paper is built with `OVCA_SET=recal` (section 6): the headline
classifier is the Basic configuration (top-N 100), called simply **the ADAPT-MS classifier**
in the paper and in every figure label, and every output goes to a `*_recal` folder. The
default set (no `OVCA_SET`) is the earlier Sequential-oracle analysis and is kept for
reference; sections 2–5 describe it, and section 6 lists what is rerun for the paper.

## Changes 2026-12-30 (Nature Communications submission, co-author round)

* Germline carrier status (BRCA1/2, Lynch) removed everywhere: Table 1 (`tab1_word_summary.py`,
  `utils/table_builders.py`), Figure 6 (`fig06_false_call_odds.py`) and Supplementary Figure S6,
  whose carrier panel was dropped; S6 is now A-D subgroups + E-F case mix. The subgroup cache
  still carries the carrier rows; they are simply not drawn.
* Figure 3A: schematic from `manuscript/figures/Figure3_a.ai` (no Sequential box); 3D shows counts.
* Figure 5: "Proxy-ROMA (prot.)" relabelled "Proteomic ROMA-like".
* Supplementary Figure S2: discovery restricted to the 1,022 analysed samples (was 1,061).
* Supplementary Figure S5: in-figure method note removed; panel D split into malignant / benign
  sub-axes so that colour encodes only raw vs recalibrated; four colours in G.
* New `src/tab_suppl_data1_protein_matrix.py`: Supplementary Data 1, de-identified protein
  matrix (3,859 protein groups x 1,638 samples) and minimal metadata on shared sample numbers;
  written to `config.TABLES` (gitignored, patient-level).

## 0. Inputs
- Clinical metadata exported from the study database (diagnostic category, histology, O-RADS,
  clinical covariates), merged into one table by `prep_01_merge_redcap_exports.py`.
- Discovery-cohort proteomics (`config.DISCOVERY_PROT`) and one protein matrix per validation
  sample from single-sample searches.

The expected files are listed in [`data/README.md`](data/README.md).

## 1. Metadata alignment → `data/curated/aligned_metadata/`
```bash
python src/prep_01_merge_redcap_exports.py  # merged clinical metadata
python src/prep_02_align_metadata.py        # -> OvCa_{cohort}_{metadata,prot}_aligned.txt
```
`prep_02_align_metadata.py` matches runs to patients and applies the exclusions described in
the Methods: minimal residual disease / chemotherapy-response samples, samples marked for
exclusion, and gynecologic cancers without ovarian involvement. The last filter is applied again
on every load (`paper_utils.EXCLUDE_SUBCATEGORIES`).

Cohort order for the sequential configuration, set as `COHORTS` in every classifier and figure
script: **Val1 → Val2 → Val3 → Val4 → ValRP**.

Sample numbers: discovery 1062 (binary training set 485); classifiable validation samples
Val1 131, Val2 42, Val3 82, Val4 172, ValRP 196 — 623 in total.

## 2. Classifier runs → `results/caches/`
```bash
python src/model_01_feature_count_sweep.py   # Basic + Sequential over top-N 5..200
python src/model_02_adaptms_plus_orads.py    # proteomics + O-RADS (Figure 5)
python src/model_03_proxy_roma_baseline.py   # proteome-derived ROMA-like baseline (Figure 5)
python src/model_04_feature_usage.py         # feature usage (Figure 3 E/F)
python src/model_05_confounding_table.py     # confounding table (Supplementary Figure S4 F/G)
```
Feature selection omits missing values (never zero-fills) and KNN-imputes only inside each
training submatrix — **no validation sample is ever imputed**. The two configurations reported
in the paper are taken from the feature-count grid:

| Configuration | Top-N | Cache |
|---|---|---|
| Sequential | 150 (`config.TOPN_SEQUENTIAL`) | `ADAPT_MS_EN_Sequential_results.pkl` |
| Basic | 100 (`config.TOPN_BASIC`) | `ADAPT_MS_EN_Basic_results.pkl` |

Main results, five validation cohorts: Sequential random-effects summary AUC **0.845** (95% CI
0.812–0.877, I²=0%; Val1 0.856 / Val2 0.827 / Val3 0.832 / Val4 0.843 / ValRP 0.846);
Basic 0.835 (I²=31%). Proteomics + O-RADS 0.922 on the O-RADS subset.

Figure 3 and Supplementary Table 2 report a **DerSimonian-Laird random-effects** summary with
I², not a pooled AUC: pooling inflates discrimination through between-cohort differences in
score level and prevalence (+0.036 for the sequential configuration). Figure 5 (O-RADS) is
pooled — it is a subset analysis, not a cross-cohort comparison.

## 3. Main figures and tables
```bash
python src/fig02_discovery_proteome.py    # Figure 2  discovery proteome (A-H)
python src/fig03_classification.py        # Figure 3  ADAPT-MS performance (A-F)
python src/fig05_case_mix.py              # Figure 4  case mix vs cohort AUC (A-C); also Supplementary Figure S6 E-F
python src/fig04_orads_integration.py     # Figure 5  integration with O-RADS (A-G; Figure 4 before 2026-12-22)
python src/tab1_baseline.py               # Table 1 per cohort
python src/tab1_word_summary.py           # Table 1 (csv, html, xlsx)
python src/tab_all_results.py             # per-sample classification results
python src/tab_suppl_cohort_histology.py  # Supplementary Table 1  cohorts and histology
python src/tab_suppl_performance.py       # Supplementary Table 2  performance by method and cohort
```
Figure 1 is a schematic of the study design and is not generated by code.

## 4. Supplementary figures S1–S11
Supplementary figures are numbered in their order of citation in the manuscript (renumbered
2026-12-22), and every generator is named for the figure it produces. Each script writes its
panels to `<config.PANELS>/SupplFigureSNN/`; the page at its published layout comes from
`src/exact/figSNN.py` (written to `config.FIGURES_OUT/Supplementary_Figure_SNN`). The curated
Illustrator files in `manuscript/supplement/` keep their ORIGINAL numbers (the `exact` modules
name the .ai they replicate).

| Fig | Content | Scripts | Curated .ai |
|-----|---------|---------|-------------|
| S1 | Batch-correction QC by PCA (A–I) | `figS01_batch_qc.py`, `exact/figS01.py` | S01 |
| S2 | Protein IDs per sample and their overlap (A–B) | `figS02_protein_ids.py`, `exact/figS02.py` | S02 |
| S3 | GO enrichment of the ANOVA clusters (A) | `figS03_cluster_enrichment.py`, `exact/figS03.py` | S03 |
| S4 | Biological subgroups and metadata structure (A–J) | `figS04_covariate_structure.py`, `exact/figS04.py` | S04 |
| S5 | Sequential site recalibration (A–G), supplementary calibration analysis | `figS05_site_recalibration.py` (drawers in `utils/recal_panels.py`; model `model_10_sequential_recalibration.py`; recal set only) | — |
| S6 | Subgroup robustness (A–D); malignant and benign case mix per cohort (E–F) | `model_08_subgroup_aucs.py`, `figS06_subgroups_case_mix.py` (A–D), `fig05_case_mix.py` (E–F), `exact/figS06.py` | S11 |
| S7 | Feature count: AUC all malignant (A) and epithelial carcinoma vs benign (B), ROC discovery CV / validation / epithelial validation (C–E), sensitivity, specificity, PPV, NPV (F–I); the discovery CV motivates the 100 features, the validation curves are exploratory | `stats_discovery_cv_topn.py`, `figS07_feature_count.py`, `exact/figS07.py` | — |
| S8 | Per-sample detail + single-protein comparators (A–G) | `figS08_single_protein.py`, `exact/figS08.py` | S08 |
| S9 | Prediction score vs clinical covariates (A–H) | `model_07_confounding_score.py`, `figS09_covariate_vs_prediction.py`, `exact/figS09.py` | S06 |
| S10 | Prediction score vs technical sample quality (A–J) | `figS10_techqc_vs_prediction.py`, `exact/figS10.py` | S07 |
| S11 | Clinical utility, ADAPT-MS (A–C) and ADAPT-MS + O-RADS (D–F); feature availability (G) | `figS11_clinical_utility.py` (A–C), `figS11_clinical_utility_orads.py` (D–G), `exact/figS11.py` (+ helper `exact/figS11_orads.py`) | S09 + S10 |

```bash
python src/figS01_batch_qc.py
python src/figS02_protein_ids.py
python src/figS03_cluster_enrichment.py
python src/figS04_covariate_structure.py
# S5 exists only in the recal set (section 6)
python src/model_08_subgroup_aucs.py         # subgroup AUCs, read by S6 A-D
python src/figS06_subgroups_case_mix.py      # S6 A-D (E-F come from fig05_case_mix.py)
python src/stats_discovery_cv_topn.py        # discovery 5-fold CV per feature count, read by S7
python src/figS07_feature_count.py
python src/figS08_single_protein.py
python src/model_07_confounding_score.py     # per-sample confounding score, read by S9
python src/figS09_covariate_vs_prediction.py
python src/figS10_techqc_vs_prediction.py
python src/figS11_clinical_utility.py
python src/figS11_clinical_utility_orads.py
```
S1–S4 (and Figure 2) are discovery-only: their enrichment, STRING-module and confounding caches
are read from `config.DISCOVERY_CACHES` (`results/caches`) in both figure sets, so a recal run
never re-queries Enrichr or STRING.

## 4b. Notebook inputs
```bash
OVCA_SET=recal python src/export_notebook_inputs.py
```
Writes de-identified prediction tables under `results/predictions_recal/` (`results/predictions/`
without `OVCA_SET`), which the notebooks read
when present. Like the caches, they are per-sample and are not distributed. Re-run after
regenerating a classifier cache.

## 5. Output
Every figure script writes **one file per panel** to
`results/panels/<figure>/<letter>_<name>.{svg,pdf,png}`; the figures in the paper were assembled
from these panels. Panel letters match the paper.

| Folder | Panels |
|---|---|
| `Figure2` … `Figure5` | 8, 6, 3, 7 |
| `SupplFigureS01` … `SupplFigureS11` | 9, 2, 1, 10, 7, 7, 9, 7, 8, 10, 7 |

## Supporting analyses
Not figures in the paper, but cited in the text or used for a methodological decision:

| Script | What it answers |
|---|---|
| `stats_random_effects.py` | random-effects summary for every method |
| `stats_pooled_vs_mean.py` | how much pooling inflates the AUC (the +0.036) |
| `stats_static_classifier.py` | one fixed ElasticNet vs per-sample refit |
| `stats_discovery_cv.py` | discovery cross-validation curve for Figure 3B |
| `stats_disc_vs_val.py` | discovery-vs-validation AUC comparison |
| `model_06_alternative_variants.py` | sensitivity analyses via `OVCA_VARIANT`: benign vs malignant without metastases to the ovary (`noMtO`), and a covariate-homogeneous subgroup (`covfilt`) |

## Shared modules
| Module | Contents |
|---|---|
| `utils/SequentialOvCaClassifierV2.py` | the ADAPT-MS classifier (Basic and Sequential) |
| `utils/nbutils.py` | analysis: one `*_inputs` function per figure, tables, checks |
| `utils/panels.py` | panel drawing for the main figures |
| `utils/panels_suppl.py` | panel drawing for the supplementary figures |
| `utils/table_builders.py` | Table 1 / Supplementary Table 1 construction and Excel export |
| `utils/paper_utils.py` | data loaders, palette, plotting and statistics helpers (DeLong, random effects) |
| `utils/contamination_panels.py` | erythrocyte / platelet / PBMC / coagulation marker panels (S10) |
| `utils/variant_utils.py` | sample filters for the sensitivity analyses |

## 6. Published figure set: the ADAPT-MS classifier (`OVCA_SET=recal`)
Discrimination is reported for **the ADAPT-MS classifier** (the Basic configuration, top-N
100; displayed as "ADAPT-MS") everywhere. A **sequential site recalibration** of its output is a
supplementary calibration analysis only (Supplementary Figure S5). Every output goes to a
`*_recal` sibling (`results/caches_recal`, `results/panels_recal`, `results/tables_recal`,
`results/predictions_recal`, `manuscript/figures_recal`), so the two sets never overwrite each
other. In the primary cache slot, `caches_recal/ADAPT_MS_EN_Sequential_results.pkl` holds the
raw Basic-mode output (the file name is kept so every script reads it unchanged). The
recalibrated stream is `ADAPT_MS_EN_Recalibrated_results.pkl`. It is read only by S5 and by the
labelled comparison row ("ADAPT-MS, recalibrated") of Supplementary Table 2
(`config.SECOND_CONFIG`).

Headline numbers: random-effects summary AUC **0.873** (95% CI 0.799–0.946, I² 79%) over the
five validation cohorts (pooled 0.863). Proteomics + O-RADS 0.879 against O-RADS alone 0.849
(n=156). Discovery CV against validation: difference −0.006 (random effects, p=0.89).

Recalibration method (`utils/recalibration.py`, `model_10_sequential_recalibration.py`):
1. global temperature fixed before deployment = calibration slope of the discovery 5-fold CV (0.85);
2. per site, one logit offset re-estimated before every sample (MAP), prior N(mu, tau^2) from
   the *other* sites (empirical Bayes, leave-one-site-out);
3. labels only for patients referred to surgery (recalibrated risk above the 95%-sensitivity
   cutoff inherited from the other sites), arriving 20 samples late;
4. proteomics + O-RADS: same temperature; prior mean = the proteomics stream's current site
   offset (sd 1); O-RADS 4-5 counts as referred.

```bash
export OVCA_SET=recal
python src/model_02_adaptms_plus_orads.py        # Basic mode (no appending), top-N 100
python src/model_10_sequential_recalibration.py  # seeds caches_recal, recalibrates
python src/model_04_feature_usage.py
python src/fig03_classification.py;  python src/exact/fig3.py      # Figure 3
python src/fig05_case_mix.py                     # Figure 4  case mix vs cohort AUC (A-C); also S6 E-F panels
python src/fig04_orads_integration.py; python src/exact/fig4.py    # Figure 5  integration with O-RADS (A-G)
python src/fig06_false_call_odds.py              # Figure 6  clinical characteristics of false calls (A-B)
python src/figS05_site_recalibration.py                              # S5 (A-G), panels + page
python src/model_08_subgroup_aucs.py
python src/figS06_subgroups_case_mix.py;      python src/exact/figS06.py   # S6 (A-F)
python src/stats_discovery_cv_topn.py         # discovery 5-fold CV per feature count
python src/figS07_feature_count.py;           python src/exact/figS07.py   # S7 (A-I)
python src/figS08_single_protein.py;          python src/exact/figS08.py   # S8
python src/model_07_confounding_score.py
python src/figS09_covariate_vs_prediction.py; python src/exact/figS09.py   # S9
python src/figS10_techqc_vs_prediction.py;    python src/exact/figS10.py   # S10
python src/figS11_clinical_utility.py         # S11 A-C
python src/figS11_clinical_utility_orads.py   # S11 D-G
python src/exact/figS11.py                    # S11 page: three panels per row, G below
python src/stats_random_effects.py; python src/stats_disc_vs_val.py; python src/stats_pooled_vs_mean.py
python src/tab1_word_summary.py; python src/tab_suppl_performance.py; python src/tab_all_results.py
python src/export_notebook_inputs.py
```
Figures 2 and S1–S4 do not depend on the primary classifier and come from the default set.
Figure 3 panel A (the schematic) is taken from the paper's .ai file. The main-figure generators
`fig04_orads_integration.py` / `exact/fig4.py` (Figure 5) and `fig05_case_mix.py` (Figure 4)
keep their file names from before the case-mix figure was moved ahead of the O-RADS figure on
2026-12-22; their outputs carry the current numbers.

`fig06_false_call_odds.py` also needs INTERNAL record-level annotation exports (pathology free
text, family history, analyte; `config.ANNOT_*`, see `data/README.md`). These are not
distributed. It writes an aggregate odds-ratio table (`caches_recal/figure6_error_odds.tsv`,
no per-sample rows), which notebook 04 reads.

### Cache names
Cache and data files keep their historical names when a figure is renumbered (for example
`figS5_feature_count_epithelial.tsv` for S7, `figureS7_subgroup_aucs.tsv` for S6,
`figure5_casemix_*.tsv` for Figure 4, `figure3_confounding.tsv` for S4).
