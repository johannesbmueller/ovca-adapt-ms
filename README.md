# Plasma proteomics with ADAPT-MS for classification of adnexal masses

Analysis code for the study *"Differentiating benign from malignant adnexal masses by
biomarker-agnostic plasma proteomics using adaptive machine learning"* (Müller-Reif, Ackroyd
et al.).

ADAPT-MS (Adaptive Diagnostic Architecture for Personalized Testing by Mass Spectrometry)
retrains an ElasticNet logistic-regression model on the proteins actually measured in each
individual plasma sample, enabling panel-free classification directly from discovery-mode mass
spectrometry. The general method is at [johannesbmueller/ADAPT-MS](https://github.com/johannesbmueller/ADAPT-MS);
this repository holds the analysis of the adnexal-mass study.

## What is here, and what is not

**Here:** all analysis code, and the analysis notebooks **already executed**, with every table
and figure panel of the paper visible in the output cells. The notebooks render directly on
GitHub.

**Not here:** no data of any kind. Patient metadata, mass-spectrometry results and per-sample
classifier predictions are withheld to protect patient confidentiality, as described in the
data sharing statement of the publication. Without the data the notebooks can be read but not
re-run; see [Reproducing the analysis](#reproducing-the-analysis).

## Notebooks

| Notebook | Content |
|------|---------|
| [`00_data_preparation`](notebooks/00_data_preparation.ipynb) | Inputs, alignment and exclusions, cohort composition, label pooling, covariate coverage, missingness |
| [`01_figure2_discovery`](notebooks/01_figure2_discovery.ipynb) | Figure 2 A–H: ANOVA heatmap, volcano plots, fold-change comparison, marker proteins |
| [`02_covariate_structure`](notebooks/02_covariate_structure.ipynb) | Supplementary Figure S4 A–J: histological lineages, co-expression network, covariate structure and confounding |
| [`03_run_adaptms`](notebooks/03_run_adaptms.ipynb) | Trains and runs both ADAPT-MS configurations (Basic and Sequential) from scratch |
| [`04_ml_figures`](notebooks/04_ml_figures.ipynb) | Figure 3 A–F (classification performance), Figure 4 A–C (case mix and cohort AUC), Figure 5 A–G (integration with O-RADS ultrasound and single biomarkers), Figure 6 A–B (clinical characteristics of false calls) |
| [`05_tables`](notebooks/05_tables.ipynb) | Table 1, Supplementary Table 1 (cohorts and histology), Supplementary Table 2 (performance by method and cohort) |
| [`06_supplements`](notebooks/06_supplements.ipynb) | Supplementary Figures S1–S11, panel by panel, in citation order (S5 site recalibration, S6 subgroups and case mix, S7 feature count, S11 clinical utility) |

Each panel of each figure is drawn in its own cell. Throughout, **1 = malignant** and every
score is the predicted probability of malignancy. The published figure set is
`OVCA_SET=recal`: the headline classifier is **the ADAPT-MS classifier** — the Basic configuration (top-N 100); the paper and every figure label call it simply "ADAPT-MS". The notebooks set
it themselves, and [`PIPELINE.md`](PIPELINE.md) section 6 lists the run order.

## Repository layout
```
ovca-adapt-ms/
├── notebooks/             # the executed analysis notebooks (above)
├── utils/                 # the functions the notebooks and scripts import
│   ├── SequentialOvCaClassifierV2.py   # the ADAPT-MS classifier (Basic and Sequential)
│   ├── nbutils.py             # analysis: one *_inputs function per figure, tables, checks
│   ├── panels.py              # drawing: main-figure panels
│   ├── panels_suppl.py        # drawing: supplementary-figure panels
│   ├── table_builders.py      # Table 1 / Supplementary Table 1 construction and Excel export
│   ├── paper_utils.py         # data loaders, palette, statistics helpers
│   ├── recalibration.py, recal_panels.py   # sequential site recalibration (S5)
│   ├── exactfig.py, aispec.py # final-layout page drawing (src/exact/)
│   ├── contamination_panels.py, variant_utils.py
├── src/                   # one script per pipeline step, named by what it produces:
│                          #   prep_*  metadata alignment     model_*  classifier runs
│                          #   fig0N_* main Figure N          figSNN_* Supplementary Figure SNN
│                          #   tab*    tables                 stats_*  supporting statistics
│   └── exact/             # each figure page at its published size and layout
├── config.py              # every path, relative to the repository
├── data/README.md         # the expected input files (data themselves not distributed)
├── PIPELINE.md            # run order of the scripts
└── requirements.txt       # exact package versions (Python 3.12.11)
```

There is exactly one implementation of every analysis and panel: `utils/nbutils.py` prepares
the inputs and `utils/panels.py` / `utils/panels_suppl.py` draw them. A `src/` script is a short
driver that saves the panels to disk; a notebook cell makes the same call and shows the result.
`src/exact/` draws each page at its published layout. The final figures were finished by hand in Illustrator.

## Reproducing the analysis

The data are available from the authors on request under the conditions in the data sharing
statement of the publication. With the data:

1. Place the input files under `data/` as described in [`data/README.md`](data/README.md);
   every path resolves through [`config.py`](config.py).
2. With Python 3.12, `pip install -r requirements.txt` (the exact versions used for the paper),
   plus a Jupyter front end such as `pip install jupyterlab`.
3. Run the notebooks in order, or the scripts in the order given in [`PIPELINE.md`](PIPELINE.md).

ADAPT-MS uses fixed seeds for feature selection and model fitting. The Basic configuration
scores every sample independently and reproduces the published predictions exactly. The
Sequential configuration (default figure set, kept for reference) adds each scored sample to the training set before scoring the next,
so its predictions also depend on the order in which the samples of a cohort are processed;
the order of the published run is supplied together with the data.

## License

Code: MIT (see [`LICENSE`](LICENSE)). No data are distributed in this repository.
