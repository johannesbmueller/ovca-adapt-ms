# Data

No data are distributed with this repository. This folder documents the inputs the code
expects; every path is declared in [`../config.py`](../config.py), so placing the files there
(under the names set in `config.py`) is the only setup step.

## Layout

```
data/
├── raw/
│   ├── redcap/        clinical metadata exported from the study database (REDCap): diagnostic
│   │                  category and subcategory, histology, FIGO stage, O-RADS, serum CA-125,
│   │                  age, BMI, menopausal status, race and other covariates; for the external
│   │                  cohort, its sample categories and the plate/well-to-run map
│   ├── discovery/     discovery-cohort protein matrix (batch-corrected and uncorrected)
│   │                  and its sample metadata
│   ├── diann/         a full-study DIA-NN protein-group matrix (protein-to-gene mapping),
│   │                  and one protein-group matrix per validation sample from single-sample
│   │                  searches, in one folder per validation cohort (Val1 ... ValRP)
│   ├── annotations/   INTERNAL record-level annotation exports used only for Figure 6
│   │                  (discovery pathology free text and protocol deviations, family
│   │                  history, analyte); locations can be overridden with the OVCA_ANNOT_*
│   │                  environment variables listed in config.py
│   └── (xlsx)         published plasma-QC marker panels (platelet, erythrocyte, PBMC) used
│                      for the contamination indices in Supplementary Figure S10
└── curated/
    └── aligned_metadata/   OvCa_{cohort}_{metadata,prot}_aligned.txt, written by step 1 of
                            PIPELINE.md
```

## Access

To protect patient confidentiality, the mass-spectrometry raw data and the patient metadata are
not publicly available. They can be obtained from the authors on request, subject to ethics
approval and a data processing agreement, as set out in the Data Sharing Statement of the
publication.
