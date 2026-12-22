"""
Blood-cell and coagulation contamination panels for plasma quality control.

Used by the Supplementary Figure S10 generator. Panels come from the published PCA-N
workbook (platelet, erythrocyte, PBMC sheets); the coagulation panel is defined in S10,
since the workbook has no coagulation sheet (see Geyer et al., EMBO Mol Med 2019;11:e10427).

The contamination index of a cell type is the summed raw intensity of its marker proteins
divided by the summed raw intensity of all quantified proteins in that sample. Matrices are
log10-transformed on input, so intensities are exponentiated before summation, and the index
is therefore a fraction of total signal rather than a z-score.
"""
import numpy as np
import pandas as pd
import config

EXCEL_PATH = str(config.CONTAMINATION_PANELS)


def load_pcan_panels(excel_path):
    """Load PCA-N contamination marker panels.
    Returns dict {panel_name: list_of_protein_ids}."""
    xls = pd.ExcelFile(excel_path)
    panels = {}
    for cell_type, sheet in [('platelet', 'PCA-N, Platelets'),
                              ('erythrocyte', 'PCA-N, Erythrocytes'),
                              ('pbmc', 'PCA-N, PBMCs')]:
        df = pd.read_excel(xls, sheet_name=sheet)
        ids = df['Protein IDs'].dropna().tolist()
        panels[cell_type] = ids
    return panels


def match_panel_to_columns(panel_ids, data_columns):
    """Match panel protein IDs to data column names (fuzzy on semicolons).
    Returns list of matched column names."""
    col_set = set(data_columns)
    matched = []
    for pid in panel_ids:
        # Direct match
        if pid in col_set:
            matched.append(pid)
            continue
        # First ID match
        first = pid.split(';')[0]
        if first in col_set:
            matched.append(first)
            continue
        # Fuzzy: first ID appears in a semicolon-delimited column
        found = False
        for col in data_columns:
            parts = col.split(';')
            if first in parts:
                matched.append(col)
                found = True
                break
        if not found:
            # Try any sub-ID
            for sub in pid.split(';'):
                sub_clean = sub.strip().split('-')[0]  # strip isoform
                for col in data_columns:
                    if sub_clean in col.split(';'):
                        matched.append(col)
                        found = True
                        break
                if found:
                    break
    return matched


def compute_contamination_indices(prot_df, panel_cols_dict):
    """Compute contamination index per cell type for each sample.

    CI = Σ(marker intensities in raw scale) / Σ(all protein intensities in raw scale)

    prot_df is log10-transformed, so we exponentiate first.

    Returns DataFrame with columns [CI_platelet, CI_erythrocyte, CI_pbmc].
    """
    # Convert from log10 to raw intensity
    raw = 10 ** prot_df.fillna(0)
    total_intensity = raw.sum(axis=1)

    ci = pd.DataFrame(index=prot_df.index)
    for cell_type, cols in panel_cols_dict.items():
        present = [c for c in cols if c in raw.columns]
        if len(present) == 0:
            ci[f'CI_{cell_type}'] = np.nan
        else:
            marker_sum = raw[present].sum(axis=1)
            ci[f'CI_{cell_type}'] = marker_sum / total_intensity
    return ci
