"""Align clinical metadata to mass-spectrometry runs, one table per cohort.

Two independent ground truths are reconciled: the raw MS files on disk (some empty runs,
some duplicates) and the patient records in RedCap. Plate/well identifiers map WSR plate
IDs to run-file plate IDs; a handful of known RedCap typos are corrected on the way.

The external Roswell Park cohort (ValRP) does not come through RedCap -- its categories
live in the site's own spreadsheet, matched to runs through a plate/well list. Without
both files the script skips ValRP and builds four validation cohorts instead of five.

Policy exclusions applied here: MRD/chemoresponse samples and "Excluded for analysis" (via
their categories), and `paper_utils.policy_exclusion_mask` -- the excluded subcategories
(gynecologic cancer without ovarian involvement, benign inflammation) and samples taken after
neoadjuvant treatment. The loaders in `paper_utils` apply the same mask again on every load.
High-risk women (known mutation, risk-reducing surgery, surveillance) get their own pooled
category, 'High-risk'. The analyte of each measured run (plasma/serum) is kept as
'Analyte (run)'.

Reads
  config.REDCAP_EXPORT, config.VALIDATION_DIRS, config.VALRP_METADATA_XLSX,
  config.VALRP_RAW_FILES_CSV, the per-sample *.pg_matrix.tsv files

Writes
  config.ALIGNED_METADATA/OvCa_{cohort}_{metadata,prot}_aligned.txt
"""

import os
import re
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

# ===========================================================================
# Configuration
# ===========================================================================

REDCAP_CSV = str(config.REDCAP_EXPORT)

# Raw file directories (where .pg_matrix.tsv files live)
RAW_DIRS = {
    'Discovery': str(config.DATA_RAW / 'diann'),
    'Val1':      str(config.VALIDATION_DIRS['Val1']),
    'Val2':      str(config.VALIDATION_DIRS['Val2']),
    'ValRP':     str(config.VALIDATION_DIRS['ValRP']),
    'Val4':      str(config.VALIDATION_DIRS['Val4']),
    'Val3':      str(config.VALIDATION_DIRS['Val3']),
}

# ValRP external metadata and raw_files.csv
VALRP_EXCEL = str(config.VALRP_METADATA_XLSX)
VALRP_RAW_CSV = str(config.VALRP_RAW_FILES_CSV)

# WSR Plate ID -> raw file plate ID mapping (+ cohort assignment)
# WSR00000NNN -> P{NNN} or RP{NN} or Val4_P{NN}
PLATE_MAP = {
    # Discovery
    'WSR00000001': ('P01', 'Discovery'),
    'WSR00000006': ('P06', 'Discovery'),
    'WSR00000007': ('P07', 'Discovery'),
    'WSR00000008': ('P08', 'Discovery'),
    'WSR00000009': ('P09', 'Discovery'),
    'WSR00000010': ('P10', 'Discovery'),
    'WSR00000016': ('P16', 'Discovery'),
    'WSR00000018': ('P18', 'Discovery'),
    'WSR00000019': ('P19', 'Discovery'),
    'WSR00000020': ('P20', 'Discovery'),
    'WSR00000022': ('P22', 'Discovery'),
    'WSR00000023': ('P23', 'Discovery'),
    'WSR00000024': ('P24', 'Discovery'),
    'WSR00000025': ('P25', 'Discovery'),
    # Val1
    'WSR00000011': ('P11', 'Val1'),
    'WSR00000017': ('P17', 'Val1'),
    # Val2
    'WSR00000012': ('P12', 'Val2'),
    # Val3 (Validation III)
    'WSR00000013': ('P13', 'Val3'),
    'WSR00000014': ('P14', 'Val3'),
    # Val4
    'WSR00000002': ('Val4_P02', 'Val4'),
    'WSR00000003': ('Val4_P03', 'Val4'),
    'WSR00000005': ('Val4_P05', 'Val4'),
    # ValRP
    'MPI0001': ('RP01', 'ValRP'),
    'MPI0002': ('RP02', 'ValRP'),
    'MPI0003': ('RP03', 'ValRP'),
}

# Known typos in RedCap WSR plate IDs -> corrected versions
WSR_TYPO_MAP = {
    'WSR000006':  'WSR00000006',  # missing zero
    'WSR0000007': 'WSR00000007',  # missing zero
    'WSR0000006': 'WSR00000006',  # missing zero
}

# Cohorts included in the paper
PAPER_COHORTS = ['Discovery', 'Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

OUTPUT_DIR = str(config.ALIGNED_METADATA)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===========================================================================
# Helper functions
# ===========================================================================

def normalize_well(well):
    """Normalize well ID: A1 -> A1, A01 -> A1 (strip leading zero)."""
    if well is None:
        return None
    m = re.match(r'^([A-H])0?(\d{1,2})$', str(well).strip())
    if m:
        return m.group(1) + m.group(2)
    return well

# ===========================================================================
# 1. Load RedCap Export and Split Patient / Sample Data
# ===========================================================================
print("=" * 70)
print("1. Loading RedCap export")
print("=" * 70)

d_all = pd.read_csv(REDCAP_CSV, sep=',')
print(f"   RedCap rows: {len(d_all)}")
print(f"   Columns: {len(d_all.columns)}")

# The RedCap export has two row types per patient:
#   - Row 1: Patient demographics (Repeat Instrument = NaN)
#   - Row 2+: Sample/blood collection data (Repeat Instrument = "Blood collection/ Sample Data Usage")

# Patient-level columns (demographics, pathology)
PATIENT_COLS = [
    'Record ID ', 'Patient age', 'Race', 'Menopausal status',
    'Mutation carrier?', 'Pathology', 'Body mass index',
    'Smoking', 'Alcohol consumption (>1 unit per week)',
    'Ovarian Cancer Stage', 'Height ', 'Weight ',
    'O-RADS V-2', 'Tumor type', 'Tumor site', 'Did the patient have surgery?',
]
PATIENT_COLS = [c for c in PATIENT_COLS if c in pd.read_csv(REDCAP_CSV, nrows=0).columns]

# Sample-level columns (blood draw, proteomics plate info)
SAMPLE_COLS = [
    'Record ID ', 'Repeat Instance',
    'What was the Patients fasting status?',
    'Sample category', 'Sample subcategory',
    'What is current clinical status? (choice=Initial diagnosis (in clinic/OR - chemo-naive))',
    'What is current clinical status? (choice=Surgery - interval)',
    'What is current clinical status? (choice=NACT - On chemotherapy - platinum)',
    'What is current clinical status? (choice=Adjuvant chemotherapy - platinum (chemo after primary surgery))',
    'What is current clinical status? (choice=Surveillance - NED)',
    'What is current clinical status? (choice=Surveillance - Recurrence)',
    'What is current clinical status? (choice=Recurrence - on chemotherapy - platinum)',
    'What is current clinical status? (choice=Recurrence - on chemotherapy - non-platinum)',
    'What is current clinical status? (choice=High-risk surveillance (Genetic predisposition))',
    'CA-125 at the time of blood collection (within 1 week)',
    'Proteomics Sample submission date',
    'Proteomics Sample Analyte', 'Proteomics Plate ID',
    'Proteomics Well ID for Plate',
    'Other Proteomics Sample Analyte',
    'Proteomics  other sample Plate ID',
    'Proteomics other smaple Well ID for Plate',
    'Tissue Culture ID (TCID)',
]

# Split patient-level and sample-level
d_patient = d_all[PATIENT_COLS].copy()
d_patient = d_patient.dropna(subset=PATIENT_COLS[1:], how='all')
print(f"   Unique patients: {d_patient['Record ID '].nunique()}")

d_sample = d_all[[c for c in SAMPLE_COLS if c in d_all.columns]].copy()
d_sample = d_sample.dropna(subset=[c for c in SAMPLE_COLS[1:] if c in d_all.columns], how='all')
print(f"   Sample records: {len(d_sample)}")

# Merge patient + sample on Record ID
d_merged = pd.merge(d_sample, d_patient, on='Record ID ', how='left')
print(f"   Merged records: {len(d_merged)}")

# Compute BMI from Height (inches) + Weight (lbs) where BMI is missing
height_in = pd.to_numeric(d_merged['Height '], errors='coerce')
weight_lb = pd.to_numeric(d_merged['Weight '], errors='coerce')
bmi_existing = pd.to_numeric(d_merged['Body mass index'], errors='coerce')
# BMI = (weight_lb / height_in^2) * 703
bmi_calc = (weight_lb / (height_in ** 2)) * 703
fill_mask = bmi_existing.isna() & bmi_calc.notna()
d_merged['Body mass index'] = bmi_existing.fillna(bmi_calc)
print(f"   BMI: {bmi_existing.notna().sum()} existing, {fill_mask.sum()} computed from H+W, "
      f"{d_merged['Body mass index'].notna().sum()} total")

# Fix known WSR plate ID typos BEFORE downstream processing
for col in ['Proteomics Plate ID', 'Proteomics  other sample Plate ID']:
    if col in d_merged.columns:
        # Fix typos
        d_merged[col] = d_merged[col].map(
            lambda x: WSR_TYPO_MAP.get(str(x).strip(), x) if pd.notna(x) else x
        )
        # Handle combined plate IDs (e.g., "WSR00000020, WSR00000017") — take first
        d_merged[col] = d_merged[col].map(
            lambda x: str(x).split(',')[0].strip() if pd.notna(x) and ',' in str(x) else x
        )
n_fixed = 0
for col in ['Proteomics Plate ID', 'Proteomics  other sample Plate ID']:
    if col in d_merged.columns:
        n_fixed += d_merged[col].isin(WSR_TYPO_MAP.values()).sum()
print(f"   Fixed {n_fixed} WSR typo(s) in plate IDs")

# ===========================================================================
# 2. Handle Primary + Secondary Proteomics Samples
# ===========================================================================
print("\n" + "=" * 70)
print("2. Expanding primary + secondary proteomics samples")
print("=" * 70)

# Some patients have TWO proteomics measurements:
#   Primary: Proteomics Plate ID + Well ID
#   Secondary: Proteomics other sample Plate ID + Well ID
# We need to expand these into separate rows

# Primary samples
d_primary = d_merged[d_merged['Proteomics Plate ID'].notna()].copy()
d_primary['_plate_wsr'] = d_primary['Proteomics Plate ID']
d_primary['_well'] = d_primary['Proteomics Well ID for Plate']
d_primary['_sample_type'] = 'primary'
d_primary['Analyte (run)'] = d_primary['Proteomics Sample Analyte']
print(f"   Primary samples (have plate+well): {len(d_primary)}")

# Secondary samples (from "Other Proteomics" columns)
d_secondary = d_merged[
    d_merged['Proteomics  other sample Plate ID'].notna() &
    d_merged['Proteomics other smaple Well ID for Plate'].notna()
].copy()
d_secondary['_plate_wsr'] = d_secondary['Proteomics  other sample Plate ID']
d_secondary['_well'] = d_secondary['Proteomics other smaple Well ID for Plate']
d_secondary['_sample_type'] = 'secondary'
d_secondary['Analyte (run)'] = d_secondary['Other Proteomics Sample Analyte']
print(f"   Secondary samples: {len(d_secondary)}")

# Combine (keeping all original columns + the unified _plate_wsr and _well)
d_all_samples = pd.concat([d_primary, d_secondary], ignore_index=True)
print(f"   Total sample entries (before comma-split): {len(d_all_samples)}")

# Handle comma-separated wells: "E1, E5" -> two rows with E1 and E5
comma_mask = d_all_samples['_well'].str.contains(',', na=False)
n_comma = comma_mask.sum()
if n_comma > 0:
    print(f"   Splitting {n_comma} comma-separated well entries...")
    rows_to_add = []
    for idx in d_all_samples[comma_mask].index:
        wells = [w.strip() for w in str(d_all_samples.loc[idx, '_well']).split(',')]
        # First well stays in original row
        d_all_samples.loc[idx, '_well'] = wells[0]
        # Additional wells become new rows
        for extra_well in wells[1:]:
            new_row = d_all_samples.loc[idx].copy()
            new_row['_well'] = extra_well
            new_row['_sample_type'] = 'split_secondary'
            rows_to_add.append(new_row)
    if rows_to_add:
        d_all_samples = pd.concat([d_all_samples, pd.DataFrame(rows_to_add)], ignore_index=True)
        print(f"   Added {len(rows_to_add)} extra rows from comma-split wells")

print(f"   Total sample entries: {len(d_all_samples)}")

# ===========================================================================
# 3. Map WSR Plate IDs to Raw File Plate IDs + Cohort
# ===========================================================================
print("\n" + "=" * 70)
print("3. Mapping WSR plate IDs to cohort plate IDs")
print("=" * 70)

d_all_samples['_plate_raw'] = d_all_samples['_plate_wsr'].map(
    lambda x: PLATE_MAP.get(str(x).strip(), (None, None))[0]
)
d_all_samples['_cohort'] = d_all_samples['_plate_wsr'].map(
    lambda x: PLATE_MAP.get(str(x).strip(), (None, None))[1]
)

# Normalize well IDs in metadata (A01 -> A1 to match raw file parsing)
d_all_samples['_well'] = d_all_samples['_well'].map(
    lambda x: normalize_well(str(x).strip()) if pd.notna(x) else x
)

# Check for unmapped plates
unmapped = d_all_samples[d_all_samples['_plate_raw'].isna()]['_plate_wsr'].unique()
if len(unmapped) > 0:
    print(f"   WARNING: {len(unmapped)} unmapped WSR plate IDs:")
    for p in unmapped:
        count = (d_all_samples['_plate_wsr'] == p).sum()
        print(f"     {p}: {count} samples")

# Summary per cohort
print("\n   Samples per cohort from RedCap:")
for cohort in ['Discovery', 'Val1', 'Val2', 'Val3', 'Val4', 'ValRP']:
    n = (d_all_samples['_cohort'] == cohort).sum()
    print(f"     {cohort:12s}: {n}")

# ===========================================================================
# 4. List Raw Files on Disk and Parse Plate + Well
# ===========================================================================
print("\n" + "=" * 70)
print("4. Scanning raw files on disk")
print("=" * 70)

def parse_plate_well_from_filename(filename, cohort=None):
    """
    Extract plate ID and well ID from a raw file name.

    Patterns:
      Discovery P01:  ..._ErLe_A{NNN}_{plate}_{well}_rep01.mzML
      Standard R01:   ..._ErLe_{plate}_{well}_R01.mzML
      Standard R02:   ..._ErLe_{plate}_{well}_R02.mzML  (P10, P18 replicates)
      Val4:           ..._ErLe_Val4_{plate}_{well}_R01.mzML
      ValRP:          ..._ErLe_{RPplate}_{well}_R01.mzML
    """
    base = filename.replace('.pg_matrix.tsv', '').replace('.mzML', '')

    # Val4 pattern: _ErLe_Val4_P{NN}_{well}_R01
    m = re.search(r'_ErLe_(Val4_P\d+)_([A-H]\d{1,2})_R01$', base)
    if m:
        return m.group(1), normalize_well(m.group(2))

    # ValRP pattern: _ErLe_RP{NN}_{well}_R01
    m = re.search(r'_ErLe_(RP\d+)_([A-H]\d{1,2})_R01$', base)
    if m:
        return m.group(1), normalize_well(m.group(2))

    # Standard pattern: _ErLe_P{NN}_{well}_R01 or R02
    m = re.search(r'_ErLe_(P\d+)_([A-H]\d{1,2})_R0[12]$', base)
    if m:
        return m.group(1), normalize_well(m.group(2))

    # Discovery P01 pattern: _ErLe_A{NNN}_P01_{well}_rep01
    m = re.search(r'_ErLe_A\d+_(P01)_([A-H]\d{1,2})_rep01$', base)
    if m:
        return m.group(1), normalize_well(m.group(2))

    return None, None


raw_files_by_cohort = {}

for cohort, raw_dir in RAW_DIRS.items():
    if not os.path.exists(raw_dir):
        print(f"   WARNING: {cohort} directory not found: {raw_dir}")
        continue

    files = [f for f in os.listdir(raw_dir) if f.endswith('.pg_matrix.tsv')]
    if cohort == 'Discovery' and len(files) <= 1:
        # Discovery was searched jointly (one report.pg_matrix.tsv), so there are no per-run
        # files to scan: take the run names from the discovery protein matrix instead.
        runs = pd.read_csv(config.DISCOVERY_PROT_UNCORRECTED, sep='\t', index_col=0, usecols=[0]).index
        files = [os.path.basename(r).replace('.mzML', '') + '.mzML.pg_matrix.tsv' for r in runs]
    parsed = []
    for f in files:
        plate, well = parse_plate_well_from_filename(f, cohort)
        sample_name = f.replace('.pg_matrix.tsv', '').replace('.mzML', '')
        if '.mzML' in sample_name:
            sample_name = sample_name.replace('.mzML', '')
        parsed.append({
            'filename': f,
            'sample_name': sample_name,
            'plate': plate,
            'well': well,
            'cohort': cohort,
        })

    df_raw = pd.DataFrame(parsed)
    raw_files_by_cohort[cohort] = df_raw

    n_parsed = df_raw['plate'].notna().sum()
    n_unparsed = df_raw['plate'].isna().sum()
    plates = sorted(df_raw['plate'].dropna().unique())
    print(f"   {cohort:12s}: {len(files)} files, {n_parsed} parsed, {n_unparsed} unparsed, plates={plates}")

    if n_unparsed > 0:
        unparsed = df_raw[df_raw['plate'].isna()]['filename'].tolist()
        for u in unparsed[:5]:
            print(f"     UNPARSED: {u}")
        if len(unparsed) > 5:
            print(f"     ... and {len(unparsed)-5} more")

# ===========================================================================
# 5. Check for Duplicate Measurements
# ===========================================================================
print("\n" + "=" * 70)
print("5. Checking for duplicate plate+well assignments")
print("=" * 70)

# Check for duplicate plate+well in raw files (same position, two files)
for cohort, df_raw in raw_files_by_cohort.items():
    dupes = df_raw.groupby(['plate', 'well']).filter(lambda x: len(x) > 1)
    if len(dupes) > 0:
        print(f"   {cohort}: {len(dupes)} duplicate raw files for same plate+well:")
        for _, row in dupes.iterrows():
            print(f"     {row['plate']} {row['well']}: {row['filename']}")
    else:
        print(f"   {cohort}: No duplicate plate+well in raw files")

# Check for duplicate plate+well in RedCap (two patients same position)
for cohort in ['Discovery', 'Val1', 'Val2', 'ValRP', 'Val4']:
    cohort_meta = d_all_samples[d_all_samples['_cohort'] == cohort]
    dupes = cohort_meta.groupby(['_plate_raw', '_well']).filter(lambda x: len(x) > 1)
    if len(dupes) > 0:
        print(f"\n   {cohort}: {len(dupes)} duplicate plate+well in RedCap metadata:")
        for (plate, well), grp in dupes.groupby(['_plate_raw', '_well']):
            records = grp['Record ID '].tolist()
            cats = grp['Sample category'].tolist()
            print(f"     {plate} {well}: Records {records}, Categories {cats}")
            print(f"       -> CONFLICT: Two patients assigned to same well!")

# ===========================================================================
# 6. Resolve Duplicate Plate+Well Conflicts in Metadata
# ===========================================================================
print("\n" + "=" * 70)
print("6. Resolving duplicate plate+well conflicts in metadata")
print("=" * 70)

# For each cohort, if two patients map to same plate+well,
# resolve or drop ALL conflicting entries (ambiguous -> exclude from ML)
conflicts_found = []
total_dropped = 0
for cohort in PAPER_COHORTS:
    if cohort == 'ValRP':
        continue  # handled separately
    cohort_meta = d_all_samples[d_all_samples['_cohort'] == cohort]
    dupes = cohort_meta.groupby(['_plate_raw', '_well']).filter(lambda x: len(x) > 1)
    if len(dupes) > 0:
        for (plate, well), grp in dupes.groupby(['_plate_raw', '_well']):
            records = grp['Record ID '].tolist()
            cats = grp['Sample category'].tolist()
            types = grp['_sample_type'].tolist()
            print(f"   {cohort} {plate} {well}: Records {records}, Types {types}, Categories {cats}")

            # Resolution: keep primary, drop secondary
            if 'primary' in types and ('secondary' in types or 'split_secondary' in types):
                drop_idx = grp[grp['_sample_type'].isin(['secondary', 'split_secondary'])].index
                d_all_samples = d_all_samples.drop(drop_idx)
                total_dropped += len(drop_idx)
                print(f"     -> Resolved: kept primary (Record {grp[grp['_sample_type']=='primary']['Record ID '].values[0]}), dropped {len(drop_idx)} secondary")
                conflicts_found.append((cohort, plate, well, 'resolved'))
            else:
                # Both are primary (real conflict) -> drop BOTH (ambiguous)
                drop_idx = grp.index
                d_all_samples = d_all_samples.drop(drop_idx)
                total_dropped += len(drop_idx)
                print(f"     -> DROPPED BOTH: ambiguous plate+well, cannot determine true sample")
                conflicts_found.append((cohort, plate, well, 'dropped_both'))

if not conflicts_found:
    print("   No plate+well conflicts found")
else:
    print(f"\n   Total dropped from conflicts: {total_dropped}")

# ===========================================================================
# 7. Match Metadata to Raw Files
# ===========================================================================
print("\n" + "=" * 70)
print("7. Matching RedCap metadata to raw files")
print("=" * 70)

cohort_results = {}

for cohort in ['Discovery', 'Val1', 'Val2', 'Val3', 'Val4']:
    print(f"\n--- {cohort} ---")

    # Get RedCap entries for this cohort
    meta_cohort = d_all_samples[d_all_samples['_cohort'] == cohort].copy()

    # Get raw files for this cohort
    if cohort not in raw_files_by_cohort:
        print(f"   SKIP: No raw files")
        continue
    raw_cohort = raw_files_by_cohort[cohort].copy()

    # Merge on plate + well
    matched = pd.merge(
        meta_cohort,
        raw_cohort[['sample_name', 'plate', 'well', 'filename']],
        left_on=['_plate_raw', '_well'],
        right_on=['plate', 'well'],
        how='outer',
        indicator=True,
    )

    n_both = (matched['_merge'] == 'both').sum()
    n_meta_only = (matched['_merge'] == 'left_only').sum()
    n_raw_only = (matched['_merge'] == 'right_only').sum()

    print(f"   Matched (meta+raw): {n_both}")
    print(f"   Meta only (no raw file): {n_meta_only}")
    print(f"   Raw only (no metadata): {n_raw_only}")

    # Show samples without metadata
    if n_raw_only > 0:
        orphans = matched[matched['_merge'] == 'right_only']
        print(f"   Raw files without metadata (likely QC/blank/pool):")
        for _, row in orphans.head(10).iterrows():
            print(f"     {row['plate']} {row['well']}: {row['sample_name']}")
        if n_raw_only > 10:
            print(f"     ... and {n_raw_only - 10} more")

    # Show metadata without raw files
    if n_meta_only > 0:
        no_raw = matched[matched['_merge'] == 'left_only']
        print(f"   Metadata without raw files:")
        for _, row in no_raw.head(5).iterrows():
            print(f"     Record {row['Record ID ']} {row['_plate_raw']} {row['_well']}: {row['Sample category']}")

    # Keep only matched
    matched_clean = matched[matched['_merge'] == 'both'].copy()
    matched_clean = matched_clean.rename(columns={'sample_name': 'Raw'})
    matched_clean = matched_clean.set_index('Raw')

    cohort_results[cohort] = matched_clean

    # Category summary
    if 'Sample category' in matched_clean.columns:
        print(f"\n   Category distribution:")
        print(matched_clean['Sample category'].value_counts().to_string(header=False))

# ===========================================================================
# 7b. ValRP -- Special handling (metadata from Excel, not RedCap)
# ===========================================================================
print(f"\n--- ValRP ---")

if os.path.exists(VALRP_EXCEL) and 'ValRP' in raw_files_by_cohort:
    # Load ValRP metadata from the Roswell Park Excel
    d_valrp_meta = pd.read_excel(VALRP_EXCEL)
    print(f"   ValRP Excel metadata: {len(d_valrp_meta)} rows")

    # Load raw_files.csv to get plate+well from filenames
    raw_csv = pd.read_csv(VALRP_RAW_CSV, sep=',')
    raw_csv['Raw'] = [a.split('/')[-1].split('.')[0] for a in raw_csv['file']]
    raw_csv['Plate'] = ['RP-' + a.split('_')[-3][2:] for a in raw_csv['Raw']]
    raw_csv['Well ID'] = [a.split('_')[-2] for a in raw_csv['Raw']]
    print(f"   raw_files.csv: {len(raw_csv)} entries")

    # Match metadata to raw_files.csv via Plate + Well ID
    matched_rp = d_valrp_meta.merge(
        raw_csv[['Raw', 'Plate', 'Well ID']],
        on=['Plate', 'Well ID'],
        how='inner',
    )
    matched_rp.set_index('Raw', inplace=True)

    # Standardize column names
    if 'Sample Category' in matched_rp.columns:
        matched_rp['Sample category'] = matched_rp['Sample Category']

    print(f"   Matched: {len(matched_rp)}")
    if 'Sample category' in matched_rp.columns:
        print(f"\n   Category distribution:")
        print(matched_rp['Sample category'].value_counts().to_string(header=False))

    cohort_results['ValRP'] = matched_rp

    # Also try matching RedCap MPI entries for additional clinical data
    meta_rp_redcap = d_all_samples[d_all_samples['_cohort'] == 'ValRP']
    if len(meta_rp_redcap) > 0:
        print(f"\n   RedCap MPI entries: {len(meta_rp_redcap)}")
else:
    print("   !! ValRP SKIPPED: its metadata files were not found.")
    print(f"      expected {config.VALRP_METADATA_XLSX}")
    print(f"      and      {config.VALRP_RAW_FILES_CSV}")
    print("      The run will continue and produce FOUR validation cohorts instead of")
    print("      five, silently excluding the external Roswell Park cohort.")

# ===========================================================================
# 8. Add Pooled Category
# ===========================================================================
print("\n" + "=" * 70)
print("8. Adding pooled category and quality checks")
print("=" * 70)

MALIGNANT_CATEGORIES = {
    'Malignant/ borderline adnexal mass',
    'Malignant/Borderlineadnexal  mass',  # ValRP variant
    'Extraovarian malignancy',
}

for cohort, df in cohort_results.items():
    cat_col = 'Sample category' if 'Sample category' in df.columns else 'Sample Category'
    if cat_col in df.columns:
        df['pooled_category'] = df[cat_col].apply(
            lambda x: 'Malignant' if x in MALIGNANT_CATEGORIES
            else ('High-risk' if str(x).startswith('High-risk') else x)
        )

        # Check for MRD/chemoresponse contamination
        mrd = df[df[cat_col].str.contains('MRD|chemoresponse', case=False, na=False)]
        if len(mrd) > 0:
            print(f"   {cohort}: {len(mrd)} MRD/chemoresponse samples (will be EXCLUDED from classifier)")

        classifiable = df[df['pooled_category'].isin(['Malignant', 'Benign adnexal mass'])]
        n_mal = (classifiable['pooled_category'] == 'Malignant').sum()
        n_ben = (classifiable['pooled_category'] == 'Benign adnexal mass').sum()
        print(f"   {cohort:12s}: {len(df)} total, {len(classifiable)} classifiable (Mal={n_mal}, Ben={n_ben})")

# ===========================================================================
# 9. Check for Duplicate Patients (same patient measured in multiple cohorts)
# ===========================================================================
print("\n" + "=" * 70)
print("9. Checking for cross-cohort duplicates")
print("=" * 70)

# Cohort priority order: first occurrence wins (Discovery > Val1 > Val2 > ValRP > Val4)
COHORT_PRIORITY = {c: i for i, c in enumerate(PAPER_COHORTS)}

all_records = {}
for cohort in PAPER_COHORTS:
    if cohort not in cohort_results:
        continue
    df = cohort_results[cohort]
    if 'Record ID ' in df.columns:
        records = df['Record ID '].dropna().unique()
        for r in records:
            if r not in all_records:
                all_records[r] = []
            all_records[r].append(cohort)

multi_cohort = {r: c for r, c in all_records.items() if len(c) > 1}
if multi_cohort:
    print(f"   {len(multi_cohort)} patients appear in multiple cohorts:")
    for r, cohorts in list(multi_cohort.items())[:10]:
        print(f"     Record {r}: {cohorts}")
    if len(multi_cohort) > 10:
        print(f"     ... and {len(multi_cohort)-10} more")

    # Drop duplicate occurrences: keep first cohort (by COHORT_PRIORITY), drop from later cohorts
    total_deduped = 0
    for record_id, cohorts in multi_cohort.items():
        # Sort by priority — keep the lowest-index cohort
        cohorts_sorted = sorted(cohorts, key=lambda c: COHORT_PRIORITY[c])
        keep_cohort = cohorts_sorted[0]
        for drop_cohort in cohorts_sorted[1:]:
            df = cohort_results[drop_cohort]
            drop_mask = df['Record ID '] == record_id
            if drop_mask.any():
                cohort_results[drop_cohort] = df[~drop_mask]
                total_deduped += drop_mask.sum()
    print(f"\n   Deduplication: kept first occurrence, dropped {total_deduped} later samples")
    for cohort in PAPER_COHORTS:
        if cohort in cohort_results:
            print(f"     {cohort:12s}: {len(cohort_results[cohort])} samples after dedup")
else:
    print("   No cross-cohort duplicates found")

# ===========================================================================
# 9b. Apply policy exclusions (sample subcategories excluded from all analyses)
# ===========================================================================
# Drop samples whose 'Sample subcategory' is in the policy exclusion list. This
# is the canonical filter point — downstream load helpers in paper_utils.py
# also apply the same filter as a defense in depth, so scripts that bypass the
# helpers still see a consistent dataset.
from utils.paper_utils import EXCLUDE_SUBCATEGORIES, policy_exclusion_mask  # single definition
print("\n" + "=" * 70)
print("9b. Applying the policy exclusions (paper_utils.policy_exclusion_mask)")
print("=" * 70)
print(f"   Excluded subcategories: {sorted(EXCLUDE_SUBCATEGORIES)}; plus samples taken after "
      f"neoadjuvant treatment (interval surgery / on NACT)")
policy_excluded = {}   # kept for the excluded-subgroup comparisons (Figure 6), not analysed with the rest
for cohort, df in list(cohort_results.items()):
    mask = policy_exclusion_mask(df)
    if mask.any():
        policy_excluded[cohort] = df[mask].copy()
        cohort_results[cohort] = df[~mask].copy()
        print(f"   {cohort:12s}: dropped {int(mask.sum())} -> {len(cohort_results[cohort])} samples")
    else:
        print(f"   {cohort:12s}: 0 excluded")

# ===========================================================================
# 10. Export Metadata Tables
# ===========================================================================
print("\n" + "=" * 70)
print("10. Exporting metadata tables")
print("=" * 70)

# Select output columns
OUTPUT_META_COLS = [
    'Record ID ', 'Sample category', 'Sample subcategory', 'pooled_category',
    'Patient age', 'Race', 'Menopausal status', 'Mutation carrier?',
    'Pathology', 'Body mass index', 'Ovarian Cancer Stage',
    'Height ', 'Weight ',
    'CA-125 at the time of blood collection (within 1 week)',
    'O-RADS V-2',
    # Lifestyle / pre-analytical covariates, kept so the aligned tables retain all
    # clinically meaningful fields, not just the core demographics
    'Smoking', 'Alcohol consumption (>1 unit per week)',
    'What was the Patients fasting status?',
    # Treatment / clinical-status timeline (basis for MRD/chemoresponse labelling and
    # any chemo-naive vs treated analysis)
    'What is current clinical status? (choice=Initial diagnosis (in clinic/OR - chemo-naive))',
    'What is current clinical status? (choice=Surgery - interval)',
    'What is current clinical status? (choice=NACT - On chemotherapy - platinum)',
    'What is current clinical status? (choice=Adjuvant chemotherapy - platinum (chemo after primary surgery))',
    'What is current clinical status? (choice=Surveillance - NED)',
    'What is current clinical status? (choice=Surveillance - Recurrence)',
    'What is current clinical status? (choice=Recurrence - on chemotherapy - platinum)',
    'What is current clinical status? (choice=Recurrence - on chemotherapy - non-platinum)',
    'What is current clinical status? (choice=High-risk surveillance (Genetic predisposition))',
    'Proteomics Sample submission date',
    'Proteomics Plate ID', 'Proteomics Well ID for Plate',
    'Tissue Culture ID (TCID)',
    'Analyte (run)', 'Tumor type', 'Tumor site', 'Did the patient have surgery?',
]

for cohort, df in cohort_results.items():
    # Select available columns
    available = [c for c in OUTPUT_META_COLS if c in df.columns]
    out = df[available].copy()

    outpath = os.path.join(OUTPUT_DIR, f'OvCa_{cohort}_metadata_aligned.txt')
    out.to_csv(outpath, sep='\t')
    print(f"   {cohort:12s}: {len(out)} rows -> {outpath}")

# The policy-excluded rows go to a separate folder so they can never be picked up by the
# main analysis by accident, but stay available for the excluded-subgroup comparisons.
excl_dir = os.path.join(OUTPUT_DIR, 'policy_excluded')
os.makedirs(excl_dir, exist_ok=True)
for cohort, df in policy_excluded.items():
    available = [c for c in OUTPUT_META_COLS if c in df.columns]
    outpath = os.path.join(excl_dir, f'OvCa_{cohort}_metadata_policy_excluded.txt')
    df[available].to_csv(outpath, sep='\t')
    print(f"   {cohort:12s}: {len(df)} policy-excluded rows -> {outpath}")

# ===========================================================================
# 11. Build Protein Groups Matrices
# ===========================================================================
print("\n" + "=" * 70)
print("11. Building protein groups matrices (this may take a while)")
print("=" * 70)

for cohort in PAPER_COHORTS:
    if cohort not in cohort_results:
        print(f"   SKIP {cohort}: no matched metadata")
        continue

    raw_dir = RAW_DIRS[cohort]
    matched_samples = cohort_results[cohort].index.tolist()
    # Also get the filenames for building pg_matrix paths
    matched_filenames = cohort_results[cohort].get('filename', pd.Series(dtype=str))

    print(f"\n   {cohort}: Loading {len(matched_samples)} sample files...")

    prot_dfs = []
    missing_files = []
    empty_files = []

    for sample_name in matched_samples:
        # Find the pg_matrix file — try the exact filename from disk first
        pg_file = os.path.join(raw_dir, sample_name + '.mzML.pg_matrix.tsv')
        if not os.path.exists(pg_file):
            pg_file = os.path.join(raw_dir, sample_name + '.pg_matrix.tsv')

        if not os.path.exists(pg_file):
            missing_files.append(sample_name)
            continue

        try:
            d_sample = pd.read_csv(pg_file, sep='\t')
            # DIANN pg_matrix format: col 0 = Protein.Group, col 5 = quantity
            if len(d_sample) < 100:
                empty_files.append(sample_name)
                continue
            d_sample = d_sample.iloc[:, np.r_[0, 5]]
            d_sample.columns = ['Protein.Group', sample_name]
            d_sample = d_sample.set_index('Protein.Group')
            d_sample = np.log10(d_sample)
            prot_dfs.append(d_sample)
        except Exception as e:
            missing_files.append(sample_name)

    if missing_files:
        print(f"   {cohort}: {len(missing_files)} missing pg_matrix files")
        for f in missing_files[:3]:
            print(f"     {f}")
    if empty_files:
        print(f"   {cohort}: {len(empty_files)} empty/low-protein files (<100 proteins)")
        for f in empty_files[:3]:
            print(f"     {f}")

    if prot_dfs:
        prot_matrix = pd.concat(prot_dfs, axis=1).T
        prot_matrix.index.name = 'Raw'

        outpath = os.path.join(OUTPUT_DIR, f'OvCa_{cohort}_prot_aligned.txt')
        prot_matrix.to_csv(outpath, sep='\t')
        print(f"   {cohort}: {prot_matrix.shape} -> {outpath}")

        # Update metadata to only include samples with proteomics data
        meta = cohort_results[cohort]
        valid_samples = prot_matrix.index
        removed = meta.index.difference(valid_samples)
        if len(removed) > 0:
            print(f"   {cohort}: Removing {len(removed)} samples without proteomics data from metadata")
            cohort_results[cohort] = meta.loc[meta.index.isin(valid_samples)]
            # Re-export cleaned metadata
            available = [c for c in OUTPUT_META_COLS if c in cohort_results[cohort].columns]
            outpath_meta = os.path.join(OUTPUT_DIR, f'OvCa_{cohort}_metadata_aligned.txt')
            cohort_results[cohort][available].to_csv(outpath_meta, sep='\t')
            print(f"   {cohort}: Updated metadata: {len(cohort_results[cohort])} rows -> {outpath_meta}")

# ===========================================================================
# 12. Final Summary
# ===========================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"{'Cohort':<12s} {'Total':>8s} {'Classifiable':>14s} {'Malignant':>10s} {'Benign':>8s}")
for cohort in PAPER_COHORTS:
    if cohort in cohort_results:
        df = cohort_results[cohort]
        if 'pooled_category' in df.columns:
            classif = df[df['pooled_category'].isin(['Malignant', 'Benign adnexal mass'])]
            n_mal = (classif['pooled_category'] == 'Malignant').sum()
            n_ben = (classif['pooled_category'] == 'Benign adnexal mass').sum()
            print(f"{cohort:<12s} {len(df):>8d} {len(classif):>14d} {n_mal:>10d} {n_ben:>8d}")

print(f"\nOutput directory: {OUTPUT_DIR}")
print("Done.")
