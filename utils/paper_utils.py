"""
paper_utils.py — Shared utilities for OvCa Plasma Proteomics Paper Figures

Provides Lancet-style figure configuration, color palettes, statistical analysis
classes (VolcanoPlotter, AnovaPlotter), and data loading helpers for all notebooks.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Color Palettes  —  Okabe-Ito colorblind-safe system (2026 refresh)
# ---------------------------------------------------------------------------
# Okabe & Ito (2008) qualitative palette: distinguishable under all common
# forms of color vision deficiency and robust in grayscale. We keep the
# intuitive clinical semantics (red-orange ~ malignant, green ~ benign) while
# swapping the previous seaborn-muted / flat-UI hexes for CVD-safe equivalents.

OKABE_ITO = {
    'black':      '#000000',
    'orange':     '#E69F00',
    'sky':        '#56B4E9',
    'green':      '#009E73',
    'yellow':     '#F0E442',
    'blue':       '#0072B2',
    'vermillion': '#D55E00',
    'purple':     '#CC79A7',
    'grey':       '#999999',
}
# Ordered list for default cycling (yellow dropped: poor contrast on white)
OKABE_ITO_LIST = ['#0072B2', '#D55E00', '#009E73', '#CC79A7',
                  '#E69F00', '#56B4E9', '#000000', '#999999']

CATEGORY_COLORS = {
    'Healthy control': '#0072B2',                       # blue
    'Benign adnexal mass': '#009E73',                   # bluish green
    'Malignant/ borderline adnexal mass': '#D55E00',    # vermillion
    'Extraovarian malignancy': '#CC79A7',               # reddish purple
}

CATEGORY_COLORS_SHORT = {
    'Healthy': '#0072B2',
    'Benign': '#009E73',
    'Malignant': '#D55E00',
    'MetToOv': '#CC79A7',
}

POOLED_COLORS = {
    'Benign': '#009E73',
    'Malignant': '#D55E00',
}

# 5 distinct CVD-safe cohort colors (avoids green/vermillion so cohort hues
# never collide with the malignant/benign semantics when both appear).
COHORT_COLORS = {
    'Discovery': '#333333',   # near-black neutral
    'Val1': '#0072B2',        # blue
    'Val2': '#56B4E9',        # sky blue
    'Val3': '#009E73',        # bluish green
    'ValRP': '#CC79A7',       # reddish purple
    'Val4': '#E69F00',        # orange
}

# Classifier / biomarker method colors (Figures 4 & 5), CVD-safe & consistent.
METHOD_COLORS = {
    'proteomics': '#D55E00',   # ADAPT-MS proteomics (vermillion)
    'oracle':     '#D55E00',
    'clinical':   '#009E73',   # bluish green
    'predicted':  '#E69F00',   # orange
    'basic':      '#0072B2',   # blue
    'prot_orads': '#009E73',   # proteomics + ORADS (bluish green)
    'orads_only': '#0072B2',   # blue
    'proxy_roma': '#E69F00',   # orange
    'ca125':      '#CC79A7',   # reddish purple
    'twomarker':  '#56B4E9',   # sky blue
}

CATEGORY_ORDER = [
    'Healthy control',
    'Benign adnexal mass',
    'Malignant/ borderline adnexal mass',
    'Extraovarian malignancy',
]


def normalise_categories(meta_df, col='Sample category'):
    """Map cohort-specific spellings of `Sample category` onto CATEGORY_ORDER.

    ValRP does not come through RedCap and writes its own label:
    'Malignant/Borderlineadnexal  mass' -- no space after the slash, a capital B, no space
    before 'adnexal', two spaces before 'mass'. An exact match against CATEGORY_ORDER
    therefore silently drops its 104 malignant samples and reports the cohort as n=92
    instead of 196.

    Matching is on letters only (case and all whitespace/punctuation removed), so any
    similar respacing of the same label is absorbed. Values that still do not match are
    left untouched rather than dropped, so a genuinely new category stays visible.
    """
    import re as _re
    if col not in meta_df.columns:
        return meta_df
    canon = {_re.sub(r'[^a-z]', '', str(c).lower()): c for c in CATEGORY_ORDER}
    out = meta_df.copy()
    out[col] = [canon.get(_re.sub(r'[^a-z]', '', str(v).lower()), v) for v in out[col]]
    return out

CATEGORY_SHORT = {
    'Healthy control': 'Healthy',
    'Benign adnexal mass': 'Benign',
    'Malignant/ borderline adnexal mass': 'Malignant',
    'Extraovarian malignancy': 'MetToOv',   # MetToOv = metastasis to ovary
}

SIGNIFICANCE_COLORS = {
    'q < 0.01': '#D55E00',   # vermillion
    'q < 0.05': '#E69F00',   # orange
    'n.s.': '#CCCCCC',
}

# Colorblind-safe colormaps (use everywhere instead of jet/coolwarm/RdYlGn)
DIVERGING_CMAP = 'RdBu_r'    # z-scores, fold-changes (centered at 0)
SEQUENTIAL_CMAP = 'viridis'  # ordered magnitude
COUNT_CMAP = 'Blues'         # counts / confusion / availability

# ---------------------------------------------------------------------------
# Sample exclusions applied at load time
# ---------------------------------------------------------------------------
# Sample subcategories that should be excluded from ALL analyses.
# Applied in load_discovery_data() and load_validation_metadata() so every
# downstream script inherits the filter without repeating it.
# 'Malignant- GYN cancer (no ovarian involvement)' — distinct from the MetToOv
# (metastasis to ovary) category; represents non-ovarian gyn malignancy that should not contribute to
# the ovarian-adnexal classifier (study exclusion criterion).
EXCLUDE_SUBCATEGORIES = {
    'Malignant- GYN cancer (no ovarian involvement)',
    # Acute inflammatory adnexal disease (hydro-/hemato-/pyosalpinx): excluded from the
    # discovery cohort by study design, and therefore from validation as well.
    'Benign- inflammation',
}
# Samples drawn after neoadjuvant treatment (interval surgery, or on neoadjuvant platinum)
# are excluded: the classifier addresses the treatment-naive adnexal mass.
TREATED_STATUS_COLS = [
    'What is current clinical status? (choice=Surgery - interval)',
    'What is current clinical status? (choice=NACT - On chemotherapy - platinum)',
]


def policy_exclusion_mask(meta_df):
    """True for samples excluded from all analyses: an excluded subcategory, or a sample
    taken after neoadjuvant treatment. Columns absent from a cohort's metadata (ValRP)
    exclude nothing."""
    mask = pd.Series(False, index=meta_df.index)
    if 'Sample subcategory' in meta_df.columns:
        mask |= meta_df['Sample subcategory'].isin(EXCLUDE_SUBCATEGORIES)
    for c in TREATED_STATUS_COLS:
        if c in meta_df.columns:
            mask |= meta_df[c].eq('Checked')
    return mask


def is_serum_run(meta_df):
    """True for runs measured from serum rather than plasma ('Analyte (run)'). Serum runs are
    kept out of the main analysis and scored separately."""
    if 'Analyte (run)' not in meta_df.columns:
        return pd.Series(False, index=meta_df.index)
    return meta_df['Analyte (run)'].eq('Serum')

# ---------------------------------------------------------------------------
# Lancet-Style Figure Configuration
# ---------------------------------------------------------------------------

def set_lancet_style():
    """Apply Lancet-compatible matplotlib styling."""
    plt.rcParams.update({
        # Fonts
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8,
        'axes.titlesize': 9,
        'axes.labelsize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        # Figure
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        # Axes
        'axes.linewidth': 0.8,
        'axes.grid': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        # Ticks
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        # Lines
        'lines.linewidth': 1.2,
        'lines.markersize': 4,
        # Legend — clean, frameless by default
        'legend.frameon': False,
        'legend.handlelength': 1.4,
        'legend.handletextpad': 0.5,
        'legend.columnspacing': 1.0,
        # Default color cycle: Okabe-Ito (colorblind-safe)
        'axes.prop_cycle': plt.cycler(color=OKABE_ITO_LIST),
        # Image / colorbar defaults
        'image.cmap': 'viridis',
        # PDF
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


def add_panel_label(ax, label, x=-0.12, y=1.08, fontsize=12):
    """Add a bold panel label (A, B, C...) to an axes."""
    # gid marks it as a panel letter: save_panel() hides it, because the assembled figures
    # (src/assemble_figures.py) set every letter at its published position themselves.
    ax.text(x, y, label, transform=ax.transAxes, gid='panel_label',
            fontsize=fontsize, fontweight='bold', va='top', ha='left')


def delong_auc_var(y_true, y_score):
    """AUC and its DeLong variance, from the structural components V10 / V01.

    y_true : 1 = positive (malignant), 0 = negative.
    Returns (auc, variance). NaN variance if either class has fewer than 2 members.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    x, z = s[y == 1], s[y == 0]
    m, n = len(x), len(z)
    if m < 2 or n < 2:
        return (np.nan, np.nan)
    psi = (x[:, None] > z[None, :]).astype(float) + 0.5 * (x[:, None] == z[None, :])
    auc = psi.mean()
    var = psi.mean(axis=1).var(ddof=1) / m + psi.mean(axis=0).var(ddof=1) / n
    return (float(auc), float(var))


def random_effects_auc(aucs, variances):
    """DerSimonian-Laird random-effects summary of per-cohort AUCs.

    Used for the Supplementary Figure S4 cohort comparison instead of a pooled AUC: pooling
    concatenates samples, so between-cohort differences in score level and prevalence
    add apparent discrimination the classifier never delivers within any cohort (for the
    sequential configuration that inflation is +0.036 AUC). A random-effects summary keeps
    the cohort as the unit of replication while weighting by precision, so a 42-sample
    cohort does not count as much as a 196-sample one.

    Returns dict(auc, se, lo, hi, I2, tau2, Q, k). I2 is the percentage of between-cohort
    variance not attributable to sampling noise (0% = cohorts differ no more than chance).
    """
    a = np.asarray(aucs, dtype=float)
    v = np.asarray(variances, dtype=float)
    ok = np.isfinite(a) & np.isfinite(v) & (v > 0)
    a, v = a[ok], v[ok]
    k = len(a)
    if k == 0:
        return dict(auc=np.nan, se=np.nan, lo=np.nan, hi=np.nan, I2=np.nan,
                    tau2=np.nan, Q=np.nan, k=0)
    if k == 1:
        se = float(np.sqrt(v[0]))
        return dict(auc=float(a[0]), se=se, lo=float(a[0] - 1.96 * se),
                    hi=float(a[0] + 1.96 * se), I2=0.0, tau2=0.0, Q=0.0, k=1)
    w = 1.0 / v
    fe = (w * a).sum() / w.sum()
    Q = float((w * (a - fe) ** 2).sum())
    df = k - 1
    tau2 = max(0.0, (Q - df) / (w.sum() - (w ** 2).sum() / w.sum()))
    I2 = max(0.0, (Q - df) / Q) * 100 if Q > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    re = float((w_re * a).sum() / w_re.sum())
    se = float(np.sqrt(1.0 / w_re.sum()))
    return dict(auc=re, se=se, lo=re - 1.96 * se, hi=re + 1.96 * se,
                I2=float(I2), tau2=float(tau2), Q=Q, k=k)


def save_figure(fig, path_stem, formats=('svg', 'pdf', 'png')):
    """Save figure in multiple formats."""
    for fmt in formats:
        fig.savefig(f'{path_stem}.{fmt}', bbox_inches='tight',
                    dpi=300 if fmt == 'png' else None)
    print(f"Saved: {path_stem} ({', '.join(formats)})")


def save_panel(fig, figure, letter, name, formats=('svg', 'pdf', 'png'), close=True):
    """Save ONE subpanel under results/panels/<figure>/<letter>_<name>.

    Every generator emits its panels separately; the figures in the paper were
    assembled from them. `figure` is the manuscript figure the
    panel belongs to ('Figure4', 'SupplFigureS09'), `letter` its panel letter.
    """
    out_dir = config.PANELS / figure
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f'{letter}_{name}'
    # Panel letters are set by the figure assembler, not baked into the panel files.
    from matplotlib.text import Text
    hidden = [t for t in fig.findobj(Text) if t.get_gid() == 'panel_label' and t.get_visible()]
    for t in hidden:
        t.set_visible(False)
    for fmt in formats:
        fig.savefig(f'{stem}.{fmt}', bbox_inches='tight',
                    dpi=300 if fmt == 'png' else None)
    for t in hidden:
        t.set_visible(True)
    print(f'  {figure}/{letter}_{name}')
    if close:
        plt.close(fig)
    return stem


# ---------------------------------------------------------------------------
# Data Loading Helpers
# ---------------------------------------------------------------------------

# Aligned metadata output from prep_02_align_metadata.py
ALIGNED_DIR = str(config.ALIGNED_METADATA)

# Filtered Discovery proteomics (combined DIA-NN analysis, 2076 proteins)
DISCOVERY_PROT = str(config.DISCOVERY_PROT)

# Raw file directories for ADAPT-MS per-sample loading
VAL1_DIR = str(config.VALIDATION_DIRS['Val1'])
VAL2_DIR = str(config.VALIDATION_DIRS['Val2'])
VAL3_DIR = str(config.VALIDATION_DIRS['Val3'])
VALRP_DIR = str(config.VALIDATION_DIRS['ValRP'])
VAL4_DIR = str(config.VALIDATION_DIRS['Val4'])

# Raw DIA-NN report for gene symbol mapping
RAW_PG_MATRIX = str(config.RAW_PG_MATRIX)


def load_discovery_data():
    """Load discovery cohort proteomics and metadata.

    Uses the filtered proteomics file (combined DIA-NN, 2076 proteins)
    with aligned metadata from prep_02_align_metadata.py for correct sample selection
    (conflicts resolved, cross-cohort duplicates removed, MRD excluded).

    Returns
    -------
    prot_df : pd.DataFrame
        Proteomics matrix (samples x proteins), log10 transformed, batch corrected.
    meta_df : pd.DataFrame
        Metadata with 'Sample category', 'pooled_category', clinical columns.
    gene_dict : dict
        Mapping from Protein.Group to Gene symbol.
    """
    # Load filtered proteomics and map full Linux paths to sample names
    prot_df = pd.read_csv(DISCOVERY_PROT, sep='\t', index_col=0)
    prot_df.index = [os.path.basename(p).replace('.mzML', '') for p in prot_df.index]
    prot_df.index.name = 'Raw'

    # Load aligned metadata (already indexed by Raw sample name)
    meta_path = os.path.join(ALIGNED_DIR, 'OvCa_Discovery_metadata_aligned.txt')
    meta_df = pd.read_csv(meta_path, sep='\t', index_col=0)

    # Intersect: keep only samples present in both filtered proteomics and aligned metadata
    common = prot_df.index.intersection(meta_df.index)
    prot_df = prot_df.loc[common]
    meta_df = meta_df.loc[common]

    # Apply policy exclusions (sample subcategories that should never be in analyses)
    excl_mask = policy_exclusion_mask(meta_df) | is_serum_run(meta_df)
    if excl_mask.any():
        n_excl = int(excl_mask.sum())
        keep_idx = meta_df.index[~excl_mask]
        prot_df = prot_df.loc[keep_idx]
        meta_df = meta_df.loc[keep_idx]
        print(f"  Excluded {n_excl} samples by policy (see paper_utils.policy_exclusion_mask)")

    # Build gene dictionary from DIA-NN report.pg_matrix.tsv header
    gene_dict = {}
    try:
        raw_df = pd.read_csv(
            RAW_PG_MATRIX, sep='\t', nrows=5,
            usecols=['Protein.Group', 'Genes']
        )
        for _, row in raw_df[['Protein.Group', 'Genes']].drop_duplicates().iterrows():
            pg = row['Protein.Group']
            genes = str(row['Genes'])
            gene = genes.split(';')[0] if genes and genes != 'nan' else pg
            gene_dict[pg] = gene

        # If many columns are missing, read more rows
        missing = [c for c in prot_df.columns if c not in gene_dict]
        if len(missing) > 0:
            full_map = pd.read_csv(
                RAW_PG_MATRIX, sep='\t',
                usecols=['Protein.Group', 'Genes']
            ).drop_duplicates(subset='Protein.Group')
            for _, row in full_map.iterrows():
                pg = row['Protein.Group']
                genes = str(row['Genes'])
                gene = genes.split(';')[0] if genes and genes != 'nan' else pg
                gene_dict[pg] = gene
    except Exception:
        pass

    # Columns are canonicalised to base UniProt accessions (see _harmonize_proteomics.py).
    # Extend gene_dict with base-accession keys so canonicalised columns resolve to gene
    # symbols: (a) from the pre-built base-accession->gene map, (b) by canonicalising the
    # protein-group keys already in gene_dict.
    try:
        import json as _json
        with open(str(config.CACHES / 'base_accession_gene_map.json')) as _f:
            _bamap = _json.load(_f)
        for _k, _g in _bamap.items():
            gene_dict.setdefault(_k, _g)
    except Exception:
        pass
    for _pg, _g in list(gene_dict.items()):
        _base = str(_pg).split(';')[0].split('-')[0]
        gene_dict.setdefault(_base, _g)

    # Fallback for any remaining unmapped columns
    for col in prot_df.columns:
        if col not in gene_dict:
            gene_dict[col] = col

    return prot_df, meta_df, gene_dict


def load_validation_metadata(cohort, include_serum=False):
    """Load aligned metadata for a validation cohort.

    Reads from prep_02_align_metadata.py output files which have:
    - Plate+well conflicts resolved
    - Cross-cohort duplicates removed (first occurrence kept)
    - MRD/chemoresponse samples flagged (not in Malignant pooled category)
    - Indexed by Raw file name

    Parameters
    ----------
    cohort : str
        One of 'Val1', 'Val2', 'Val3', 'Val4', 'ValRP'.
    include_serum : bool
        Keep runs measured from serum (default: plasma runs only).

    Returns
    -------
    meta_df : pd.DataFrame
        Metadata indexed by 'Raw' with 'pooled_category' column.
    """
    meta_path = os.path.join(ALIGNED_DIR, f'OvCa_{cohort}_metadata_aligned.txt')
    meta_df = pd.read_csv(meta_path, sep='\t', index_col=0)

    # Apply policy exclusions (no-op for columns a cohort lacks, e.g. ValRP)
    excl_mask = policy_exclusion_mask(meta_df)
    if excl_mask.any():
        print(f"  [{cohort}] Excluded {int(excl_mask.sum())} samples by policy")
    # Serum runs are not part of the main (plasma) analysis; include_serum=True keeps them
    # for the separate serum analysis.
    if not include_serum:
        excl_mask |= is_serum_run(meta_df)
    return meta_df[~excl_mask].copy()


def get_validation_dir(cohort):
    """Return the proteomics directory path for a validation cohort."""
    dirs = {'Val1': VAL1_DIR, 'Val2': VAL2_DIR, 'Val3': VAL3_DIR, 'ValRP': VALRP_DIR, 'Val4': VAL4_DIR}
    return dirs[cohort]


# ---------------------------------------------------------------------------
# Statistical Analysis Classes
# ---------------------------------------------------------------------------

class VolcanoPlotter:
    """T-test based volcano plot analysis between two sample categories.

    Parameters
    ----------
    prot_df : pd.DataFrame
        Proteomics data (samples x proteins).
    meta_df : pd.DataFrame
        Metadata with category column.
    category_col : str
        Column name in meta_df for category labels.
    gene_dict : dict
        Protein.Group -> Gene symbol mapping.
    """

    def __init__(self, prot_df, meta_df, category_col='Sample category', gene_dict=None):
        common = prot_df.index.intersection(meta_df.index)
        self.prot_df = prot_df.loc[common].apply(pd.to_numeric, errors='coerce')
        self.meta_df = meta_df.loc[common]
        self.category_col = category_col
        self.gene_dict = gene_dict or {}
        self.results_ = None

    def run(self, cat1, cat2):
        """Perform t-tests between two categories.

        Parameters
        ----------
        cat1, cat2 : str
            Category labels. Fold change = mean(cat1) - mean(cat2) on log scale.

        Returns
        -------
        pd.DataFrame
            Results with columns: Protein, Gene, FoldChange, pValue, qValue, Significance.
        """
        idx1 = self.meta_df[self.meta_df[self.category_col] == cat1].index
        idx2 = self.meta_df[self.meta_df[self.category_col] == cat2].index

        results = []
        for col in self.prot_df.columns:
            g1 = self.prot_df.loc[idx1, col].dropna()
            g2 = self.prot_df.loc[idx2, col].dropna()
            if len(g1) > 3 and len(g2) > 3:
                stat, pval = stats.ttest_ind(g1, g2, nan_policy='omit')
                fc = g1.mean() - g2.mean()  # log-scale difference
                results.append({
                    'Protein': col,
                    'Gene': self.gene_dict.get(col, col),
                    'FoldChange': fc,
                    'pValue': pval,
                })

        df = pd.DataFrame(results)
        _, df['qValue'], _, _ = multipletests(df['pValue'], method='fdr_bh')
        df['Significance'] = df['qValue'].apply(
            lambda q: 'q < 0.01' if q < 0.01 else ('q < 0.05' if q < 0.05 else 'n.s.')
        )
        df['-log10q'] = -np.log10(df['qValue'].clip(lower=1e-300))
        self.results_ = df
        self.cat1_ = cat1
        self.cat2_ = cat2
        return df

    def plot(self, ax=None, top_n=10, label_top=True, fontsize=7,
             xlim=None, ylim=None, title=None):
        """Draw a publication-ready volcano plot.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
        top_n : int
            Number of top proteins to label.
        label_top : bool
            Whether to label top proteins by name.
        """
        if self.results_ is None:
            raise RuntimeError("Call .run() first.")

        df = self.results_.copy()
        if ax is None:
            fig, ax = plt.subplots(figsize=(4, 4))

        for sig, color in SIGNIFICANCE_COLORS.items():
            mask = df['Significance'] == sig
            ax.scatter(df.loc[mask, 'FoldChange'], df.loc[mask, '-log10q'],
                       c=color, s=8, alpha=0.7, edgecolors='none',
                       label=f'{sig} (n={mask.sum()})', zorder=2)

        ax.axhline(-np.log10(0.05), ls='--', lw=0.6, color='grey', alpha=0.5)
        ax.axvline(0, ls='--', lw=0.6, color='grey', alpha=0.5)

        if label_top and top_n > 0:
            top = df.nsmallest(top_n, 'qValue')
            try:
                from adjustText import adjust_text
                texts = []
                for _, row in top.iterrows():
                    texts.append(ax.text(row['FoldChange'], row['-log10q'],
                                         row['Gene'], fontsize=fontsize,
                                         fontstyle='italic', ha='center'))
                adjust_text(texts, ax=ax,
                            arrowprops=dict(arrowstyle='->', color='grey',
                                            lw=0.5, alpha=0.6),
                            expand_points=(1.5, 1.5))
            except ImportError:
                for _, row in top.iterrows():
                    ax.annotate(row['Gene'],
                                (row['FoldChange'], row['-log10q']),
                                fontsize=fontsize, fontstyle='italic',
                                ha='center', va='bottom')

        cat1_short = CATEGORY_SHORT.get(self.cat1_, self.cat1_)
        cat2_short = CATEGORY_SHORT.get(self.cat2_, self.cat2_)

        # Keep xlabel concise — truncate long category names
        xlabel_cats = f'{cat1_short} / {cat2_short}'
        if len(xlabel_cats) > 30:
            xlabel_cats = ''  # let title carry the comparison info
        ax.set_xlabel(f'log$_{{10}}$ fold change' + (f' ({xlabel_cats})' if xlabel_cats else ''))
        ax.set_ylabel('$-$log$_{{10}}$ q-value')
        if title:
            ax.set_title(title, fontsize=9)
        else:
            ax.set_title(f'{cat1_short} vs {cat2_short}', fontsize=9)
        ax.legend(loc='upper right', frameon=True, framealpha=0.9,
                  fontsize=6, markerscale=1.5)

        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)

        return ax


class AnovaPlotter:
    """ANOVA analysis across multiple sample categories with clustered heatmap.

    Parameters
    ----------
    prot_df : pd.DataFrame
        Proteomics data (samples x proteins).
    meta_df : pd.DataFrame
        Metadata with category column.
    category_col : str
        Column name for group labels.
    gene_dict : dict
        Protein.Group -> Gene symbol mapping.
    """

    def __init__(self, prot_df, meta_df, category_col='Sample category', gene_dict=None):
        common = prot_df.index.intersection(meta_df.index)
        self.prot_df = prot_df.loc[common].apply(pd.to_numeric, errors='coerce')
        self.meta_df = meta_df.loc[common]
        self.category_col = category_col
        self.gene_dict = gene_dict or {}
        self.results_ = None
        self.mean_expr_ = None
        self.clusters_ = None

    def run(self, categories=None, q_threshold=0.01):
        """Perform one-way ANOVA across categories.

        Parameters
        ----------
        categories : list, optional
            Subset of categories to compare. If None, use all.
        q_threshold : float
            FDR threshold for significance.

        Returns
        -------
        pd.DataFrame
            Significant proteins with F-statistic, p-value, q-value.
        """
        if categories is None:
            categories = self.meta_df[self.category_col].dropna().unique().tolist()

        groups = {cat: self.meta_df[self.meta_df[self.category_col] == cat].index
                  for cat in categories}

        results = []
        for col in self.prot_df.columns:
            group_data = [self.prot_df.loc[idx, col].dropna() for idx in groups.values()]
            group_data = [g for g in group_data if len(g) > 2]
            if len(group_data) >= 2:
                f_stat, pval = stats.f_oneway(*group_data)
                results.append({
                    'Protein': col,
                    'Gene': self.gene_dict.get(col, col),
                    'F_statistic': f_stat,
                    'pValue': pval,
                })

        df = pd.DataFrame(results)
        _, df['qValue'], _, _ = multipletests(df['pValue'], method='fdr_bh')
        self.results_ = df
        self.categories_ = categories

        # Compute mean expression per category for significant proteins
        sig_proteins = df[df['qValue'] < q_threshold]['Protein'].tolist()
        mean_data = {}
        for cat in categories:
            idx = groups[cat]
            mean_data[cat] = self.prot_df.loc[idx, sig_proteins].mean()
        self.mean_expr_ = pd.DataFrame(mean_data)

        return df

    def cluster_and_plot(self, ax=None, n_clusters=5, q_threshold=0.01,
                         cmap='RdBu_r', figsize=(8, 10)):
        """Create a clustered heatmap of significant proteins.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
        n_clusters : int
            Number of clusters for hierarchical clustering.
        q_threshold : float
            FDR threshold for significant proteins.

        Returns
        -------
        fig : matplotlib.figure.Figure
        cluster_assignments : pd.DataFrame
        """
        if self.mean_expr_ is None:
            raise RuntimeError("Call .run() first.")

        # Z-score normalize across categories
        z_scores = self.mean_expr_.apply(lambda x: (x - x.mean()) / x.std(), axis=1)
        z_scores = z_scores.dropna()

        # Hierarchical clustering
        Z = linkage(z_scores.values, method='ward', metric='euclidean')
        cluster_labels = fcluster(Z, t=n_clusters, criterion='maxclust')

        z_scores['Cluster'] = cluster_labels
        z_scores = z_scores.sort_values('Cluster')
        clusters = z_scores.pop('Cluster')

        # Rename columns to short names
        col_rename = {cat: CATEGORY_SHORT.get(cat, cat) for cat in z_scores.columns}
        z_plot = z_scores.rename(columns=col_rename)

        # Plot
        fig, (ax_dend, ax_heat) = plt.subplots(
            1, 2, figsize=figsize,
            gridspec_kw={'width_ratios': [0.15, 0.85], 'wspace': 0.02}
        )

        # Dendrogram
        dn = dendrogram(Z, orientation='left', ax=ax_dend, no_labels=True,
                        color_threshold=0, above_threshold_color='grey')
        ax_dend.set_axis_off()

        # Heatmap
        im = ax_heat.imshow(z_plot.values, aspect='auto', cmap=cmap,
                            vmin=-2, vmax=2, interpolation='nearest')
        ax_heat.set_xticks(range(len(z_plot.columns)))
        ax_heat.set_xticklabels(z_plot.columns, rotation=0, fontsize=8)
        ax_heat.set_yticks([])
        ax_heat.set_ylabel(f'{len(z_plot)} significant proteins (q < {q_threshold})')

        # Colorbar
        cbar = fig.colorbar(im, ax=ax_heat, shrink=0.3, pad=0.02)
        cbar.set_label('Z-score', fontsize=7)
        cbar.ax.tick_params(labelsize=6)

        # Cluster color bar on the side
        self.clusters_ = pd.DataFrame({
            'Protein': z_scores.index,
            'Gene': [self.gene_dict.get(p, p) for p in z_scores.index],
            'Cluster': clusters.values
        })

        return fig, self.clusters_


# ---------------------------------------------------------------------------
# Box Plot with Swarm Helper
# ---------------------------------------------------------------------------

def plot_protein_box(prot_df, meta_df, protein, gene_name=None,
                     category_col='Sample category',
                     categories=None, ax=None, show_points=True):
    """Plot a box plot with optional swarm overlay for a single protein.

    Parameters
    ----------
    prot_df : pd.DataFrame
        Proteomics data.
    meta_df : pd.DataFrame
        Metadata.
    protein : str
        Protein column name.
    gene_name : str, optional
        Display name (gene symbol).
    category_col : str
        Column in meta_df for grouping.
    categories : list, optional
        Ordered list of categories to show.
    ax : matplotlib.axes.Axes, optional
    show_points : bool
        Whether to overlay swarm points.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))

    common = prot_df.index.intersection(meta_df.index)
    df = pd.DataFrame({
        'value': pd.to_numeric(prot_df.loc[common, protein], errors='coerce'),
        'category': meta_df.loc[common, category_col],
    }).dropna()

    if categories is None:
        categories = CATEGORY_ORDER

    df = df[df['category'].isin(categories)]
    df['category'] = pd.Categorical(df['category'], categories=categories, ordered=True)
    df = df.sort_values('category')

    palette = {cat: CATEGORY_COLORS.get(cat, '#999999') for cat in categories}

    sns.boxplot(data=df, x='category', y='value', palette=palette, ax=ax,
                width=0.5, linewidth=0.8, fliersize=0,
                boxprops=dict(alpha=0.7))

    if show_points:
        sns.stripplot(data=df, x='category', y='value', palette=palette, ax=ax,
                      size=2, alpha=0.4, jitter=0.25, zorder=1)

    short_labels = [CATEGORY_SHORT.get(c, c) for c in categories]
    ax.set_xticklabels(short_labels, rotation=0)
    ax.set_xlabel('')
    ax.set_ylabel('log$_{10}$ intensity')

    display_name = gene_name or protein
    ax.set_title(display_name, fontsize=9, fontstyle='italic')

    return ax


# ---------------------------------------------------------------------------
# Fold Change Scatter (comparing two volcano results)
# ---------------------------------------------------------------------------

def plot_fc_scatter(volcano1, volcano2, ax=None,
                    label1='Benign vs Malignant', label2='Benign vs MetToOv',
                    top_n=10, fontsize=7):
    """Scatter plot comparing fold changes from two volcano analyses.

    Parameters
    ----------
    volcano1, volcano2 : VolcanoPlotter
        Must have .results_ populated (call .run() first).
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))

    r1 = volcano1.results_.set_index('Protein')
    r2 = volcano2.results_.set_index('Protein')
    common = r1.index.intersection(r2.index)

    df = pd.DataFrame({
        'FC1': r1.loc[common, 'FoldChange'],
        'FC2': r2.loc[common, 'FoldChange'],
        'Gene': r1.loc[common, 'Gene'],
        'q1': r1.loc[common, 'qValue'],
        'q2': r2.loc[common, 'qValue'],
    })

    # Color by significance in both comparisons
    both_sig = (df['q1'] < 0.05) & (df['q2'] < 0.05)
    one_sig = (df['q1'] < 0.05) | (df['q2'] < 0.05)

    ax.scatter(df.loc[~one_sig, 'FC1'], df.loc[~one_sig, 'FC2'],
               c='#CCCCCC', s=8, alpha=0.5, edgecolors='none', label='n.s.')
    ax.scatter(df.loc[one_sig & ~both_sig, 'FC1'],
               df.loc[one_sig & ~both_sig, 'FC2'],
               c='#DD8452', s=10, alpha=0.7, edgecolors='none',
               label='Sig. in one')
    ax.scatter(df.loc[both_sig, 'FC1'], df.loc[both_sig, 'FC2'],
               c='#C44E52', s=12, alpha=0.8, edgecolors='none',
               label='Sig. in both')

    # Diagonal and axes
    lim = max(abs(df['FC1']).max(), abs(df['FC2']).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], 'k--', lw=0.5, alpha=0.4)
    ax.axhline(0, ls='--', lw=0.5, color='grey', alpha=0.3)
    ax.axvline(0, ls='--', lw=0.5, color='grey', alpha=0.3)

    # Pearson correlation
    r, p = stats.pearsonr(df['FC1'], df['FC2'])
    ax.text(0.05, 0.95, f'r = {r:.2f}', transform=ax.transAxes,
            fontsize=7, va='top')

    # Label top proteins
    if top_n > 0:
        df['max_fc'] = df[['FC1', 'FC2']].abs().max(axis=1)
        top = df.nlargest(top_n, 'max_fc')
        try:
            from adjustText import adjust_text
            texts = [ax.text(row['FC1'], row['FC2'], row['Gene'],
                             fontsize=fontsize, fontstyle='italic')
                     for _, row in top.iterrows()]
            adjust_text(texts, ax=ax,
                        arrowprops=dict(arrowstyle='->', color='grey',
                                        lw=0.5, alpha=0.5))
        except ImportError:
            for _, row in top.iterrows():
                ax.annotate(row['Gene'], (row['FC1'], row['FC2']),
                            fontsize=fontsize, fontstyle='italic')

    ax.set_xlabel(f'Fold change ({label1})')
    ax.set_ylabel(f'Fold change ({label2})')
    ax.legend(loc='lower right', fontsize=6, frameon=True, framealpha=0.9)

    return ax


# ---------------------------------------------------------------------------
# ROC Plotting Helper
# ---------------------------------------------------------------------------

def plot_roc_curves(metrics_list, roc_list, dataset_names, ax=None,
                    show_mean=True, title='ROC Curves'):
    """Plot ROC curves for multiple validation cohorts.

    Parameters
    ----------
    metrics_list : list of dict
        Each dict has 'AUC', 'N_samples'.
    roc_list : list of tuple
        Each tuple is (fpr, tpr, thresholds).
    dataset_names : list of str
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.5, 4.5))

    colors = list(COHORT_COLORS.values())[1:]  # skip Discovery color

    for i, (name, roc_data, metrics) in enumerate(
            zip(dataset_names, roc_list, metrics_list)):
        fpr, tpr, _ = roc_data
        color = colors[i % len(colors)]
        ax.plot(fpr, tpr, color=color, lw=1.8,
                label=f'{name} (AUC={metrics["AUC"]:.3f}, n={metrics["N_samples"]})')

    if show_mean and len(roc_list) > 1:
        mean_fpr = np.linspace(0, 1, 100)
        tprs = []
        for fpr, tpr, _ in roc_list:
            tpr_interp = np.interp(mean_fpr, fpr, tpr)
            tpr_interp[0] = 0.0
            tprs.append(tpr_interp)
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs, axis=0)
        mean_auc = np.mean([m['AUC'] for m in metrics_list])

        ax.plot(mean_fpr, mean_tpr, color='#34495e', lw=2.0, ls='--',
                label=f'Mean (AUC={mean_auc:.3f})')
        ax.fill_between(mean_fpr,
                         np.maximum(mean_tpr - std_tpr, 0),
                         np.minimum(mean_tpr + std_tpr, 1),
                         color='#34495e', alpha=0.1)

    ax.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.4)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.set_title(title, fontsize=9)
    ax.legend(loc='lower right', fontsize=6, frameon=True)

    return ax


# ---------------------------------------------------------------------------
# Table 1 Demographics Helper
# ---------------------------------------------------------------------------

CA125_COL = 'CA-125 at the time of blood collection (within 1 week)'
# Clinical O-RADS management: category 4 (10-50% risk) and 5 are referred to gynecologic
# oncology. The O-RADS comparator in Figure 4 C/D uses this rule, not a 0.5 model cut.
ORADS_REFER_FROM = 4
MUC16_PG, WFDC2_PG = 'Q8WXI7', 'Q14508'   # protein groups behind CA-125 and HE4

# rows of the feature-availability matrix: (display label, key)
AVAILABILITY_MODALITIES = [
    ('Proteome panel', 'prot'),
    ('CA125 (MUC16, prot.)', 'muc16'),
    ('HE4 (WFDC2, prot.)', 'wfdc2'),
    ('ORADS (ultrasound)', 'orads'),
    ('CA-125 (serum)', 'ca125'),
]


def _pooled_binary_label(x, cat_mal='Malignant', cat_ben='Benign adnexal mass'):
    """Pooled binary label; MRD / chemoresponse / excluded samples become 'other'."""
    if not isinstance(x, str):
        return x
    if 'MRD' in x or 'chemoresponse' in x or 'Excluded' in x:
        return 'other'
    if 'Malignant' in x or 'Extraovarian' in x:
        return cat_mal
    if 'Benign' in x:
        return cat_ben
    return x


def feature_availability(prot_disc, meta_disc, val_prot, val_meta, cohorts,
                         ca125_col=CA125_COL):
    """Fraction and count of classifiable samples carrying each feature modality.

    Shared by the Supplementary Figure S10 panel A and the notebooks — the proteome panel
    is complete by construction while ultrasound and serum CA-125 are not, which is the
    constraint ADAPT-MS is built around.

    Returns dict(frac, cnt, mods, cohorts, ns).
    """
    cat_mal, cat_ben = 'Malignant', 'Benign adnexal mass'

    def pooled_of(m):
        col = m['pooled_category'] if 'pooled_category' in m.columns else m.get('Sample category')
        return col.apply(_pooled_binary_label)

    def counts(pdf, mdf):
        pooled = pooled_of(mdf)
        idx = mdf[pooled.isin([cat_mal, cat_ben])].index.intersection(pdf.index)
        sub = pdf.loc[idx]
        nan_s = pd.Series(np.nan, index=mdf.index)
        orads = pd.to_numeric(
            mdf['O-RADS V-2'] if 'O-RADS V-2' in mdf.columns else nan_s,
            errors='coerce').reindex(idx)
        ca = pd.to_numeric(
            mdf[ca125_col] if ca125_col in mdf.columns else nan_s,
            errors='coerce').reindex(idx)
        return len(idx), dict(
            orads=int(orads.notna().sum()), ca125=int(ca.notna().sum()),
            muc16=int(sub[MUC16_PG].notna().sum()) if MUC16_PG in sub.columns else 0,
            wfdc2=int(sub[WFDC2_PG].notna().sum()) if WFDC2_PG in sub.columns else 0,
            prot=len(idx))

    all_cohorts = ['Discovery'] + list(cohorts)
    frac = np.zeros((len(AVAILABILITY_MODALITIES), len(all_cohorts)))
    cnt = np.zeros_like(frac, dtype=int)
    ns = {}
    for j, c in enumerate(all_cohorts):
        n, d = (counts(prot_disc, meta_disc) if c == 'Discovery'
                else counts(val_prot[c], val_meta[c]))
        ns[c] = n
        for i, (_, key) in enumerate(AVAILABILITY_MODALITIES):
            cnt[i, j] = d[key]
            frac[i, j] = d[key] / n if n else 0.0
    return dict(frac=frac, cnt=cnt, mods=AVAILABILITY_MODALITIES,
                cohorts=all_cohorts, ns=ns)


def plot_feature_availability(ax, avail, letter=None):
    """Draw the feature-availability matrix produced by `feature_availability`."""
    frac, cnt = avail['frac'], avail['cnt']
    mods, cohorts, ns = avail['mods'], avail['cohorts'], avail['ns']
    im = ax.imshow(frac, cmap=COUNT_CMAP, vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(cohorts)))
    ax.set_xticklabels([f'{c}\n(n={ns[c]})' for c in cohorts], fontsize=6.5)
    ax.set_yticks(range(len(mods)))
    ax.set_yticklabels([m[0] for m in mods], fontsize=6.8)
    for i in range(len(mods)):
        for j in range(len(cohorts)):
            v = frac[i, j]
            ax.text(j, i, f'{v * 100:.0f}%\n{cnt[i, j]}', ha='center', va='center',
                    fontsize=5.3, color='white' if v > 0.55 else '#333333')
    ax.set_title('Feature availability by cohort', fontsize=9)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label('Fraction of samples', fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    ax.tick_params(length=0)
    if letter:
        add_panel_label(ax, letter, x=-0.30, y=1.10)
    return ax


def compute_demographics_table(meta_df, group_col='Sample category',
                               groups=None):
    """Compute a demographics summary table.

    Parameters
    ----------
    meta_df : pd.DataFrame
        Metadata dataframe.
    group_col : str
        Column to group by.
    groups : list, optional
        Ordered list of groups.

    Returns
    -------
    pd.DataFrame
        Formatted demographics table.
    """
    if groups is None:
        groups = CATEGORY_ORDER

    meta = meta_df[meta_df[group_col].isin(groups)].copy()

    rows = []

    # N
    row = {'Variable': 'N'}
    for g in groups:
        row[CATEGORY_SHORT.get(g, g)] = len(meta[meta[group_col] == g])
    row['Total'] = len(meta)
    rows.append(row)

    # Age
    if 'Patient age' in meta.columns:
        meta['Patient age'] = pd.to_numeric(meta['Patient age'], errors='coerce')
        row = {'Variable': 'Age, median [IQR]'}
        for g in groups:
            vals = meta.loc[meta[group_col] == g, 'Patient age'].dropna()
            med = vals.median()
            q25, q75 = vals.quantile(0.25), vals.quantile(0.75)
            row[CATEGORY_SHORT.get(g, g)] = f'{med:.0f} [{q25:.0f}-{q75:.0f}]'
        vals = meta['Patient age'].dropna()
        row['Total'] = f'{vals.median():.0f} [{vals.quantile(0.25):.0f}-{vals.quantile(0.75):.0f}]'
        rows.append(row)

    # BMI
    if 'Body mass index' in meta.columns:
        meta['Body mass index'] = pd.to_numeric(meta['Body mass index'], errors='coerce')
        row = {'Variable': 'BMI, median [IQR]'}
        for g in groups:
            vals = meta.loc[meta[group_col] == g, 'Body mass index'].dropna()
            if len(vals) > 0:
                med = vals.median()
                q25, q75 = vals.quantile(0.25), vals.quantile(0.75)
                row[CATEGORY_SHORT.get(g, g)] = f'{med:.1f} [{q25:.1f}-{q75:.1f}]'
            else:
                row[CATEGORY_SHORT.get(g, g)] = 'N/A'
        vals = meta['Body mass index'].dropna()
        row['Total'] = f'{vals.median():.1f} [{vals.quantile(0.25):.1f}-{vals.quantile(0.75):.1f}]'
        rows.append(row)

    # Menopausal status
    if 'Menopausal status' in meta.columns:
        for status in meta['Menopausal status'].dropna().unique():
            row = {'Variable': f'  {status}'}
            for g in groups:
                subset = meta[meta[group_col] == g]
                n = (subset['Menopausal status'] == status).sum()
                pct = n / len(subset) * 100 if len(subset) > 0 else 0
                row[CATEGORY_SHORT.get(g, g)] = f'{n} ({pct:.0f}%)'
            total_n = (meta['Menopausal status'] == status).sum()
            row['Total'] = f'{total_n} ({total_n/len(meta)*100:.0f}%)'
            rows.append(row)

    # Race
    if 'Race' in meta.columns:
        for race in meta['Race'].dropna().unique():
            row = {'Variable': f'  {race}'}
            for g in groups:
                subset = meta[meta[group_col] == g]
                n = (subset['Race'] == race).sum()
                pct = n / len(subset) * 100 if len(subset) > 0 else 0
                row[CATEGORY_SHORT.get(g, g)] = f'{n} ({pct:.0f}%)'
            total_n = (meta['Race'] == race).sum()
            row['Total'] = f'{total_n} ({total_n/len(meta)*100:.0f}%)'
            rows.append(row)

    # CA-125
    ca125_col = 'CA-125 at the time of blood collection (within 1 week)'
    if ca125_col in meta.columns:
        meta[ca125_col] = pd.to_numeric(meta[ca125_col], errors='coerce')
        row = {'Variable': 'CA-125 (U/mL), median [IQR]'}
        for g in groups:
            vals = meta.loc[meta[group_col] == g, ca125_col].dropna()
            if len(vals) > 0:
                med = vals.median()
                q25, q75 = vals.quantile(0.25), vals.quantile(0.75)
                row[CATEGORY_SHORT.get(g, g)] = f'{med:.0f} [{q25:.0f}-{q75:.0f}]'
            else:
                row[CATEGORY_SHORT.get(g, g)] = 'N/A'
        vals = meta[ca125_col].dropna()
        if len(vals) > 0:
            row['Total'] = f'{vals.median():.0f} [{vals.quantile(0.25):.0f}-{vals.quantile(0.75):.0f}]'
        rows.append(row)

    return pd.DataFrame(rows)


# ======================================================================
# Clinical utility functions
# ======================================================================

def decision_curve_analysis(y_true, y_prob, thresholds=None):
    """Compute net benefit for DCA.

    Parameters
    ----------
    y_true : array-like
        Binary labels, MALIGNANT-POSITIVE convention: 1 = malignant, 0 = benign.
    y_prob : array-like
        Predicted probability of MALIGNANCY. Higher = more likely malignant.
    thresholds : array-like, optional
        Threshold probabilities for malignancy risk. Default 0.01-0.99.

    Returns
    -------
    pd.DataFrame
        Columns: threshold, nb_model, nb_treat_all, nb_treat_none
    """
    if thresholds is None:
        thresholds = np.arange(0.01, 0.99, 0.01)

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)

    rows = []
    for pt in thresholds:
        # Treat (refer for oncologic surgery) when predicted malignancy risk >= pt
        y_pred_mal = (y_prob >= pt).astype(int)      # 1 = predicted malignant

        is_mal = (y_true == 1)  # actual malignant
        tp = np.sum(y_pred_mal & is_mal)
        fp = np.sum(y_pred_mal & ~is_mal)

        nb = (tp / n) - (fp / n) * (pt / (1 - pt)) if pt < 1 else 0

        # Treat all: predict everyone as malignant
        tp_all = is_mal.sum()
        fp_all = (~is_mal).sum()
        nb_all = (tp_all / n) - (fp_all / n) * (pt / (1 - pt)) if pt < 1 else 0

        rows.append({
            'threshold': pt,
            'nb_model': nb,
            'nb_treat_all': nb_all,
            'nb_treat_none': 0.0,
        })

    return pd.DataFrame(rows)


def calibration_curve(y_true, y_prob, n_bins=10):
    """Compute calibration curve data.

    Parameters
    ----------
    y_true : array-like
        Binary labels.
    y_prob : array-like
        Predicted probabilities.
    n_bins : int
        Number of bins.

    Returns
    -------
    pd.DataFrame
        Columns: bin_mid, observed_freq, predicted_mean, count
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if mask.sum() > 0:
            rows.append({
                'bin_mid': (bins[i] + bins[i + 1]) / 2,
                'observed_freq': y_true[mask].mean(),
                'predicted_mean': y_prob[mask].mean(),
                'count': mask.sum(),
            })

    return pd.DataFrame(rows)
