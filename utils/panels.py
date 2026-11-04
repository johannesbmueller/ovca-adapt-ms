"""Panel builders for the walkthrough notebooks.

The notebooks in `notebooks/` reproduce every published panel one at a time. The
analysis in each of them should be readable at a glance, so all of the styling —
figure sizes, font sizes, palettes, label placement — lives here instead of in the
notebook cells.

Each builder returns a `matplotlib.figure.Figure`. In Jupyter a returned figure is
rendered by the cell, so a panel cell is typically a single call:

    panels.fig2_volcano(res_bam_mam, "Benign vs Malignant", "B")

The authoritative figure code remains `src/fig*.py`; those scripts produce
the PDFs that go into the manuscript and are deliberately left untouched. The
builders here mirror them panel for panel so the notebooks and the paper agree.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from utils.paper_utils import (
    add_panel_label, plot_protein_box,
    CATEGORY_ORDER, CATEGORY_SHORT, SIGNIFICANCE_COLORS, DIVERGING_CMAP,
    ORADS_REFER_FROM,
)

try:
    from adjustText import adjust_text
    HAS_ADJUST = True
except ImportError:  # label de-collision is cosmetic; panels still build without it
    HAS_ADJUST = False


# Fold-change scatter categories (Figure 2D). Kept separate from
# SIGNIFICANCE_COLORS, which colours by q-value rather than by comparison.
SCATTER_COLORS = {
    "Sig. both": "#D55E00",
    "Sig. Benign vs Malignant": "#E69F00",
    "Sig. Benign vs MetToOv": "#CC79A7",
    "n.s.": "#CCCCCC",
}


def _label_points(ax, rows, xcol, ycol, fontsize, lw=0.4):
    """Italic gene labels with adjustText de-collision, as used in the paper figures."""
    texts = [ax.text(r[xcol], r[ycol], r["Gene"], fontsize=fontsize, fontstyle="italic")
             for _, r in rows.iterrows()]
    if HAS_ADJUST and texts:
        adjust_text(texts, ax=ax, force_text=(0.3, 0.3),
                    arrowprops=dict(arrowstyle="-", color="grey", lw=lw, alpha=0.6))
    return texts


# ---------------------------------------------------------------------------
# Figure 2 — discovery-cohort proteome
# ---------------------------------------------------------------------------

def fig2_anova_heatmap(anova, meta_df, n_clusters=5, q_threshold=0.01, letter="A"):
    """Panel A — mean per-category z-scores of ANOVA-significant proteins.

    Ward-clustered into `n_clusters` co-regulation clusters, with the dendrogram and
    the coloured cluster bar above the map. Returns (fig, cluster_labels) so the
    notebook can report cluster sizes.
    """
    fig = plt.figure(figsize=(6.2, 2.7))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[0.15, 0.04, 0.81],
                  width_ratios=[1.0, 0.018], hspace=0.02, wspace=0.03,
                  left=0.16, right=0.965, top=0.90, bottom=0.14)
    ax_dend = fig.add_subplot(gs[0, 0])
    ax_clust = fig.add_subplot(gs[1, 0])
    ax_heat = fig.add_subplot(gs[2, 0])
    cax = fig.add_subplot(gs[2, 1])

    z = anova.mean_expr_.apply(lambda x: (x - x.mean()) / x.std(), axis=1).dropna()
    Z = linkage(z.values, method="ward", metric="euclidean")
    clusters = fcluster(Z, t=n_clusters, criterion="maxclust")

    dn = dendrogram(Z, orientation="top", ax=ax_dend, no_labels=True, color_threshold=0,
                    above_threshold_color="grey", leaf_rotation=0)
    ax_dend.set_axis_off()

    cmap = plt.cm.get_cmap("Set2", n_clusters)
    order = clusters[dn["leaves"]]
    for i, c in enumerate(order):
        ax_clust.add_patch(plt.Rectangle((i, 0), 1, 1, color=cmap(c - 1)))
    ax_clust.set_xlim(0, len(order)); ax_clust.set_ylim(0, 1); ax_clust.set_axis_off()
    for cl in range(1, n_clusters + 1):
        idx = np.where(order == cl)[0]
        if len(idx):
            ax_clust.text((idx[0] + idx[-1]) / 2 + 0.5, 0.5, str(cl), ha="center",
                          va="center", fontsize=6, fontweight="bold", color="white")

    short = {cat: CATEGORY_SHORT.get(cat, cat) for cat in z.columns}
    zt = z.iloc[dn["leaves"]].rename(columns=short).T
    im = ax_heat.imshow(zt.values, aspect="auto", cmap=DIVERGING_CMAP,
                        vmin=-2, vmax=2, interpolation="nearest")

    full = {v: k for k, v in CATEGORY_SHORT.items()}
    counts = meta_df["Sample category"].value_counts()
    ax_heat.set_yticks(range(len(zt.index)))
    ax_heat.set_yticklabels(
        [f"{s}\n(n={int(counts.get(full.get(s, s), 0))})" for s in zt.index], fontsize=7)
    ax_heat.set_xticks([])
    ax_heat.set_xlabel(f"{zt.shape[1]} proteins (ANOVA q < {q_threshold})", fontsize=7)
    ax_heat.tick_params(axis="y", length=0)

    cbar = fig.colorbar(im, cax=cax, orientation="vertical")
    cbar.set_label("Z-score", fontsize=6)
    cbar.ax.tick_params(labelsize=5)
    add_panel_label(ax_dend, letter, x=-0.02, y=1.10)
    return fig, clusters


def fig2_volcano(results, title, letter, orientation="vertical", top_n=8,
                 figsize=None, fontsize=5):
    """Panels B and C — q-value-coloured volcano.

    `orientation='horizontal'` rotates the plot 90 degrees so the fold-change axis
    aligns with the scatter in panel D, which is how panel C is placed in the
    published composite.
    """
    if figsize is None:
        figsize = (4.4, 2.9) if orientation == "vertical" else (2.7, 4.9)
    fig, ax = plt.subplots(figsize=figsize)

    df = results.copy()
    df["-log10p"] = -np.log10(df["pValue"].clip(lower=1e-300))
    xlabel, ylabel = "log$_{10}$ fold change", "$-$log$_{10}$ p-value"

    for sig, color in SIGNIFICANCE_COLORS.items():
        m = df["Significance"] == sig
        label = f"{sig} (n={m.sum()})"
        if orientation == "vertical":
            ax.scatter(df.loc[m, "FoldChange"], df.loc[m, "-log10p"],
                       s=6, c=color, alpha=0.6, label=label)
        else:
            ax.scatter(df.loc[m, "-log10p"], df.loc[m, "FoldChange"],
                       s=6, c=color, alpha=0.6, label=label)

    if orientation == "vertical":
        ax.axhline(-np.log10(0.05), ls="--", lw=0.5, color="grey", alpha=0.5)
        ax.axvline(0, ls="-", lw=0.4, color="grey", alpha=0.4)
        ax.set_xlabel(xlabel, fontsize=7); ax.set_ylabel(ylabel, fontsize=7)
    else:
        ax.axvline(-np.log10(0.05), ls="--", lw=0.5, color="grey", alpha=0.5)
        ax.axhline(0, ls="-", lw=0.4, color="grey", alpha=0.4)
        ax.set_xlabel(ylabel, fontsize=7); ax.set_ylabel(xlabel, fontsize=7)

    ax.legend(fontsize=4.5, frameon=False, loc="best", markerscale=0.8, handletextpad=0.3)
    ax.tick_params(labelsize=6)

    top = df.nsmallest(top_n, "pValue")
    xcol, ycol = ("FoldChange", "-log10p") if orientation == "vertical" else ("-log10p", "FoldChange")
    _label_points(ax, top, xcol, ycol, fontsize)

    if orientation == "vertical":
        ax.set_title(title, fontsize=8)
        add_panel_label(ax, letter, x=-0.08, y=1.05)
    else:
        ax.set_title(title, fontsize=8, rotation=-90, x=1.08, y=0.5)
        add_panel_label(ax, letter, x=-0.05, y=1.02)
    fig.tight_layout()
    return fig


def fig2_fc_scatter(volcano_mam, volcano_eom, letter="D", top_n=10):
    """Panel D — the two comparisons' fold changes against each other.

    Points are classified by which comparison they reach q<0.05 in. Returns
    (fig, merged, r, p) so the notebook can report the correlation and the counts.
    """
    r1 = volcano_mam.results_.set_index("Protein")
    r2 = volcano_eom.results_.set_index("Protein")
    common = r1.index.intersection(r2.index)
    merged = pd.DataFrame({
        "FC_MAM": r1.loc[common, "FoldChange"], "FC_EOM": r2.loc[common, "FoldChange"],
        "Gene": r1.loc[common, "Gene"],
        "q_MAM": r1.loc[common, "qValue"], "q_EOM": r2.loc[common, "qValue"]})

    sig_mam, sig_eom = merged["q_MAM"] < 0.05, merged["q_EOM"] < 0.05
    merged["sig_cat"] = "n.s."
    merged.loc[sig_mam & ~sig_eom, "sig_cat"] = "Sig. Benign vs Malignant"
    merged.loc[~sig_mam & sig_eom, "sig_cat"] = "Sig. Benign vs MetToOv"
    merged.loc[sig_mam & sig_eom, "sig_cat"] = "Sig. both"

    fig, ax = plt.subplots(figsize=(4.4, 4.5))
    for cat in ["n.s.", "Sig. Benign vs Malignant", "Sig. Benign vs MetToOv", "Sig. both"]:
        m = merged["sig_cat"] == cat
        ax.scatter(merged.loc[m, "FC_MAM"], merged.loc[m, "FC_EOM"], s=5,
                   c=SCATTER_COLORS[cat], alpha=0.55, label=f"{cat} ({m.sum()})",
                   zorder=2 if cat == "n.s." else 3)

    lim = max(merged[["FC_MAM", "FC_EOM"]].abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.5, alpha=0.3)
    ax.axhline(0, lw=0.3, color="grey", alpha=0.3)
    ax.axvline(0, lw=0.3, color="grey", alpha=0.3)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("FC (Benign vs Malignant)", fontsize=7)
    ax.set_ylabel("FC (Benign vs MetToOv)", fontsize=7)
    ax.tick_params(labelsize=6)

    r_val, p_val = stats.pearsonr(merged["FC_MAM"], merged["FC_EOM"])
    ax.text(0.05, 0.95, f"r = {r_val:.3f}", transform=ax.transAxes, fontsize=6, va="top")
    ax.legend(fontsize=4.5, frameon=False, loc="lower right", markerscale=0.8,
              handletextpad=0.3)

    top = merged.reindex(merged[["FC_MAM", "FC_EOM"]].abs().max(axis=1).nlargest(top_n).index)
    _label_points(ax, top, "FC_MAM", "FC_EOM", fontsize=5, lw=0.3)
    add_panel_label(ax, letter, x=-0.08, y=1.02)
    fig.tight_layout()
    return fig, merged, r_val, p_val


def fig2_marker_box(prot_df, meta_df, protein, gene_name, letter):
    """Panels E-H — log10 intensity of one marker across the four diagnostic categories."""
    fig, ax = plt.subplots(figsize=(2.1, 2.1))
    plot_protein_box(prot_df, meta_df, protein=protein, gene_name=gene_name,
                     category_col="Sample category", categories=CATEGORY_ORDER,
                     ax=ax, show_points=True)
    ax.tick_params(labelsize=5)
    ax.set_ylabel(ax.get_ylabel(), fontsize=5.5)
    ax.set_title(ax.get_title(), fontsize=7)
    add_panel_label(ax, letter, x=-0.20, y=1.10)
    fig.tight_layout()
    return fig



# ---------------------------------------------------------------------------
# Supplementary Figure S4 — classification results
# ---------------------------------------------------------------------------

def _pooled_colors():
    from utils.paper_utils import POOLED_COLORS
    return POOLED_COLORS["Malignant"], POOLED_COLORS["Benign"]


def fig3_schematic(pdf_path, letter="A"):
    """Panel A — the study and classifier schematic, embedded from its drop-in PDF."""
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    try:
        import fitz
        doc = fitz.open(pdf_path)
        page = doc[0]
        bb = None
        for dr in page.get_drawings():
            bb = dr["rect"] if bb is None else bb | dr["rect"]
        for bl in page.get_text("blocks"):
            r = fitz.Rect(bl[:4])
            bb = r if bb is None else bb | r
        if bb is not None:
            bb = (bb + (-4, -4, 4, 4)) & page.rect      # small margin
        pix = page.get_pixmap(dpi=500, alpha=False, clip=bb)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        doc.close()
        ax.imshow(img)
    except Exception as exc:
        ax.text(0.5, 0.5, "Panel A: schematic\n(Figure4A_dropin.pdf)", ha="center",
                va="center", fontsize=9, color="grey", transform=ax.transAxes)
        ax.add_patch(plt.Rectangle((0.005, 0.02), 0.99, 0.96, fill=False, ls="--",
                                   lw=0.8, color="grey", transform=ax.transAxes))
        print(f"schematic not embedded ({exc}); placeholder drawn")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_anchor("N")
    for sp in ax.spines.values():
        sp.set_visible(False)
    add_panel_label(ax, letter, x=-0.02, y=1.0)
    fig.tight_layout()
    return fig


def fig3_roc(methods, ca125_data, cohorts, letter="B", discovery_cv=None):
    """Panel B — mean ROC across cohorts per method.

    The curve is the mean ROC; the legend reports the random-effects summary AUC, which is
    the estimate quoted in the text. A ±1 SD band is drawn for the two headline methods.

    `discovery_cv` is the held-out discovery cross-validation table (from
    `stats_discovery_cv.py`, columns fold/mode/y_mal/p_mal). Passing it adds the internal
    curve, so a reader can compare internal with external performance directly; its legend
    AUC is a random-effects summary over the five folds, matching the validation legend.
    """
    from sklearn.metrics import roc_auc_score, roc_curve
    from utils.paper_utils import METHOD_COLORS

    fig, ax = plt.subplots(figsize=(3.3, 3.3))
    ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4)
    mean_fpr = np.linspace(0, 1, 100)

    for key in reversed(["Oracle", "Clinical", "Predicted", "Basic"]):   # oracle drawn last
        if key not in methods:
            continue
        mi = methods[key]
        tprs = []
        for c in cohorts:
            r = mi["results"][c]
            fpr, tpr, _ = roc_curve(1 - r["true_label_encoded"].values,
                                    1 - r["probability"].values)
            t = np.interp(mean_fpr, fpr, tpr)
            t[0] = 0.0
            tprs.append(t)
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        auc = mi.get("re", {}).get("auc") or np.mean([m["AUC"] for m in mi["metrics"]])
        ax.plot(mean_fpr, mean_tpr, color=mi["color"], lw=1.8, ls=mi["ls"],
                label=f"{mi['short']} ({auc:.3f})")
        if key in ("Clinical", "Oracle"):
            sd = np.std(tprs, axis=0)
            ax.fill_between(mean_fpr, np.maximum(mean_tpr - sd, 0),
                            np.minimum(mean_tpr + sd, 1), color=mi["color"], alpha=0.08)

    if ca125_data:
        y = np.concatenate([1 - d["y_true"] for d in ca125_data.values()])
        s = np.concatenate([d["ca125_vals"] for d in ca125_data.values()])
        if len(np.unique(y)) >= 2 and np.all(np.isfinite(s)):
            fpr, tpr, _ = roc_curve(y, s)
            ax.plot(fpr, tpr, color=METHOD_COLORS["ca125"], lw=1.5, ls="--",
                    label=f"CA-125 ({roc_auc_score(y, s):.3f})")

    if discovery_cv is not None and len(discovery_cv):
        from utils.paper_utils import delong_auc_var, random_effects_auc
        cv = discovery_cv[discovery_cv["mode"] == "oracle"]
        if len(cv):
            fpr, tpr, _ = roc_curve(cv["y_mal"].values, cv["p_mal"].values)
            a, v = zip(*(delong_auc_var(g["y_mal"].values, g["p_mal"].values)
                         for _, g in cv.groupby("fold")))
            re = random_effects_auc(list(a), list(v))
            ax.plot(fpr, tpr, color="#666666", lw=1.6, ls=(0, (4, 1.6)),
                    label=f"Discovery 5-fold CV ({re['auc']:.3f})")

    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (mean across cohorts)", fontsize=9)
    ax.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.9)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def fig3_forest(forest_rows, letter="C"):
    """Panel C — AUC with 95% CI: bootstrap per cohort, random-effects for the summaries."""
    fig, ax = plt.subplots(figsize=(3.5, 4.4))
    y_pos = np.arange(len(forest_rows))[::-1]
    for i, (label, auc, lo, hi, n, color, marker) in enumerate(forest_rows):
        y = y_pos[i]
        ax.plot(auc, y, marker=marker, color=color, markersize=6 if marker == "D" else 5,
                zorder=3)
        ax.hlines(y, lo, hi, colors=color, linewidth=1.2, zorder=2)
        ax.text(hi + 0.008, y, f"{auc:.3f}", va="center", fontsize=6, color="#333333")
    ax.axvline(0.5, ls=":", lw=0.6, color="grey", alpha=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in forest_rows], fontsize=6.5)
    ax.set_ylim(y_pos.min() - 0.7, y_pos.max() + 0.7)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlabel("AUC-ROC")
    ax.set_xlim(0.40, 1.08)
    ax.set_title("AUC with 95% CI - cohorts bootstrap, summary random-effects", fontsize=9)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def fig3_prob_dist(prob_mal, prob_ben, letter="D"):
    """Panel D — predicted-probability distributions by true class."""
    col_mal, col_ben = _pooled_colors()
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    bins = np.linspace(0, 1, 25)
    ax.hist(prob_mal, bins=bins, density=True, alpha=0.55, color=col_mal,
            edgecolor="white", linewidth=0.3, label="Malignant")
    ax.hist(prob_ben, bins=bins, density=True, alpha=0.55, color=col_ben,
            edgecolor="white", linewidth=0.3, label="Benign")
    ax.axvline(0.5, color="black", ls="--", lw=0.8, label="Threshold (0.5)")
    ax.set_xlabel("Predicted probability (malignant)")
    ax.set_ylabel("Density")
    ax.set_title("Prediction distributions", fontsize=9)
    ax.set_xlim(0, 1)
    ax.legend(fontsize=6, frameon=True, loc="upper center")
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def fig3_feature_count(e_summary, letter="E"):
    """Panel E — how many proteins the classifier used per validation sample."""
    feats = e_summary["feats_per_sample"]
    fig, ax = plt.subplots(figsize=(2.4, 2.4))
    ax.hist(feats, bins=18, color="#0072B2", alpha=0.8, edgecolor="white", linewidth=0.3)
    med = int(np.median(feats))
    ax.axvline(med, color="black", ls="--", lw=0.9)
    ax.set_xlabel("Proteins used / sample", fontsize=7.5)
    ax.set_ylabel("Samples", fontsize=7.5)
    ax.set_title(f"Per-sample features (median {med})", fontsize=7.5)
    ax.tick_params(labelsize=6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def fig3_usage_vs_coef(panel_e, e_summary, letter="F"):
    """Panel F — feature usage against mean per-sample ElasticNet coefficient.

    Point size is the absolute coefficient; a negative coefficient means the protein is
    malignancy-associated.
    """
    from matplotlib.lines import Line2D

    col_mal, col_ben = _pooled_colors()
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    if len(panel_e):
        uc = panel_e["usage_pct"].values
        mc = panel_e["mean_coef"].values
        amc = panel_e["abs_mean_coef"].values
        ax.scatter(uc, mc, s=amc / (amc.max() + 1e-9) * 55 + 4,
                   c=np.where(mc < 0, col_mal, col_ben),
                   alpha=0.65, edgecolors="white", linewidth=0.3, zorder=3)
        ax.axhline(0, lw=0.5, color="grey", alpha=0.5, zorder=1)
        texts = [ax.text(r["usage_pct"], r["mean_coef"], r["Gene"], fontsize=5,
                         fontstyle="italic", ha="center", va="center", zorder=5)
                 for _, r in panel_e.nlargest(12, "abs_mean_coef").iterrows()]
        if HAS_ADJUST and texts:
            adjust_text(texts, ax=ax, expand=(1.4, 1.7), max_move=20,
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.4))
        ax.set_xlabel("Feature usage (%)", fontsize=7.5)
        ax.set_ylabel("Mean per-sample coefficient", fontsize=7.5)
        ax.set_title(f"Usage vs coefficient ({e_summary['n_excluded']} not measurable, excl.)",
                     fontsize=7.5)
        ax.tick_params(labelsize=6)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.legend(handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=col_mal,
                   markersize=5, label="Malignant-assoc."),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=col_ben,
                   markersize=5, label="Benign-assoc.")],
            fontsize=5, loc="upper left", frameon=True, framealpha=0.9)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 4 — O-RADS and single-biomarker integration
# ---------------------------------------------------------------------------

def fig4_roc(mm_o, colors, letter="A", verbose=True):
    """Panel A — ROC on the O-RADS-available subset: proteomics, +O-RADS, O-RADS only."""
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, ax = plt.subplots(figsize=(3.1, 3.1))
    ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4)
    for label, s_col, color in [("Proteomics", "p_mal_prot_only", colors["prot"]),
                                ("Proteomics + ORADS", "p_mal_prot_plus_orads", colors["orads"]),
                                ("ORADS only", "p_oradso", colors["oradso"])]:
        d = pd.DataFrame({"y": mm_o["y_mal"], "s": mm_o[s_col]}).dropna()
        if d["y"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(d["y"], d["s"])
        a = roc_auc_score(d["y"], d["s"])
        ax.plot(fpr, tpr, color=color, lw=1.6, label=f"{label} ({a:.3f})")
        if verbose:
            print(f"  {label:20s} n={len(d)} AUC={a:.3f}")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ORADS-available subset (n={len(mm_o)})", fontsize=9)
    ax.legend(loc="lower right", fontsize=6, frameon=True, framealpha=0.9)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def fig4_shift(df, col_left, col_right, lab_left, lab_right, letter, title,
               figsize=(3.9, 2.9), verbose=True):
    """Panel B — per-sample score shift between two models.

    Slope lines in the middle, mirrored histograms of the same two score distributions on
    either side, coloured by true class.
    """
    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D

    col_mal, col_ben = _pooled_colors()
    d = df.dropna(subset=[col_left, col_right]).copy().sort_values(col_left)

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[0.7, 2.4, 0.7], wspace=0.04,
                           left=0.14, right=0.97, top=0.86, bottom=0.16)
    a_hl = fig.add_subplot(gs[0, 0])
    a_sl = fig.add_subplot(gs[0, 1], sharey=a_hl)
    a_hr = fig.add_subplot(gs[0, 2], sharey=a_hl)

    cols = [col_mal if v == 1 else col_ben for v in d["y_mal"]]
    for _, r in d.iterrows():
        a_sl.plot([0, 1], [r[col_left], r[col_right]],
                  color=col_mal if r["y_mal"] == 1 else col_ben, lw=0.5, alpha=0.5, zorder=1)
    a_sl.scatter(np.zeros(len(d)), d[col_left], c=cols, s=8, zorder=2)
    a_sl.scatter(np.ones(len(d)), d[col_right], c=cols, s=8, zorder=2)
    a_sl.axhline(0.5, ls="--", lw=0.7, color="black", alpha=0.6)
    a_sl.set_xticks([0, 1])
    a_sl.set_xticklabels([lab_left, lab_right], fontsize=7)
    a_sl.set_xlim(-0.1, 1.1)
    a_sl.set_title(f"{title} (n={len(d)})", fontsize=9, pad=16)
    a_sl.tick_params(left=False, labelleft=False)

    bins = np.linspace(0, 1, 21)

    def hist_data(v):
        c, e = np.histogram(v, bins=bins)
        return 0.5 * (e[:-1] + e[1:]), c, e[1] - e[0]

    groups = {"L_mal": d.loc[d["y_mal"] == 1, col_left].values,
              "L_ben": d.loc[d["y_mal"] == 0, col_left].values,
              "R_mal": d.loc[d["y_mal"] == 1, col_right].values,
              "R_ben": d.loc[d["y_mal"] == 0, col_right].values}
    mx = max([np.histogram(v, bins=bins)[0].max() if len(v) else 0
              for v in groups.values()] + [1])

    for v, c in [(groups["L_mal"], col_mal), (groups["L_ben"], col_ben)]:
        if len(v):
            ce, ct, h = hist_data(v)
            a_hl.barh(ce, -ct, height=h * 0.95, color=c, alpha=0.6,
                      edgecolor="white", linewidth=0.3)
    a_hl.set_xlim(-mx * 1.05, 0)
    a_hl.axhline(0.5, ls="--", lw=0.7, color="black", alpha=0.6)
    a_hl.set_ylim(-0.02, 1.02)
    a_hl.set_ylabel("P(malignant)")
    for sp in ("top", "right", "bottom"):
        a_hl.spines[sp].set_visible(False)
    a_hl.set_xticks([-mx, 0])
    a_hl.set_xticklabels([str(int(mx)), ""], fontsize=6)
    a_hl.tick_params(axis="x", length=2)

    for v, c in [(groups["R_mal"], col_mal), (groups["R_ben"], col_ben)]:
        if len(v):
            ce, ct, h = hist_data(v)
            a_hr.barh(ce, ct, height=h * 0.95, color=c, alpha=0.6,
                      edgecolor="white", linewidth=0.3)
    a_hr.set_xlim(0, mx * 1.05)
    a_hr.axhline(0.5, ls="--", lw=0.7, color="black", alpha=0.6)
    a_hr.set_ylim(-0.02, 1.02)
    for sp in ("top", "left", "bottom"):
        a_hr.spines[sp].set_visible(False)
    a_hr.set_xticks([0, mx])
    a_hr.set_xticklabels(["", str(int(mx))], fontsize=6)
    a_hr.tick_params(axis="x", length=2, labelleft=False, left=False)

    a_sl.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col_mal,
               markersize=5, label="Malignant"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col_ben,
               markersize=5, label="Benign")],
        fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
        ncol=2, handlelength=1.0, columnspacing=1.0)
    add_panel_label(a_hl, letter, x=-0.25, y=1.06)

    if verbose:
        l, r = d[col_left] >= 0.5, d[col_right] >= 0.5
        mal, ben = d["y_mal"] == 1, d["y_mal"] == 0
        print(f'  {letter}: {lab_left.replace(chr(10), " ")} -> '
              f'{lab_right.replace(chr(10), " ")}  n={len(d)} | '
              f'malignant newly correct {int((mal & ~l & r).sum())}, '
              f'newly missed {int((mal & l & ~r).sum())} | '
              f'benign newly correct {int((ben & l & ~r).sum())}, '
              f'new false positives {int((ben & ~l & r).sum())}')
    return fig


def fig4_matched_bars(bar_data, colors, letter="E"):
    """Panel E — proteomics against each comparator on their matched 1:1 subsets."""
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    x = np.arange(len(bar_data))
    w = 0.38
    for k, bd in enumerate(bar_data):
        ax.bar(x[k] - w / 2, bd["ap"], w, color=colors["prot"], edgecolor="white", lw=0.5)
        ax.plot([x[k] - w / 2] * 2, [bd["ap_lo"], bd["ap_hi"]], color="#333", lw=0.8)
        ax.bar(x[k] + w / 2, bd["am"], w, color=bd["color"], edgecolor="white", lw=0.5)
        ax.plot([x[k] + w / 2] * 2, [bd["am_lo"], bd["am_hi"]], color="#333", lw=0.8)
        ax.text(x[k] - w / 2, bd["ap"] + 0.015, f"{bd['ap']:.2f}", ha="center",
                va="bottom", fontsize=5)
        ax.text(x[k] + w / 2, bd["am"] + 0.015, f"{bd['am']:.2f}", ha="center",
                va="bottom", fontsize=5)
    ax.axhline(0.5, ls=":", lw=0.6, color="grey", alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{bd['name']}\n(n={bd['n']})" for bd in bar_data], fontsize=6)
    ax.set_ylabel("AUC-ROC (matched subset)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Proteomics vs comparator, matched 1:1", fontsize=9, pad=16)
    ax.legend(handles=[Patch(facecolor=colors["prot"], label="ADAPT-MS proteomics"),
                       Patch(facecolor="#999999", label="Comparator method")],
              fontsize=5.8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=2, handlelength=1.2, columnspacing=1.0)
    add_panel_label(ax, letter, x=-0.055)
    fig.tight_layout()
    return fig


# O-RADS categories are drawn at fixed heights: 1-3 below the referral boundary at 0.5,
# 4-5 above it, so the dashed line on the left is the clinical rule.
_ORADS_Y = {1: 0.05, 2: 0.18, 3: 0.36, 4: 0.64, 5: 0.86}
_ORADS_BAND = 0.05        # half-height of each category's spread


def fig4_clinical_shift(clin, letter="C", figsize=(4.2, 3.0), verbose=True):
    """Panel C -- clinical O-RADS rule against the combined model, in the style of B.

    Left: each patient at her O-RADS category; the dashed line between 3 and 4 is the
    referral rule (4-5 go to gynecologic oncology). Right: P(malignant) from proteomics +
    O-RADS, with the dashed line at the threshold that matches the rule's sensitivity, so
    both sides refer the same share of cancers and differ only in what they do to benign
    masses. A dotted line marks the 0.5 model cut for reference.

    Within each category patients are spread in the order of their right-hand score, so
    the lines do not cross inside a category.
    """
    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D

    col_mal, col_ben = _pooled_colors()
    d = clin["data"].copy()
    thr = clin["thr"]["comb"]
    right = "p_mal_prot_plus_orads"

    d = d.sort_values(["orads_int", right])
    d["y_left"] = np.nan
    for k, g in d.groupby("orads_int"):
        c = _ORADS_Y[int(k)]
        off = (np.linspace(-_ORADS_BAND, _ORADS_BAND, len(g)) if len(g) > 1
               else np.zeros(1))
        d.loc[g.index, "y_left"] = c + off

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[0.7, 2.4, 0.7], wspace=0.04,
                           left=0.16, right=0.88, top=0.86, bottom=0.16)
    a_hl = fig.add_subplot(gs[0, 0])
    a_sl = fig.add_subplot(gs[0, 1])
    a_hr = fig.add_subplot(gs[0, 2])
    for a in (a_hl, a_sl, a_hr):
        a.set_ylim(-0.02, 1.02)

    cols = [col_mal if v == 1 else col_ben for v in d["y_mal"]]
    for _, r in d.iterrows():
        a_sl.plot([0, 1], [r["y_left"], r[right]],
                  color=col_mal if r["y_mal"] == 1 else col_ben, lw=0.5, alpha=0.5,
                  zorder=1)
    a_sl.scatter(np.zeros(len(d)), d["y_left"], c=cols, s=8, zorder=2)
    a_sl.scatter(np.ones(len(d)), d[right], c=cols, s=8, zorder=2)
    # each side's own decision line, drawn only on its own side
    a_sl.plot([-0.1, 0.12], [0.5, 0.5], ls="--", lw=0.7, color="black", alpha=0.6)
    a_sl.plot([0.88, 1.1], [thr, thr], ls="--", lw=0.7, color="black", alpha=0.6)
    a_sl.plot([0.88, 1.1], [0.5, 0.5], ls=":", lw=0.6, color="grey", alpha=0.7)
    o, c_ = clin["ops"]["orads"], clin["ops"]["comb"]
    nm, nb = int(d["y_mal"].sum()), int((d["y_mal"] == 0).sum())
    a_sl.set_xticks([0, 1])
    a_sl.set_xticklabels(
        [f"O-RADS (refer {ORADS_REFER_FROM}–5)\nreferred: {o['malignant_referred']}/{nm}"
         f" mal, {o['benign_referred']}/{nb} ben",
         f"Proteomics + O-RADS\nreferred: {c_['malignant_referred']}/{nm} mal, "
         f"{c_['benign_referred']}/{nb} ben"], fontsize=6)
    a_sl.set_xlim(-0.1, 1.1)
    a_sl.set_yticks([])
    a_sl.set_title(f"Clinical O-RADS rule vs combined model (n={len(d)})",
                   fontsize=9, pad=16)

    # left: counts per O-RADS category, mirrored
    cats = sorted(d["orads_int"].unique())
    mx = 1
    for k in cats:
        g = d[d["orads_int"] == k]
        mx = max(mx, int((g["y_mal"] == 1).sum()), int((g["y_mal"] == 0).sum()))
    bins = np.linspace(0, 1, 21)
    mx = max(mx, max(np.histogram(d.loc[d["y_mal"] == v, right], bins=bins)[0].max()
                     for v in (0, 1)))
    # malignant in the upper half of each category's band, benign in the lower half, so
    # the two counts sit side by side rather than overprinting
    for k in cats:
        g = d[d["orads_int"] == k]
        for v, c, off in ((1, col_mal, +0.5), (0, col_ben, -0.5)):
            a_hl.barh(_ORADS_Y[int(k)] + off * _ORADS_BAND, -int((g["y_mal"] == v).sum()),
                      height=_ORADS_BAND * 0.95, color=c, alpha=0.75,
                      edgecolor="white", linewidth=0.3)
    a_hl.set_xlim(-mx * 1.05, 0)
    a_hl.axhline(0.5, ls="--", lw=0.7, color="black", alpha=0.6)
    a_hl.set_yticks([_ORADS_Y[int(k)] for k in cats])
    a_hl.set_yticklabels([str(int(k)) for k in cats], fontsize=6.5)
    a_hl.set_ylabel("O-RADS category")
    for sp in ("top", "right", "bottom"):
        a_hl.spines[sp].set_visible(False)
    a_hl.set_xticks([-mx, 0])
    a_hl.set_xticklabels([str(int(mx)), ""], fontsize=6)
    a_hl.tick_params(axis="x", length=2)

    # right: P(malignant) histogram, as in panel C, with its axis on the right
    for v, c in ((1, col_mal), (0, col_ben)):
        cnt, e = np.histogram(d.loc[d["y_mal"] == v, right], bins=bins)
        a_hr.barh(0.5 * (e[:-1] + e[1:]), cnt, height=(e[1] - e[0]) * 0.95, color=c,
                  alpha=0.6, edgecolor="white", linewidth=0.3)
    a_hr.set_xlim(0, mx * 1.05)
    a_hr.axhline(thr, ls="--", lw=0.7, color="black", alpha=0.6)
    a_hr.axhline(0.5, ls=":", lw=0.6, color="grey", alpha=0.7)
    a_hr.yaxis.tick_right()
    a_hr.yaxis.set_label_position("right")
    a_hr.set_ylabel("P(malignant)")
    a_hr.tick_params(axis="y", labelsize=6)
    for sp in ("top", "left", "bottom"):
        a_hr.spines[sp].set_visible(False)
    a_hr.set_xticks([0, mx])
    a_hr.set_xticklabels(["", str(int(mx))], fontsize=6)
    a_hr.tick_params(axis="x", length=2)

    a_sl.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col_mal,
               markersize=5, label="Malignant"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col_ben,
               markersize=5, label="Benign"),
        Line2D([0], [0], ls="--", color="black", lw=0.7,
               label=f"decision (t={thr:.2f}, sens-matched)"),
        Line2D([0], [0], ls=":", color="grey", lw=0.6, label="0.5")],
        fontsize=5.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
        ncol=4, handlelength=1.2, columnspacing=0.8)
    add_panel_label(a_hl, letter, x=-0.55, y=1.06)

    if verbose:
        mal, ben = d["y_mal"] == 1, d["y_mal"] == 0
        l = d["orads_int"] >= ORADS_REFER_FROM
        r = d[right] >= thr
        print(f"  {letter}: O-RADS >= {ORADS_REFER_FROM} -> proteomics + O-RADS at "
              f"t={thr:.3f}  n={len(d)} | malignant newly referred "
              f"{int((mal & ~l & r).sum())}, newly missed {int((mal & l & ~r).sum())} | "
              f"benign newly spared {int((ben & l & ~r).sum())}, newly referred "
              f"{int((ben & ~l & r).sum())}")
    return fig


def fig4_matched_specificity(clin, colors, letter="D", figsize=(2.7, 2.9)):
    """Panel D -- specificity of each method at the sensitivity of the O-RADS >= 4 rule.

    Bars: specificity with the threshold chosen on the scored samples; whiskers: bootstrap
    95% CI with the threshold re-chosen in every resample. Open diamonds: leave-one-cohort-
    out threshold (set on the other cohorts at their own O-RADS >= 4 sensitivity). The
    number under each bar is how many of the benign masses that method refers to surgery.
    """
    from matplotlib.lines import Line2D
    t = clin["table"].set_index("key")
    order = [("orads", f"O-RADS\n≥{ORADS_REFER_FROM}", colors["oradso"]),
             ("prot", "Proteomics", colors["prot"]),
             ("comb", "Proteomics\n+ O-RADS", colors["orads"])]
    nb = int(t.loc["orads", "benign_referred"] + t.loc["orads", "benign_spared"])

    fig, ax = plt.subplots(figsize=figsize)
    for i, (k, lab, col) in enumerate(order):
        r = t.loc[k]
        ax.bar(i, r["specificity"], 0.62, color=col, edgecolor="white", lw=0.5)
        ax.plot([i, i], [r["spec_lo"], r["spec_hi"]], color="#333", lw=0.8)
        ax.text(i, r["spec_hi"] + 0.02, f"{r['specificity']:.2f}", ha="center",
                va="bottom", fontsize=6)
        ax.text(i, 0.03, f"{int(r['benign_referred'])}/{nb}\nbenign\nreferred",
                ha="center", va="bottom", fontsize=5, color="white", fontweight="bold")
        if k != "orads" and np.isfinite(r.get("loco_specificity", np.nan)):
            ax.plot(i, r["loco_specificity"], marker="D", mfc="white", mec="#333",
                    ms=4, mew=0.8, zorder=3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o[1] for o in order], fontsize=6.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Specificity")
    ax.set_title(f"At O-RADS ≥{ORADS_REFER_FROM} sensitivity "
                 f"({clin['target']:.3f})", fontsize=9, pad=16)
    ax.legend(handles=[Line2D([0], [0], color="#333", lw=0.8,
                              label="95% CI (bootstrap)"),
                       Line2D([0], [0], marker="D", ls="", mfc="white", mec="#333",
                              ms=4, label="leave-one-cohort-out")],
              fontsize=5.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=2, handlelength=1.2, columnspacing=0.8)
    add_panel_label(ax, letter, x=-0.22)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 4 F/G and the standalone epithelial analysis
# ---------------------------------------------------------------------------
# Inputs from nbutils.fig4_epithelial_inputs. Figure 4 F and G are fig4_epi_roc and
# fig4_epi_delta; the other four appear only in the standalone epithelial figure and in
# the supplementary O-RADS clinical-utility figure (fig4_epi_composition).

def fig4_epi_composition(m, cohorts, letter="A"):
    """Histology-resolved composition per validation cohort, stacked."""
    from utils.paper_utils import POOLED_COLORS, OKABE_ITO
    order = ["benign", "epithelial", "non-epithelial", "other-malignant"]
    colors = {"benign": POOLED_COLORS["Benign"], "epithelial": POOLED_COLORS["Malignant"],
              "non-epithelial": OKABE_ITO["purple"], "other-malignant": OKABE_ITO["grey"]}
    comp = m.groupby(["cohort", "hist"]).size().unstack(fill_value=0).reindex(cohorts)

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    bottom = np.zeros(len(cohorts))
    for h in order:
        if h not in comp.columns:
            continue
        v = comp[h].values
        ax.bar(range(len(cohorts)), v, bottom=bottom, color=colors[h], edgecolor="white",
               lw=0.5, label=h)
        for i, (vi, bi) in enumerate(zip(v, bottom)):
            if vi > 0:
                ax.text(i, bi + vi / 2, str(int(vi)), ha="center", va="center", fontsize=5.5,
                        color="white" if h != "other-malignant" else "#333333")
        bottom += v
    ax.set_xticks(range(len(cohorts)))
    ax.set_xticklabels(cohorts, fontsize=7)
    ax.set_ylabel("Samples")
    ax.set_title("Histology-resolved composition (ValRP not resolvable)", fontsize=9)
    ax.legend(fontsize=5.8, frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def fig4_epi_roc(epi_or, roc_specs, letter="F"):
    """ROC of proteomics / proteomics+O-RADS / O-RADS on the epithelial O-RADS subset."""
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4)
    for label, col, color in roc_specs:
        d = epi_or[["y_mal", col]].dropna()
        fpr, tpr, _ = roc_curve(d["y_mal"], d[col])
        ax.plot(fpr, tpr, color=color, lw=1.6,
                label=f"{label} ({roc_auc_score(d['y_mal'], d[col]):.3f})")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f'Epithelial + O-RADS (n={len(epi_or)}, '
                 f'{int((epi_or["y_mal"] == 1).sum())} epithelial)', fontsize=9, pad=10)
    ax.legend(loc="lower right", fontsize=6, frameon=True, framealpha=0.9)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def _wrap_label(name, width=13):
    out, line = [], ""
    for w in str(name).split(" "):
        if line and len(line) + 1 + len(w) > width:
            out.append(line); line = w
        else:
            line = f"{line} {w}".strip()
    out.append(line)
    return "\n".join(out)


def fig4_epi_delta(summary, letter="G"):
    """Per-method AUC gain from restricting the malignant set to epithelial lineage."""
    order = summary.sort_values("delta")
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    y = np.arange(len(order))
    ax.barh(y, order["delta"], color=list(order["color"]), edgecolor="white", lw=0.5,
            height=0.6)
    for i, (_, r) in enumerate(order.iterrows()):
        off = 0.004 if r["delta"] >= 0 else -0.004
        ax.text(r["delta"] + off, i, f"{r['delta']:+.3f}", va="center",
                ha="left" if r["delta"] >= 0 else "right", fontsize=6)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([_wrap_label(n) for n in order["method"]], fontsize=6.5)
    ax.set_xlabel("$\\Delta$AUC (epithelial-only $-$ all malignant)")
    ax.set_title("Gain from restricting to epithelial", fontsize=9, pad=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    pad = max(0.01, float(np.nanmax(np.abs(order["delta"]))) * 0.35)
    ax.set_xlim(min(0, float(np.nanmin(order["delta"]))) - pad,
                max(0, float(np.nanmax(order["delta"]))) + pad)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


