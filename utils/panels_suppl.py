"""Panel builders for the supplementary figures S1-S11.

Companion to `utils/panels.py` (main figures). Same contract: each builder takes prepared
inputs and returns a `matplotlib.figure.Figure`, so both a `src/figS*.py` generator and a
notebook cell are one call per panel and cannot draw different things.

Inputs come from `utils/nbutils.py` (`figS1_pca`, `figS2_inputs`, `figS3_enrichment`,
`figS5_topn`, `figS8_inputs`, `figS9_inputs`, `figS10_inputs`, `figS11_inputs`,
`figS6_inputs`, `figS7_inputs`). Nothing here reads a file.

The S4 builders are the exception: they are driven straight from `metadata_significance`,
`coexpression_graph` and the confounding table rather than one `figS4_inputs` call, because
that figure keeps a notebook-style assembly.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from adjustText import adjust_text
    HAS_ADJUST = True
except ImportError:  # label de-collision is cosmetic; panels still build without it
    HAS_ADJUST = False

from utils.paper_utils import (add_panel_label, SIGNIFICANCE_COLORS,
                               CATEGORY_ORDER, CATEGORY_SHORT,
                               CATEGORY_COLORS, COHORT_COLORS, SEQUENTIAL_CMAP)


# ---------------------------------------------------------------------------
# Supplementary Figure S1 — batch-correction QC by PCA
# ---------------------------------------------------------------------------

class PCAPanels:
    """The nine Supplementary Figure S1 panels over one pair of PCAs.

    Built by `nbutils.figS1_pca`, which does the imputation and the fits. Each method
    draws one standalone panel and returns its figure. `which` selects the matrix:
    'uncorrected' for the top row, 'corrected' for the rest.
    """

    BATCH_ORDER = ["B1", "B2", "B3"]
    BATCH_MARKERS = {"B1": "o", "B2": "^", "B3": "s"}
    FIGSIZE = (3.8, 3.5)

    def __init__(self, pc_corrected, var_corrected, pc_uncorrected, var_uncorrected,
                 plate_col, plates, plate_colors, acq_dates, acq_colors,
                 expression, gene_to_col):
        self.pc = {"corrected": pc_corrected, "uncorrected": pc_uncorrected}
        self.var = {"corrected": var_corrected, "uncorrected": var_uncorrected}
        self.plate_col = plate_col
        self.plates = plates
        self.plate_colors = plate_colors
        self.acq_dates = acq_dates
        self.acq_colors = acq_colors
        self.expression = expression
        self.gene_to_col = gene_to_col

    def _start(self, which):
        fig, ax = plt.subplots(figsize=self.FIGSIZE)
        return fig, ax, self.pc[which], self.var[which]

    @staticmethod
    def _finish(fig, ax, ve, title, letter):
        ax.set_xlabel(f"PC1 ({ve[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({ve[1]:.1f}%)")
        ax.set_title(title, fontsize=9)
        add_panel_label(ax, letter)
        fig.tight_layout()
        return fig

    def by_category(self, which, letter, title=None):
        """Panels A and D — coloured by diagnostic category."""
        fig, ax, df, ve = self._start(which)
        for cat in CATEGORY_ORDER:
            m = df["Sample category"] == cat
            ax.scatter(df.loc[m, "PC1"], df.loc[m, "PC2"], c=CATEGORY_COLORS[cat],
                       s=8, alpha=0.55, edgecolors="none",
                       label=CATEGORY_SHORT.get(cat, cat), zorder=2)
        ax.legend(loc="best", fontsize=6, frameon=False, markerscale=1.5,
                  handletextpad=0.3)
        return self._finish(fig, ax, ve,
                            title or f"{which.capitalize()} - sample category", letter)

    def by_time(self, which, letter, title=None):
        """Panels B and E — coloured by acquisition date, earliest to latest."""
        fig, ax, df, ve = self._start(which)
        for d in self.acq_dates:
            m = df["__acq"] == d
            ax.scatter(df.loc[m, "PC1"], df.loc[m, "PC2"], c=[self.acq_colors[d]], s=8,
                       alpha=0.6, edgecolors="none", label=f"{d} (n={int(m.sum())})",
                       zorder=2)
        ax.legend(loc="best", fontsize=5.5, frameon=False, markerscale=1.4,
                  handletextpad=0.3, title="Acquisition date", title_fontsize=6)
        return self._finish(fig, ax, ve,
                            title or f"{which.capitalize()} - acquisition time", letter)

    def by_plate(self, which, letter, title=None):
        """Panels C and F — colour is the plate, marker is the ComBat batch."""
        from matplotlib.lines import Line2D
        fig, ax, df, ve = self._start(which)
        if self.plate_col in df.columns and self.plates:
            for b in self.BATCH_ORDER:
                for p in self.plates:
                    m = ((df[self.plate_col].astype(str) == p)
                         & (df["__combat_batch"] == b))
                    if m.any():
                        ax.scatter(df.loc[m, "PC1"], df.loc[m, "PC2"],
                                   c=[self.plate_colors[p]],
                                   marker=self.BATCH_MARKERS[b], s=9, alpha=0.6,
                                   edgecolors="none", zorder=2)
            batch_h = [Line2D([0], [0], marker=self.BATCH_MARKERS[b], color="w",
                              markerfacecolor="#444", markersize=6, label=b)
                       for b in self.BATCH_ORDER]
            ax.add_artist(ax.legend(handles=batch_h, loc="upper right", fontsize=6,
                                    frameon=False, title="ComBat batch",
                                    title_fontsize=6, handletextpad=0.3))
            plate_h = [Line2D([0], [0], marker="o", color="w",
                              markerfacecolor=self.plate_colors[p], markersize=4,
                              label=p) for p in self.plates]
            ax.legend(handles=plate_h, loc="lower left", fontsize=3.5, frameon=False,
                      ncol=3, handletextpad=0.2, columnspacing=0.3,
                      title=f"Plate (n={len(self.plates)})", title_fontsize=4)
        else:
            ax.text(0.5, 0.5, "plate ID not in metadata", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color="grey")
        return self._finish(fig, ax, ve,
                            title or f"{which.capitalize()} - plate / ComBat batch", letter)

    def by_protein(self, gene, letter, which="corrected"):
        """Panels G-I — corrected space coloured by one protein's intensity."""
        fig, ax, df, ve = self._start(which)
        col = self.gene_to_col.get(gene)
        if col is None:
            ax.text(0.5, 0.5, f"{gene}\nnot found", transform=ax.transAxes, ha="center",
                    va="center", fontsize=8, color="grey")
            return self._finish(fig, ax, ve, f"ComBat-corrected - {gene}", letter)
        v = self.expression[col].reindex(df.index)
        ok = v.notna()
        ax.scatter(df.loc[~ok, "PC1"], df.loc[~ok, "PC2"], c="#dddddd", s=6, alpha=0.5,
                   edgecolors="none", zorder=1)                    # undetected = grey
        sc = ax.scatter(df.loc[ok, "PC1"], df.loc[ok, "PC2"], c=v[ok].values,
                        cmap=SEQUENTIAL_CMAP, s=9, alpha=0.85, edgecolors="none",
                        zorder=2)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=5)
        cb.set_label(f"{gene} (log10)", fontsize=6)
        return self._finish(fig, ax, ve,
                            f"ComBat-corrected - {gene} (n={int(ok.sum())})", letter)


# ---------------------------------------------------------------------------
# Supplementary Figure S5 — feature-count sensitivity
# ---------------------------------------------------------------------------

S5_MODE_TITLES = {"basic": "Basic (non-sequential)", "oracle": "Oracle (sequential)"}
S5_METRIC_PRETTY = {"AUC": "AUC", "Sens": "Sensitivity", "Spec": "Specificity",
                    "PPV": "PPV", "NPV": "NPV"}
S5_METRIC_YLIM = {"AUC": (0.55, 0.90), "Sens": (0.0, 1.05), "Spec": (0.0, 1.05),
                  "PPV": (0.0, 1.05), "NPV": (0.0, 1.05)}


def figS5_legend_handles(cohorts):
    """Cohort colours plus the black mean line — the legend all S5 panels share."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COHORT_COLORS.get(c, "#888"), marker="o", label=c,
                      lw=1.4, markersize=4) for c in cohorts]
    handles.append(Line2D([], [], color="black", marker="o", label="Mean", lw=2.0,
                          markersize=4.5))
    return handles


def figS5_metric(data, mode, metric, letter, cohorts, topn_grid, handles=None):
    """Panels A-J — one metric against feature count, for one configuration.

    In the composite the metrics are rows and the two configurations are columns, so the
    letters run A/B = AUC, C/D = sensitivity, E/F = specificity, G/H = PPV, I/J = NPV.
    """
    fig, ax = plt.subplots(figsize=(3.0, 3.2))

    for cohort in cohorts:
        ax.plot(topn_grid, data[mode][cohort][metric], "o-",
                color=COHORT_COLORS.get(cohort, "#888888"), lw=1.4, markersize=3.5,
                label=cohort, alpha=0.85)
    ax.plot(topn_grid, data[mode]["Mean"][metric], "o-", color="black", lw=2.0,
            markersize=4.5, label="Mean")

    if metric == "AUC":
        mean_vals = np.array(data[mode]["Mean"]["AUC"])
        best = int(np.nanargmax(mean_vals))
        ax.axvline(topn_grid[best], color="#888888", ls=":", lw=0.8, alpha=0.7)
        # anchored to the axes, not to the point: near the top of the grid a point-anchored
        # annotation sits on the curve and clips at the right edge
        ax.text(0.97, 0.04,
                f"best topn={topn_grid[best]}" + chr(10) + f"AUC={mean_vals[best]:.3f}",
                transform=ax.transAxes, fontsize=6.5, color="#444", ha="right",
                va="bottom")

    ax.set_title(f"{S5_METRIC_PRETTY[metric]} - {S5_MODE_TITLES[mode]}", fontsize=9)
    ax.set_ylabel(S5_METRIC_PRETTY[metric], fontsize=9, fontweight="bold")
    ax.set_xlabel("topn (per-split top features)", fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks(topn_grid)
    ax.set_xticklabels([str(t) for t in topn_grid], fontsize=6.5, rotation=45,
                       ha="right")
    ax.set_ylim(*S5_METRIC_YLIM[metric])
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(True, alpha=0.3, lw=0.4)
    add_panel_label(ax, letter, x=-0.22, y=1.06, fontsize=10)

    fig.tight_layout(rect=[0, 0.14, 1, 1])
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                   fontsize=7, bbox_to_anchor=(0.5, 0.0))
    return fig


def figS5_roc(caches, mode, letter, cohorts, topn_grid, verbose=True):
    """Panels K and L — pooled-validation ROC per feature count.

    One curve per topn setting, so the whole curve and not only the AUC is visible. Reads
    the committed pooled-score table when present, else the per-topn pickles.
    """
    import pickle
    from sklearn.metrics import roc_auc_score, roc_curve
    from utils.nbutils import prediction_source

    src, kind = prediction_source(caches)
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4)

    pooled = None
    if kind == "predictions" and (src / "topn_pooled_scores.tsv").exists():
        pooled = pd.read_csv(src / "topn_pooled_scores.tsv", sep="\t")
        pooled = pooled[(pooled["mode"] == mode) & (pooled["cohort"].isin(cohorts))]

    for i, n in enumerate(topn_grid):
        if pooled is not None:
            d = pooled[pooled["topn"] == n]
            if not len(d):
                continue
            y, s = d["y_mal"].to_numpy(), d["p_mal"].to_numpy()
        else:
            f = Path(src) / f"ADAPT_MS_V2_topn{n}_{mode}_results.pkl"
            if not f.exists():
                continue
            with open(f, "rb") as fh:
                results = pickle.load(fh)["all_results"]
            yt, yp = [], []
            for c in cohorts:
                if c in results:
                    r = results[c]
                    yt.append(1 - r["true_label_encoded"].values)   # 1 = malignant
                    yp.append(1 - r["probability"].values)          # P(malignant)
            if not yt:
                continue
            y, s = np.concatenate(yt), np.concatenate(yp)

        ok = np.isfinite(y) & np.isfinite(s)
        if len(np.unique(y[ok])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y[ok], s[ok])
        auc = roc_auc_score(y[ok], s[ok])
        ax.plot(fpr, tpr, lw=1.4, color=cmap(i / max(len(topn_grid) - 1, 1)),
                label=f"topn {n} ({auc:.3f})")
        if verbose:
            print(f"  topn {n:>3}: pooled AUC {auc:.3f}")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate", fontsize=9)
    ax.set_ylabel("True positive rate", fontsize=9)
    ax.set_title(f"Pooled ROC by feature count{chr(10)}{S5_MODE_TITLES[mode]}", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right", ncol=2, handlelength=1.5,
              columnspacing=1.0, labelspacing=0.35)
    add_panel_label(ax, letter, x=-0.14, y=1.03, fontsize=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Supplementary Figure S10 — feature availability
# ---------------------------------------------------------------------------

def figS10_availability(avail, letter="A"):
    """Panel A — feature availability per cohort.

    The drawing itself lives in `paper_utils` because the
    S10 script needs it too.
    """
    from utils.paper_utils import plot_feature_availability
    fig, ax = plt.subplots(figsize=(4.1, 2.9))
    plot_feature_availability(ax, avail, letter)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Supplementary Figures S9 and S10 — clinical utility
# ---------------------------------------------------------------------------
# S9 evaluates the proteomics-only sequential classifier on all 623 validation samples;
# S10 evaluates proteomics + O-RADS on the 231 with an ultrasound score. The four panels
# are identical in construction, so they take (y, p) and a colour.

def sens_spec_sweep(y, p, thresholds=None):
    """Sensitivity and specificity across the classification threshold."""
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.01)
    y = np.asarray(y)
    p = np.asarray(p)
    sens, spec = [], []
    for t in thresholds:
        pred = (p >= t).astype(int)      # 1 = predicted malignant
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        sens.append(tp / (tp + fn) if tp + fn else 0.0)
        spec.append(tn / (tn + fp) if tn + fp else 0.0)
    return thresholds, sens, spec


def figS9_dca(y, p, letter, color=None, label="ADAPT-MS", verbose=True):
    """Panel A/C — decision-curve analysis against treat-all and treat-none."""
    from utils.paper_utils import decision_curve_analysis, METHOD_COLORS
    color = color or METHOD_COLORS["proteomics"]

    fig, ax = plt.subplots(figsize=(3.4, 3.5))
    dca = decision_curve_analysis(y, p)
    ax.plot(dca["threshold"], dca["nb_model"], color=color, lw=1.5, label=label)
    ax.plot(dca["threshold"], dca["nb_treat_all"], color="grey", lw=1.0, ls="--",
            label="Treat all")
    ax.axhline(0, color="black", lw=0.5, alpha=0.3, label="Treat none")
    ax.set_xlabel("Threshold probability (malignancy risk)")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve analysis", fontsize=9)
    ax.set_xlim(0, 0.80)
    ax.set_ylim(-0.05, max(dca["nb_model"].max(), dca["nb_treat_all"].max()) * 1.1)
    ax.legend(fontsize=6, frameon=False, loc="upper right")
    add_panel_label(ax, letter)
    fig.tight_layout()

    if verbose:
        better = dca[dca["nb_model"] > dca[["nb_treat_all", "nb_treat_none"]].max(axis=1)]
        if len(better):
            print(f"  net benefit exceeds both strategies from "
                  f"{better['threshold'].min():.2f} to {better['threshold'].max():.2f}")
    return fig


def figS9_sens_spec(y, p, letter, verbose=True):
    """Panel B/D — sensitivity and specificity vs threshold.

    Marks the default 0.5 cutoff, the Youden-optimal point, and the highest threshold
    that still reaches 95% sensitivity (the rule-out operating point).
    """
    from utils.paper_utils import OKABE_ITO
    thresholds, sens, spec = sens_spec_sweep(y, p)

    fig, ax = plt.subplots(figsize=(3.4, 3.5))
    ax.plot(thresholds, sens, color=OKABE_ITO["vermillion"], lw=1.5, label="Sensitivity")
    ax.plot(thresholds, spec, color=OKABE_ITO["blue"], lw=1.5, label="Specificity")

    ax.axvline(0.5, color="grey", ls="--", lw=0.8, alpha=0.6)
    ax.text(0.5, -0.02, "t=0.5", fontsize=5.5, color="grey", ha="center", va="top",
            transform=ax.get_xaxis_transform())

    youden = np.array(sens) + np.array(spec) - 1
    i = int(np.argmax(youden))
    ax.axvline(thresholds[i], color=OKABE_ITO["green"], ls=":", lw=0.8, alpha=0.8)
    ax.text(thresholds[i] - 0.015, 0.32,
            f"Youden{chr(10)}t={thresholds[i]:.2f}", fontsize=5.5,
            color=OKABE_ITO["green"], ha="right", va="center", linespacing=0.9,
            transform=ax.get_xaxis_transform())
    ax.plot(thresholds[i], sens[i], "o", color=OKABE_ITO["vermillion"], ms=4, zorder=5)
    ax.plot(thresholds[i], spec[i], "o", color=OKABE_ITO["blue"], ms=4, zorder=5)

    hi = np.where(np.array(sens) >= 0.95)[0]
    if len(hi):
        j = hi[-1]
        ax.axvline(thresholds[j], color=OKABE_ITO["orange"], ls=":", lw=0.8)
        ax.text(thresholds[j] - 0.015, 0.32,
                f"95% Sens{chr(10)}t={thresholds[j]:.2f}", fontsize=5.5,
                color=OKABE_ITO["orange"], ha="right", va="center", linespacing=0.9,
                transform=ax.get_xaxis_transform())

    ax.set_xlabel("Classification threshold (P malignant)")
    ax.set_ylabel("Rate")
    ax.set_title("Sensitivity & Specificity vs threshold", fontsize=9)
    ax.legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.40))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    add_panel_label(ax, letter)
    fig.tight_layout()

    if verbose:
        print(f"  Youden optimal: t={thresholds[i]:.2f}, sens={sens[i]:.3f}, "
              f"spec={spec[i]:.3f}")
        if len(hi):
            print(f"  95% sensitivity at t={thresholds[hi[-1]]:.2f}, "
                  f"specificity={spec[hi[-1]]:.3f}")
    return fig


def figS9_calibration(y, p, letter, color=None, label="ADAPT-MS", n_bins=10):
    """Panel C/E — predicted against observed malignancy probability."""
    from utils.paper_utils import calibration_curve, METHOD_COLORS
    color = color or METHOD_COLORS["proteomics"]

    fig, ax = plt.subplots(figsize=(3.4, 3.5))
    cal = calibration_curve(y, p, n_bins=n_bins)
    ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4, label="Perfect calibration")
    ax.plot(cal["predicted_mean"], cal["observed_freq"], "o-", color=color, lw=1.2,
            ms=5, label=label)
    # offset the bin sizes away from the diagonal so they clear the markers
    for _, row in cal.iterrows():
        above = row["observed_freq"] >= row["predicted_mean"]
        ax.annotate(f"n={int(row['count'])}",
                    (row["predicted_mean"], row["observed_freq"]), fontsize=4.5,
                    textcoords="offset points", xytext=(5, -8) if above else (-5, 7),
                    ha="left" if above else "right", color="grey")
    ax.set_xlabel("Predicted probability (malignant)")
    ax.set_ylabel("Observed frequency (malignant)")
    ax.set_title("Calibration", fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.legend(fontsize=6, loc="lower right", frameon=True, framealpha=0.9,
              edgecolor="none")
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def figS9_threshold_table(y, p, letter, thresholds=(0.30, 0.40, 0.50, 0.60, 0.70),
                          verbose=True):
    """Panel D/F — sensitivity, specificity, PPV, NPV and negative LR at fixed cutoffs."""
    y = np.asarray(y)
    p = np.asarray(p)
    rows = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        sens = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        rows.append({"Threshold": f"{t:.2f}", "Sens": f"{sens:.3f}",
                     "Spec": f"{spec:.3f}",
                     "PPV": f"{tp / (tp + fp):.3f}" if tp + fp else "-",
                     "NPV": f"{tn / (tn + fn):.3f}" if tn + fn else "-",
                     "NLR": f"{(1 - sens) / spec:.2f}" if spec else "inf"})
    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(3.4, 3.5))
    ax.axis("off")
    tbl = ax.table(cellText=table.values.tolist(), colLabels=table.columns.tolist(),
                   bbox=[0.0, 0.0, 1.0, 0.88], cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.5)
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor("#333333")
            cell.set_text_props(color="white", fontweight="bold", fontsize=6.5)
        else:
            cell.set_facecolor("#FAFAFA" if r % 2 == 0 else "white")
    ax.set_title("Metrics at multiple thresholds", fontsize=9, y=0.95)
    add_panel_label(ax, letter)
    fig.tight_layout()

    if verbose:
        print(table.to_string(index=False))
    return fig


# ---------------------------------------------------------------------------
# Supplementary Figure S11 — confounder and subgroup robustness
# ---------------------------------------------------------------------------
# Panels A-E are forests of the AUC recomputed inside clinically defined subgroups: if the
# classifier merely tracked a confounder, its AUC would collapse where that confounder is
# held constant. All values come from the cached bootstrap table, so nothing is re-run.

def figS11_forest(rows, letter, title):
    """Panels A-E — one forest of subgroup AUCs.

    `rows` is a list of (label, auc, lo, hi, n, colour); a NaN AUC is rendered as the
    reason it could not be evaluated rather than being dropped silently.
    """
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    y_positions = np.arange(len(rows))[::-1]
    for y, (label, auc, lo, hi, n, color) in zip(y_positions, rows):
        if not np.isfinite(auc):
            ax.text(0.72, y, f"(n={n} or 1 class)", ha="center", va="center",
                    fontsize=6.5, color="#888", style="italic")
            continue
        ax.errorbar(auc, y, xerr=[[auc - lo], [hi - auc]], fmt="o", color=color,
                    markersize=5, capsize=2, lw=1.0)
        ax.text(1.02, y, f" n={n}", va="center", fontsize=6.5, color="#444")
    ax.axvline(0.5, color="grey", ls=":", lw=0.6)
    ax.axvline(0.8, color="#222", ls="--", lw=0.6, alpha=0.4)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_xlim(0.4, 1.05)
    ax.set_xlabel("AUC (95% bootstrap CI)", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter, x=-0.30, y=1.06)
    fig.tight_layout()
    return fig


def figS11_stic(records, letter="F"):
    """Panel F — the individual STIC pre-invasive cases.

    All are labelled malignant despite being pre-invasive, so each bar is one hard case.
    """
    from utils.paper_utils import POOLED_COLORS
    col_mal = POOLED_COLORS["Malignant"]

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    if records:
        y_positions = np.arange(len(records))[::-1]
        for y, rec in zip(y_positions, records):
            ax.barh(y, rec["p_mal"], color=col_mal, alpha=0.75, edgecolor="black",
                    linewidth=0.5)
            ax.text(rec["p_mal"] + 0.02, y, f"{rec['p_mal']:.3f}", va="center",
                    fontsize=7)
        ax.set_yticks(y_positions)
        # numbered, never named: the raw run name encodes acquisition date, plate and well
        ax.set_yticklabels([f"STIC {k} ({r['cohort']})" for k, r in enumerate(records, 1)],
                           fontsize=7)
        ax.axvline(0.5, ls="--", color="black", lw=0.7, alpha=0.6)
        ax.set_xlim(0, 1.15)
        ax.set_xlabel("Predicted P(Malignant)", fontsize=8)
        ax.set_title(f"STIC pre-invasive samples (n={len(records)}){chr(10)}"
                     f"(all labelled malignant - challenging cases)", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        ax.text(0.5, 0.5, "No STIC samples found", ha="center", va="center", fontsize=10)
        ax.set_axis_off()
    add_panel_label(ax, letter, x=-0.30, y=1.06)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Supplementary Figure S2 — identification depth and cohort overlap
# ---------------------------------------------------------------------------

SEARCH_BRACKETS = {
    "Discovery": "Two-step database search" + chr(10)
                 + "(library-free -> project spectral library)",
    "Validation": "Library search of each sample individually" + chr(10)
                  + "vs the discovery spectral library",
}


def figS2_ids_per_sample(df, order, letter="A"):
    """Panel A — protein groups per sample, one box per cohort.

    The brackets above the panel are the point: discovery was searched twice (library-free
    then against the project library) while each validation sample was searched on its own,
    which is why validation runs quantify fewer proteins.
    """
    import seaborn as sns
    from utils.paper_utils import OKABE_ITO

    pal = {c: COHORT_COLORS.get(c, "#888888") for c in order}
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    sns.boxplot(data=df, x="cohort", y="n_proteins", order=order, ax=ax, palette=pal,
                width=0.55, linewidth=0.9, fliersize=0, boxprops=dict(alpha=0.35))
    rng = np.random.default_rng(0)
    for i, coh in enumerate(order):
        v = df.loc[df.cohort == coh, "n_proteins"].values
        jitter = (rng.random(len(v)) - 0.5) * (0.34 if len(v) > 200 else 0.26)
        ax.scatter(np.full(len(v), i) + jitter, v, s=5 if len(v) > 200 else 9,
                   color=pal[coh], alpha=0.55, edgecolors="none", zorder=3)
    for i, coh in enumerate(order):
        v = df.loc[df.cohort == coh, "n_proteins"]
        ax.text(i, ax.get_ylim()[1] * 0.995, f"n={len(v)}", ha="center", va="top",
                fontsize=6.5, color="#444")
        ax.text(i, v.median(), f"{v.median():.0f}", ha="center", va="bottom", fontsize=7,
                fontweight="bold", color="#222",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.8, ec="none"))
    ax.set_xlabel("")
    ax.set_ylabel("Protein groups identified per sample")
    ax.set_xticklabels(order, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter)

    def bracket(x0, x1, label, color, y=1.045, h=0.022):
        ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h],
                transform=ax.get_xaxis_transform(), color=color, lw=1.3, clip_on=False)
        ax.text((x0 + x1) / 2, y + 0.012, label, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7.2, color=color, linespacing=1.25)

    bracket(-0.35, 0.35, SEARCH_BRACKETS["Discovery"], OKABE_ITO["vermillion"])
    bracket(0.65, len(order) - 0.65, SEARCH_BRACKETS["Validation"], OKABE_ITO["blue"])
    return fig


def figS2_upset(top_int, keys, distinct_pg, n_patterns, n_core, n_union, letter="B"):
    """Panel B — UpSet view of protein-group membership across cohorts.

    Intersection bars on top, membership matrix below, and the per-cohort union as the
    left-hand set-size bars.
    """
    import matplotlib.gridspec as gridspec

    pal = {c: COHORT_COLORS.get(c, "#888888") for c in keys}
    fig = plt.figure(figsize=(8.6, 4.9))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.72],
                           width_ratios=[0.30, 1.0], hspace=0.06, wspace=0.03,
                           left=0.13, right=0.98, top=0.86, bottom=0.14)
    ax_u = fig.add_subplot(gs[0, 1])
    ax_m = fig.add_subplot(gs[1, 1], sharex=ax_u)
    ax_s = fig.add_subplot(gs[1, 0], sharey=ax_m)

    xs = np.arange(len(top_int))
    counts = [n for _, n in top_int]
    colors = ["#333333" if len(m) == len(keys)
              else (pal[list(m)[0]] if len(m) == 1 else "#7f7f7f") for m, _ in top_int]
    ax_u.bar(xs, counts, color=colors, width=0.62, edgecolor="white", lw=0.5)
    for x, n in zip(xs, counts):
        ax_u.text(x, n + max(counts) * 0.012, f"{n}", ha="center", va="bottom",
                  fontsize=6.2)
    ax_u.set_ylabel("Protein groups" + chr(10) + "in intersection")
    ax_u.set_ylim(0, max(counts) * 1.14)
    ax_u.spines["top"].set_visible(False)
    ax_u.spines["right"].set_visible(False)
    ax_u.tick_params(axis="x", labelbottom=False, length=0)
    ax_u.set_title(f"Protein-group overlap across cohorts - {n_patterns} distinct "
                   f"membership patterns, {n_core} shared by all {len(keys)}, "
                   f"union {n_union}", fontsize=9)
    add_panel_label(ax_u, letter, x=-0.09)

    for yi in range(0, len(keys), 2):
        ax_m.axhspan(yi - 0.5, yi + 0.5, color="#f2f2f2", zorder=0)
    for xi, (members, _) in enumerate(top_int):
        ys = [yi for yi, c in enumerate(keys) if c in members]
        ax_m.scatter([xi] * len(keys), range(len(keys)), s=26, color="#d9d9d9", zorder=2)
        if ys:
            ax_m.plot([xi, xi], [min(ys), max(ys)], color="#333333", lw=1.4, zorder=3)
            ax_m.scatter([xi] * len(ys), ys, s=30, color="#333333", zorder=4)
    ax_m.set_yticks(range(len(keys)))
    # sharey shares the tick formatter with ax_s, so hide the labels rather than clearing
    # them: clearing would be overwritten by the cohort names set on ax_s
    ax_m.tick_params(axis="y", labelleft=False, length=0)
    ax_m.set_ylim(len(keys) - 0.5, -0.5)
    ax_m.set_xlim(-0.7, len(top_int) - 0.3)
    ax_m.set_xticks([])
    ax_m.set_xlabel(f"Intersections, largest {len(top_int)} shown", fontsize=8)
    for sp in ("top", "right", "bottom", "left"):
        ax_m.spines[sp].set_visible(False)

    set_vals = [distinct_pg.get(c, 0) for c in keys]
    ax_s.barh(range(len(keys)), set_vals, color=[pal[c] for c in keys], alpha=0.85,
              edgecolor="white", lw=0.6, height=0.6)
    for yi, v in enumerate(set_vals):
        if v:
            ax_s.text(v * 1.02, yi, f"{int(v)}", ha="right", va="center", fontsize=6.8,
                      color="#333")
    ax_s.set_xlim(max(set_vals) * 1.22, 0)      # inverted: bars grow away from the matrix
    ax_s.set_yticks(range(len(keys)))
    ax_s.set_yticklabels(keys, fontsize=7.5)
    ax_s.set_xlabel("Protein groups" + chr(10) + "(union per cohort)", fontsize=7.5)
    ax_s.tick_params(axis="x", labelsize=6)
    ax_s.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax_s.spines[sp].set_visible(False)
    return fig


# ---------------------------------------------------------------------------
# Supplementary Figure S3 — GO enrichment of the ANOVA clusters
# ---------------------------------------------------------------------------

OR_CAP, OR_SCALE = 50, 8


def _or_to_area(orv):
    """Odds ratio -> scatter marker AREA in points^2, which is what `s` expects."""
    return np.clip(orv, None, OR_CAP) * OR_SCALE


def figS3_bubble(enr_sig, top_n=5, letter="A", verbose=True):
    """Panel A — GO Biological Process over-representation per ANOVA cluster.

    Bubble area is the odds ratio (capped at OR_CAP for display) and colour is
    -log10(adjusted p). One size mapping serves both the bubbles and the legend, so they
    cannot drift: `scatter` sizes by area while `Line2D` sizes by diameter, hence the
    legend handle is sqrt(area).
    """
    import re
    from matplotlib.lines import Line2D
    from utils.paper_utils import SEQUENTIAL_CMAP

    if not len(enr_sig):
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        ax.text(0.5, 0.5, "No significant GO Biological Process terms" + chr(10)
                + "(adjusted p-value < 0.05)", transform=ax.transAxes, ha="center",
                va="center", fontsize=10, color="grey")
        ax.set_title("GO Biological Process enrichment by ANOVA cluster", fontsize=9)
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    top = (enr_sig.sort_values("Adjusted P-value").groupby("Cluster")
           .head(top_n).copy())
    if "Odds Ratio" in top.columns:
        top["OR"] = pd.to_numeric(top["Odds Ratio"], errors="coerce")
    elif "Combined Score" in top.columns:
        top["OR"] = pd.to_numeric(top["Combined Score"], errors="coerce")
    else:
        top["OR"] = 1.0
    top["-log10_padj"] = -np.log10(top["Adjusted P-value"].clip(lower=1e-20))

    # strip the ontology accession and keep the FULL term. Truncating first (the old
    # behaviour) cut labels mid-accession and left a dangling '(GO...' on the axis.
    top["Term_short"] = top["Term"].apply(
        lambda t: re.sub(r"\s*\((?:GO:\d+|R-HSA-\d+|WP\d+)\)\s*$", "",
                         str(t)).strip())
    top = top.sort_values(["Cluster", "Adjusted P-value"])

    n_terms = len(top)
    fig, ax = plt.subplots(figsize=(7.0, max(4.5, n_terms * 0.25 + 1.5)))
    sc = ax.scatter(top["Cluster"], range(n_terms), s=_or_to_area(top["OR"]),
                    c=top["-log10_padj"], cmap=SEQUENTIAL_CMAP, edgecolors="black",
                    linewidths=0.4, alpha=0.85, zorder=3)
    ax.set_yticks(range(n_terms))
    ax.set_yticklabels(top["Term_short"].values, fontsize=6)
    ax.set_xlabel("ANOVA cluster", fontsize=8)
    clusters = sorted(top["Cluster"].unique())
    ax.set_xticks(clusters)
    ax.set_xlim(min(clusters) - 0.6, max(clusters) + 0.6)
    ax.set_title("GO Biological Process enrichment by ANOVA cluster", fontsize=9)
    ax.invert_yaxis()

    cbar = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.02)
    cbar.set_label("$-$log$_{10}$(adj. p-value)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    ors = top["OR"].dropna()
    keys = [v for v in (2, 5, 10, 20, 50) if v <= max(2, ors.max())] or [round(ors.max())]
    handles = []
    for orv in keys:
        capped = orv >= OR_CAP and ors.max() > OR_CAP
        handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="grey",
                              markersize=np.sqrt(_or_to_area(orv)),
                              markeredgecolor="black", markeredgewidth=0.3,
                              label=(f"OR $\\geq$ {orv}" if capped else f"OR = {orv}")))
    # the OR>=50 key is a ~20pt circle, so the handle column needs real width or the label
    # prints on top of the marker
    ax.legend(handles=handles, title="Odds Ratio", fontsize=5.5, title_fontsize=6,
              loc="upper left", bbox_to_anchor=(1.02, 0.24), frameon=False,
              labelspacing=1.9, borderaxespad=0.0, handletextpad=1.6, handlelength=2.2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2, linewidth=0.5)
    add_panel_label(ax, letter, x=-0.45, y=1.04)
    fig.tight_layout()

    if verbose:
        print(f"  {n_terms} terms shown; odds ratio range {ors.min():.1f}-{ors.max():.1f}; "
              f"legend keys {keys}"
              f"{' (top key is the display cap)' if ors.max() > OR_CAP else ''}")
    return fig




# ---------------------------------------------------------------------------
# Supplementary Figure S8 — per-sample detail and single-protein comparators
# ---------------------------------------------------------------------------
# Inputs from nbutils.figS8_inputs. Protein ids are UniProt accessions; every single-protein
# value comes from the aligned SINGLE-SAMPLE matrices, and each protein's direction is fixed
# on discovery, so a comparator can neither borrow match-between-runs coverage nor be
# flipped to whichever sign scores better in validation.

WFDC2, MUC16, CFHR3 = "Q14508", "Q8WXI7", "Q02985"
WFDC2_COLOR, MUC16_COLOR = "#0072B2", "#009E73"


def figS8_confusion(val, cohorts, letter="A"):
    """One confusion matrix per validation cohort, at P(malignant) >= 0.5.

    Six matrices, but one panel of the manuscript figure, so they share one figure.
    """
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    # one row, as in the published figure (482 x 87 pt)
    fig, axes = plt.subplots(1, len(cohorts), figsize=(6.7, 1.3))
    axes = np.atleast_1d(axes)
    for i, c in enumerate(cohorts):
        ax = axes.flat[i]
        _, y, p = val[c]
        cm = confusion_matrix(y, (p >= 0.5).astype(int))
        cmn = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        annot = np.array([[f"{cmn[r, k]:.2f}\n({cm[r, k]})" for k in range(2)]
                          for r in range(2)])
        sns.heatmap(cmn, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                    ax=ax, xticklabels=["Ben", "Mal"], yticklabels=["Ben", "Mal"],
                    annot_kws={"fontsize": 6}, square=True)
        ax.set_title(c, fontsize=7, pad=3)
        ax.set_xlabel("Predicted" if i == len(cohorts) // 2 else "", fontsize=6)
        ax.set_ylabel("True" if i == 0 else "", fontsize=6)
        ax.tick_params(labelsize=6)
        if i == 0:
            add_panel_label(ax, letter, x=-0.32, y=1.22)
    for j in range(len(cohorts), axes.size):
        axes.flat[j].axis("off")
    fig.tight_layout()
    return fig


def figS8_rank(rank, cohorts, letter="B"):
    """Every measurable protein ranked by pooled-validation AUC.

    Dot size is data completeness, which is the point of the panel: the literal rank-1
    protein is barely measured, while HE4 and CA-125 sit far down the ranking.
    """
    from matplotlib.lines import Line2D
    from utils.paper_utils import COHORT_COLORS

    K = len(rank)
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    x = np.arange(1, K + 1)
    ax.axhspan(0.3, 0.5, color="#D55E00", alpha=0.05)
    ax.axhline(0.5, color="grey", ls=":", lw=0.8)
    for c in cohorts:
        if f"auc_{c}" in rank.columns:
            ax.scatter(x, rank[f"auc_{c}"].values, s=4, color=COHORT_COLORS.get(c, "#888"),
                       alpha=0.30, edgecolors="none", zorder=2)
    ax.scatter(x, rank["val_auc_overall"].values,
               s=4 + rank["completeness"].values * 130, color="#222222", alpha=0.55,
               edgecolors="none", zorder=5)
    for g, pid, col in [("HE4", WFDC2, WFDC2_COLOR), ("CA-125", MUC16, MUC16_COLOR)]:
        m = rank.index[rank["Protein"] == pid]
        if len(m):
            i = m[0]
            yv = rank.loc[i, "val_auc_overall"]
            ax.scatter([i + 1], [yv], s=4 + rank.loc[i, "completeness"] * 130, color=col,
                       zorder=7, edgecolors="black", linewidths=0.9)
            ax.annotate(f'{g}  #{i + 1}\nAUC {yv:.2f}, '
                        f'{rank.loc[i, "completeness"]:.0%}', (i + 1, yv),
                        xytext=(12, 12), textcoords="offset points", fontsize=7,
                        color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.6))
    for i in range(min(3, K)):
        r = rank.loc[i]
        ax.annotate(f'{r["Gene"]}  #{i + 1}\nAUC {r["val_auc_overall"]:.2f}, '
                    f'{r["completeness"]:.0%} measured',
                    (i + 1, r["val_auc_overall"]), xytext=(16, -20 - 16 * i),
                    textcoords="offset points", fontsize=6.8, fontweight="bold",
                    color="#111111", arrowprops=dict(arrowstyle="-", color="#555555",
                                                     lw=0.7),
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#999999",
                              alpha=0.92, lw=0.6))
    lh = [Line2D([0], [0], marker="o", color="w",
                 markerfacecolor=COHORT_COLORS.get(c, "#888"), markersize=6, label=c)
          for c in cohorts]
    lh.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#222222",
                     markersize=7, label="Pooled"))
    leg1 = ax.legend(handles=lh, fontsize=7, frameon=False, loc="upper right", ncol=2,
                     handletextpad=0.3, columnspacing=0.8)
    ax.add_artist(leg1)
    # scatter sizes are AREAS, so the legend marker (a diameter) needs the square root
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor="#222222",
                              markersize=np.sqrt(4 + f * 130) / 1.6, label=f"{f:.0%}")
                       for f in (0.1, 0.5, 0.9)],
              title="dot size = completeness", fontsize=6.5, title_fontsize=6.5,
              frameon=False, loc="lower left", labelspacing=1.1)
    ax.set_xlabel("Protein rank (by pooled-validation AUC)")
    ax.set_ylabel("Benign-vs-malignant AUC")
    ax.set_title(f"Single-protein classifiers ranked ({K} proteins measurable in "
                 f"discovery and validation)", fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter, x=-0.045)
    fig.tight_layout()
    return fig


def figS8_roc(val, cohorts, boot, sign_of, pid, name, letter):
    """ROC per cohort and pooled for one protein, direction fixed on discovery."""
    from sklearn.metrics import roc_auc_score, roc_curve
    from utils.paper_utils import COHORT_COLORS

    sgn = sign_of(pid)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4)
    ys, ss = [], []
    for c in cohorts:
        vp, y, _ = val[c]
        if pid not in vp.columns:
            continue
        xx = vp[pid].values
        ok = np.isfinite(xx)
        if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
            continue
        a = roc_auc_score(y[ok], sgn * xx[ok])
        f, t, _ = roc_curve(y[ok], sgn * xx[ok])
        ax.plot(f, t, color=COHORT_COLORS.get(c, "#888"), lw=1.3,
                label=f"{c} ({a:.2f}, n={int(ok.sum())})")
        ys.append(y[ok]); ss.append(sgn * xx[ok])
    if ys:
        Y, S = np.concatenate(ys), np.concatenate(ss)
        ap, lo, hi, n = boot(Y, S)
        f, t, _ = roc_curve(Y, S)
        ax.plot(f, t, color="black", lw=2.0,
                label=f"Pooled ({ap:.2f} [{lo:.2f}-{hi:.2f}], n={n})")
        cov = n / sum(len(val[c][1]) for c in cohorts)
        ax.set_title(f"{name}\npooled AUC {ap:.3f} — measured in {cov:.0%} of samples",
                     fontsize=8)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xlabel("1 - specificity", fontsize=8)
    ax.set_ylabel("sensitivity", fontsize=8)
    ax.legend(fontsize=5.6, frameon=False, loc="lower right")
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def figS8_forest(val, cohorts, boot, sign_of, letter="F"):
    """ADAPT-MS against WFDC2 and MUC16, per cohort."""
    from matplotlib.lines import Line2D
    from utils.paper_utils import METHOD_COLORS
    adapt_color = METHOD_COLORS["proteomics"]

    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    rows = []
    for c in cohorts:
        vp, y, p = val[c]
        a, lo, hi, n = boot(y, p)
        rows.append((f"{c} ADAPT-MS", a, lo, hi, n, adapt_color))
        for nm, pid, col in [("WFDC2", WFDC2, WFDC2_COLOR), ("MUC16", MUC16, MUC16_COLOR)]:
            if pid not in vp.columns:
                continue
            xx = vp[pid].values
            ok = np.isfinite(xx)
            a, lo, hi, n = boot(y[ok], sign_of(pid) * xx[ok])
            if np.isfinite(a):
                rows.append((f"{c} {nm}", a, lo, hi, n, col))
    ys = list(range(len(rows)))[::-1]
    for i, (lab, a, lo, hi, n, col) in enumerate(rows):
        ax.plot(a, ys[i], "D", color=col, ms=4, zorder=5)
        ax.plot([lo, hi], [ys[i]] * 2, "-", color=col, lw=1.2, zorder=4)
        ax.text(1.015, ys[i], f"{a:.2f} (n={n})", fontsize=5, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=5)
    ax.axvline(0.5, color="grey", ls="--", lw=0.5, alpha=0.5)
    ax.set_xlim(0.35, 1.10)
    ax.set_xlabel("AUC (95% bootstrap CI)", fontsize=8)
    ax.set_title("ADAPT-MS vs single proteins, per cohort", fontsize=8.5)
    ax.legend(handles=[Line2D([0], [0], marker="D", color=adapt_color, lw=0, ms=5,
                              label="ADAPT-MS"),
                       Line2D([0], [0], marker="D", color=WFDC2_COLOR, lw=0, ms=5,
                              label="WFDC2 (HE4)"),
                       Line2D([0], [0], marker="D", color=MUC16_COLOR, lw=0, ms=5,
                              label="MUC16 (CA-125)")],
              fontsize=5.8, loc="lower left", frameon=False)
    add_panel_label(ax, letter, x=-0.16)
    fig.tight_layout()
    return fig


def figS8_ca125_scatter(val, meta, cohorts, ca125_col, letter="G"):
    """Does the proteomic MUC16 reading track the clinical serum CA-125 assay?"""
    from scipy.stats import pearsonr
    from utils.paper_utils import COHORT_COLORS

    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    xs_all, ys_all = [], []
    for c in cohorts:
        if ca125_col not in meta[c].columns or MUC16 not in val[c][0].columns:
            continue
        ca = pd.to_numeric(meta[c][ca125_col], errors="coerce").dropna()
        mu = val[c][0][MUC16].dropna()
        idx = ca.index.intersection(mu.index)
        if len(idx) < 5:
            continue
        xv = mu.loc[idx].values                 # aligned matrices are already log10
        yv = np.log10(ca.loc[idx].values + 1)
        ok = np.isfinite(xv) & np.isfinite(yv)
        ax.scatter(xv[ok], yv[ok], s=12, alpha=0.6, color=COHORT_COLORS.get(c, "#888"),
                   edgecolors="none", label=f"{c} (n={int(ok.sum())})")
        xs_all.extend(xv[ok]); ys_all.extend(yv[ok])
    if len(xs_all) > 5:
        r, pv = pearsonr(xs_all, ys_all)
        ax.text(0.05, 0.95, f"r = {r:.3f}\np = {pv:.1e}\nn = {len(xs_all)}",
                transform=ax.transAxes, fontsize=6.5, va="top")
        z = np.polyfit(xs_all, ys_all, 1)
        xl = np.linspace(min(xs_all), max(xs_all), 100)
        ax.plot(xl, np.polyval(z, xl), "k--", lw=0.8, alpha=0.5)
    ax.set_xlabel("Proteomic MUC16 (log10)", fontsize=8)
    ax.set_ylabel("Clinical CA-125 (log10 U/mL+1)", fontsize=8)
    ax.set_title("Serum CA-125 vs proteomic MUC16", fontsize=8.5)
    ax.legend(fontsize=5.6, frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Supplementary Figures S6 and S7 — is the score driven by anything but biology?
# ---------------------------------------------------------------------------
# Two panel kinds, shared by both figures: a continuous covariate as scatter + LOWESS with
# a within-class Spearman rho, and a categorical one as box + swarm with Kruskal-Wallis.
# Inputs from nbutils.figS6_inputs / figS7_inputs.

def bias_scatter(d, xcol, xlabel, cname, color, letter, log_x=False, scale=1.0,
                 figsize=(4.4, 3.4)):
    """P(malignant) against a continuous covariate, within one diagnostic class."""
    from scipy import stats as _st
    from statsmodels.nonparametric.smoothers_lowess import lowess

    d = d[[xcol, "p_mal"]].apply(pd.to_numeric, errors="coerce").dropna()
    x = d[xcol] * scale
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(x, d["p_mal"], s=13, color=color, alpha=0.55, edgecolors="none")
    if len(d) > 15:
        lo = lowess(d["p_mal"], x, frac=0.7, return_sorted=True)
        ax.plot(lo[:, 0], lo[:, 1], color="black", lw=1.7)
    ax.axhline(0.5, ls="--", lw=0.8, color="grey")
    rho, p = _st.spearmanr(d[xcol], d["p_mal"])
    ax.text(0.03, 0.04, f"$\\rho$ = {rho:+.3f}\np = {p:.2g}\nn = {len(d)}",
            transform=ax.transAxes, fontsize=6.5, va="bottom",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", alpha=0.88, ec="none"))
    ax.set_ylim(-0.03, 1.03)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("Predicted P(malignant)", fontsize=8)
    ax.set_title(f'{cname} samples  |  {xlabel.split(" (")[0]}', fontsize=8.5, pad=6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


def bias_box(d, xcol, xlabel, order, cname, color, letter, figsize=(4.4, 3.4)):
    """P(malignant) across the levels of a categorical covariate, within one class."""
    import seaborn as sns
    from scipy import stats as _st

    d = d[d[xcol].notna()].copy()
    present = [o for o in order if (d[xcol] == o).sum() > 0]
    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(data=d, x=xcol, y="p_mal", order=present, ax=ax, width=0.55,
                linewidth=0.9, fliersize=0, color=color, boxprops=dict(alpha=0.45))
    sns.stripplot(data=d, x=xcol, y="p_mal", order=present, ax=ax, size=3, color=color,
                  alpha=0.75, jitter=0.28)
    ax.axhline(0.5, ls="--", lw=0.8, color="grey")
    for i, o in enumerate(present):
        sub = d.loc[d[xcol] == o, "p_mal"].dropna()
        ax.text(i, 1.04, f"n={len(sub)}", ha="center", va="bottom", fontsize=5.8,
                color="#444")
        ax.text(i, -0.075, f"{sub.median():.2f}", ha="center", va="top", fontsize=5.8,
                color="#444")
    groups = [d.loc[d[xcol] == o, "p_mal"].dropna().values for o in present
              if (d[xcol] == o).sum() >= 3]
    if len(groups) >= 2:
        _, p = _st.kruskal(*groups)
        ax.text(0.98, 0.12, f"Kruskal p = {p:.2g}", transform=ax.transAxes, fontsize=6.5,
                ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", alpha=0.88, ec="none"))
    ax.set_ylim(-0.12, 1.12)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("Predicted P(malignant)", fontsize=8)
    ax.set_title(f"{cname} samples  |  {xlabel}", fontsize=8.5, pad=10)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter)
    fig.tight_layout()
    return fig


# Shared by the Supplementary Figure S4 builders below.
BIO_ORDER = ["Epithelial benign", "Epithelial malignant",
             "Non-epithelial benign", "Non-epithelial malignant"]
BIO_SHORT = ["EB", "EM", "NEB", "NEM"]
FIG3_PANEL_LBL = dict(x=-0.20, y=1.10, fontsize=11)
MODULE_PAL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7",
              "#56B4E9", "#D55E00", "#000000", "#999999"]
PLABEL = {"Sample category": "Sample category", "Race": "Race",
          "Menopausal status": "Menopause", "Patient age": "Age",
          "Body mass index": "BMI"}


# ---------------------------------------------------------------------------
# Supplementary Figure S4 -- biological subgroups and covariate structure
# ---------------------------------------------------------------------------

def _bio_colors():
    from utils.paper_utils import OKABE_ITO
    return {"Epithelial benign": OKABE_ITO["green"],
            "Epithelial malignant": OKABE_ITO["vermillion"],
            "Non-epithelial benign": OKABE_ITO["sky"],
            "Non-epithelial malignant": OKABE_ITO["orange"]}


def figS4_volcano(results, title, letter, top_n=8, fontsize=5.5):
    """Panels A and B — FDR-coloured volcano within one histological lineage."""
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    df = results.copy()
    df["-log10p"] = -np.log10(df["pValue"].clip(lower=1e-300))
    for sig, color in SIGNIFICANCE_COLORS.items():
        m = df["Significance"] == sig
        ax.scatter(df.loc[m, "FoldChange"], df.loc[m, "-log10p"], s=6, c=color,
                   alpha=0.6, label=f"{sig} (n={m.sum()})")
    ax.axhline(-np.log10(0.05), ls="--", lw=0.5, color="grey", alpha=0.5)
    ax.axvline(0, ls="-", lw=0.4, color="grey", alpha=0.4)
    ax.set_xlabel("log$_{10}$ fold change", fontsize=7)
    ax.set_ylabel("$-$log$_{10}$ p-value", fontsize=7)
    ax.legend(fontsize=4.5, frameon=False, loc="best", markerscale=0.8, handletextpad=0.3)
    ax.tick_params(labelsize=6)

    texts = [ax.text(r["FoldChange"], r["-log10p"], r["Gene"], fontsize=fontsize,
                     fontstyle="italic", ha="center")
             for _, r in df.nsmallest(top_n, "pValue").iterrows()]
    if HAS_ADJUST and texts:
        adjust_text(texts, ax=ax, force_text=(0.5, 0.7), expand_text=(1.2, 1.4),
                    arrowprops=dict(arrowstyle="-", color="grey", lw=0.4, alpha=0.6))

    ax.set_title(title, fontsize=8)
    add_panel_label(ax, letter, **FIG3_PANEL_LBL)
    fig.tight_layout()
    return fig


def figS4_fc_scatter(vp_epi, vp_nonepi, letter="C", top_n=10):
    """Panel C — the two lineage screens' fold changes against each other."""
    from utils.paper_utils import plot_fc_scatter
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    plot_fc_scatter(vp_epi, vp_nonepi, ax=ax, label1="Epithelial (B vs M)",
                    label2="Non-epithelial (B vs M)", top_n=top_n, fontsize=5.5)
    ax.set_title("Fold-change comparison", fontsize=8)
    h, l = ax.get_legend_handles_labels()
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    ax.legend(h, l, loc="lower right", fontsize=6, frameon=False,
              handletextpad=0.3, borderpad=0.2, labelspacing=0.3)
    add_panel_label(ax, letter, **FIG3_PANEL_LBL)
    fig.tight_layout()
    return fig


def figS4_bio_box(prot_df, meta_df, protein, gene, q_epi, q_nonepi, letter="D"):
    """Panel D — one protein across the four biological subgroups, with both screens' FDR."""
    import seaborn as sns
    colors = _bio_colors()
    idx = prot_df.index.intersection(meta_df.index)
    d = pd.DataFrame({"value": pd.to_numeric(prot_df.loc[idx, protein], errors="coerce"),
                      "group": meta_df.loc[idx, "bio_group"]}).dropna()
    d = d[d["group"].isin(BIO_ORDER)]
    d["group"] = pd.Categorical(d["group"], categories=BIO_ORDER, ordered=True)
    d = d.sort_values("group")

    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    pal = {g: colors[g] for g in BIO_ORDER}
    sns.boxplot(data=d, x="group", y="value", palette=pal, ax=ax, width=0.55,
                linewidth=0.8, fliersize=0, boxprops=dict(alpha=0.7))
    sns.stripplot(data=d, x="group", y="value", palette=pal, ax=ax, size=2.5,
                  alpha=0.4, jitter=0.2, zorder=1)
    ax.set_xticklabels(BIO_SHORT, rotation=0, fontsize=6)
    ax.set_xlabel("")
    ax.set_ylabel("log$_{10}$ intensity")
    ax.set_title(gene, fontsize=8, fontstyle="italic")
    ax.text(0.02, 0.98, f"Epi q={q_epi:.1e}\nNon-epi q={q_nonepi:.1e}",
            transform=ax.transAxes, fontsize=5, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="grey", alpha=0.8, lw=0.5))
    add_panel_label(ax, letter, **FIG3_PANEL_LBL)
    fig.tight_layout()
    return fig, d["group"].value_counts().reindex(BIO_ORDER).to_dict()


def figS4_network(G, comms, pos, dom_param, qmap, module_terms, letter="E"):
    """Panel E — co-expression network, nodes coloured by dominant metadata parameter.

    Nodes are sized by degree, edges are |Spearman r| >= the graph threshold, and each
    Louvain module gets a shaded convex hull labelled with its top enriched term.
    """
    import networkx as nx
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    from scipy.spatial import ConvexHull
    from utils.paper_utils import OKABE_ITO_LIST

    param_colors = {c: OKABE_ITO_LIST[i % len(OKABE_ITO_LIST)] for i, c in enumerate(qmap)}
    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    for ci, com in enumerate(comms):
        pts = np.array([pos[n] for n in com if n in pos])
        if len(pts) < 3:
            continue
        mc = MODULE_PAL[ci % len(MODULE_PAL)]
        try:
            hull = ConvexHull(pts)
            ax.add_patch(Polygon(pts[hull.vertices], closed=True, facecolor=mc,
                                 alpha=0.09, edgecolor=mc, lw=1.0, zorder=0))
        except Exception:  # degenerate hull, e.g. collinear module
            pass

    w = np.array([G[u][v]["weight"] for u, v in G.edges])
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.13, width=(w / w.max() * 2.2),
                           edge_color="#999999")
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_color=[param_colors[dom_param[n]] for n in G.nodes],
                           node_size=[6 + 4 * G.degree(n) for n in G.nodes],
                           alpha=0.9, linewidths=0.2, edgecolors="white")

    centre = np.array(list(pos.values())).mean(axis=0)
    for ci, com in enumerate(comms):
        pts = np.array([pos[n] for n in com if n in pos])
        if len(pts) < 3:
            continue
        mc = MODULE_PAL[ci % len(MODULE_PAL)]
        ctr = pts.mean(axis=0)
        d = ctr - centre
        nrm = np.linalg.norm(d)
        lp = ctr + (d / nrm) * 0.16 if nrm > 1e-6 else ctr
        term = module_terms.get(str(ci), "").split(": ")[-1][:26]
        ax.annotate(f"M{ci}: {term}", xy=ctr, xytext=lp, fontsize=7, ha="center",
                    va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=mc, alpha=0.9, lw=0.9))

    ax.axis("off"); ax.set_box_aspect(1); ax.margins(0.12)
    leg = ax.legend(handles=[Line2D([0], [0], marker="o", color="w",
                                    markerfacecolor=param_colors[c], markersize=8,
                                    label=PLABEL.get(c, c)) for c in qmap],
                    fontsize=8, frameon=False, loc="upper left",
                    title="Node colour: dominant metadata parameter")
    leg.get_title().set_fontsize(8.5)
    add_panel_label(ax, letter, x=-0.02, y=1.02, fontsize=11)
    fig.tight_layout()
    return fig


def figS4_crude_vs_adjusted(conf, letter="F"):
    """Panel F — malignancy significance before and after adjusting for all four covariates."""
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    x = -np.log10(conf["crude_p"].clip(1e-30))
    y = -np.log10(conf["adj_p_malignancy"].clip(1e-30))
    lost = conf["adj_p_malignancy"] >= 0.05
    ax.scatter(x, y, s=12, c=["#D55E00" if l else "#0072B2" for l in lost],
               alpha=0.6, edgecolors="none")
    mx = max(x.max(), y.max()) * 1.05
    ax.plot([0, mx], [0, mx], "k--", lw=0.8, alpha=0.6)
    ax.axhline(-np.log10(0.05), color="grey", ls=":", lw=0.8)
    ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_box_aspect(1)
    ax.set_xlabel("-log10 crude p (malignancy)", fontsize=9)
    ax.set_ylabel("-log10 adjusted p (malignancy)", fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter, x=-0.16, y=1.06, fontsize=11)
    fig.tight_layout()
    return fig, int(lost.sum())


def figS4_confounding(conf, cov_colors, letter="G"):
    """Panel G — malignancy vs largest-covariate partial eta-squared, plus the marginal swarm.

    The swarm on the right shares the scatter's y-axis and splits the same quantity by
    dominant covariate, making the marginal distribution behind the scatter explicit.
    """
    import seaborn as sns
    fig = plt.figure(figsize=(6.6, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.0, 1.15], wspace=0.06)
    ax = fig.add_subplot(gs[0, 0])

    for name, col in cov_colors.items():
        sub = conf[conf["top_covariate"] == name]
        ax.scatter(sub["eta2_malignancy"], sub["top_cov_eta2"], s=14, c=col,
                   alpha=0.6, edgecolors="none", label=name)
    lim = max(conf["eta2_malignancy"].max(), conf["top_cov_eta2"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, alpha=0.6)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_box_aspect(1)
    ax.set_xlabel("Malignancy partial η²", fontsize=9)
    ax.set_ylabel("Largest covariate partial η²", fontsize=9)
    ax.legend(title="Dominant covariate", fontsize=7, title_fontsize=7.5,
              frameon=False, loc="lower right")
    dominated = conf[conf["top_cov_eta2"] > conf["eta2_malignancy"]]
    for _, r in dominated.nlargest(10, "top_cov_eta2").iterrows():
        ax.annotate(r["gene"], (r["eta2_malignancy"], r["top_cov_eta2"]), fontsize=6,
                    xytext=(2, 2), textcoords="offset points")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter, x=-0.20, y=1.06, fontsize=11)

    order = [c for c in cov_colors if (conf["top_covariate"] == c).any()]
    axs = fig.add_subplot(gs[0, 1], sharey=ax)
    sns.stripplot(data=conf, x="top_covariate", y="top_cov_eta2", order=order, ax=axs,
                  hue="top_covariate", hue_order=order, palette=cov_colors,
                  legend=False, size=2.4, alpha=0.65, jitter=0.3)
    sns.boxplot(data=conf, x="top_covariate", y="top_cov_eta2", order=order, ax=axs,
                width=0.55, linewidth=0.9, fliersize=0, showcaps=False,
                boxprops=dict(facecolor="none", edgecolor="black"),
                whiskerprops=dict(color="black"),
                medianprops=dict(color="black", lw=1.3))
    for i, name in enumerate(order):
        n = int((conf["top_covariate"] == name).sum())
        axs.text(i, lim * 0.985, f"n={n}", ha="center", va="top", fontsize=5.8, color="#444")
    axs.set_ylim(0, lim)
    axs.set_xlabel("Dominant covariate", fontsize=9)
    axs.set_ylabel("")
    # sharey shares the tick formatter, so blank the labels rather than the ticks
    axs.tick_params(axis="y", labelleft=False, left=False)
    axs.tick_params(axis="x", labelsize=7, rotation=30)
    for lb in axs.get_xticklabels():
        lb.set_ha("right")
    for side in ("top", "right", "left"):
        axs.spines[side].set_visible(False)

    # the scatter is forced square, so pin the swarm flush against its drawn box
    fig.canvas.draw()
    p = ax.get_position()
    axs.set_position([p.x1 + 0.006, p.y0, p.width * 0.60, p.height])
    return fig, order


def boot_lowess_ci(xv, yv, grid, frac=0.75, nboot=300, seed=0):
    """LOWESS centre line with a percentile bootstrap 95% band on `grid`."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    rng = np.random.default_rng(seed)
    n = len(xv)
    curves = []
    for _ in range(nboot):
        idx = rng.integers(0, n, n)
        try:
            lo = lowess(yv[idx], xv[idx], frac=frac, return_sorted=True)
            curves.append(np.interp(grid, lo[:, 0], lo[:, 1]))
        except Exception:  # a resample can be degenerate; drop it
            pass
    curves = np.array(curves)
    full = lowess(yv, xv, frac=frac, return_sorted=True)
    return (np.interp(grid, full[:, 0], full[:, 1]),
            np.nanpercentile(curves, 2.5, axis=0),
            np.nanpercentile(curves, 97.5, axis=0))


def figS4_lowess(X, meta_df, gene_dict, gene, cov_col, xlabel, letter, seed,
                nboot=300, frac=0.75):
    """Panels H-J — bootstrap LOWESS of one protein against one covariate.

    Drawn separately for the four Race x malignancy strata (White solid, Black dashed;
    benign green, malignant vermillion). Points are omitted for legibility: the question
    is whether the malignant-benign gap persists across the covariate range.
    """
    from utils.nbutils import find_col
    from utils.paper_utils import POOLED_COLORS

    col_mal, col_ben = POOLED_COLORS["Malignant"], POOLED_COLORS["Benign"]
    races = {"White": "White", "Black or African American": "Black"}
    style = {("White", "benign"): (col_ben, "-"), ("White", "malignant"): (col_mal, "-"),
             ("Black", "benign"): (col_ben, "--"), ("Black", "malignant"): (col_mal, "--")}
    malignancy = meta_df["pooled_category"].map(
        lambda x: "malignant" if x == "Malignant"
        else ("benign" if x == "Benign adnexal mass" else None))

    col = find_col(X, gene_dict, gene)
    d = pd.DataFrame({"x": pd.to_numeric(meta_df[cov_col], errors="coerce"),
                      "y": X[col], "race": meta_df["Race"], "mal": malignancy}).dropna()
    d = d[d["race"].isin(races)]
    d["race"] = d["race"].map(races)

    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    for (rc, ml), (color, ls) in style.items():
        sub = d[(d["race"] == rc) & (d["mal"] == ml)]
        if len(sub) < 8:
            continue
        xv, yv = sub["x"].to_numpy(), sub["y"].to_numpy()
        grid = np.linspace(np.percentile(xv, 5), np.percentile(xv, 95), 200)
        cen, lo, hi = boot_lowess_ci(xv, yv, grid, frac=frac, nboot=nboot, seed=seed)
        ax.fill_between(grid, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(grid, cen, color=color, ls=ls, lw=1.8,
                label=f"{rc[0]}·{ml[:3]} (n={len(sub)})")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(f"{gene} (log10)", fontsize=9)
    ax.legend(fontsize=5.8, frameon=False, loc="best", handlelength=3.0,
              handletextpad=0.6, labelspacing=0.35)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    add_panel_label(ax, letter, x=-0.22, y=1.08, fontsize=11)
    fig.tight_layout()
    return fig
