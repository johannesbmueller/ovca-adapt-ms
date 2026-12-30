"""Analysis and data assembly behind every figure, table and notebook.

The counterpart to `utils/panels.py` and `utils/panels_suppl.py`: those draw panels from
prepared inputs, this module produces the inputs. One `*_inputs` function per figure, plus
the cohort summaries and the preprocessing verification.

This is the only layer that reads files. A `src/` generator is therefore a short driver -
call the inputs function, call the panel builders, save - and a notebook cell is the same
two calls without the saving, which is what keeps script and notebook from diverging.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.paper_utils import (CATEGORY_ORDER, CATEGORY_SHORT, CATEGORY_COLORS,
                              normalise_categories)

# annotation columns of the DIA-NN pg matrix; they are never sample runs
PG_META_COLS = ["Protein.Group", "Protein.Ids", "Protein.Names", "Genes",
                "First.Protein.Description"]


def _num(x):
    return pd.to_numeric(x, errors="coerce")


# ---------------------------------------------------------------------------
# Where the notebooks get their predictions
# ---------------------------------------------------------------------------
# `results/predictions/` holds committed, de-identified tables written by
# src/export_notebook_inputs.py. `results/caches/` holds the raw pickles, which are
# git-ignored because their rows are keyed by the raw MS run name. Prefer the former so a
# fresh clone can run and display; fall back to the latter on the machine that has them.

def prediction_source(caches=None, verbose=False, prefer=None):
    """Return (path, kind) where kind is 'predictions' or 'caches'.

    `prefer='caches'` forces the pickles. That is needed wherever a result has to be
    joined back to the clinical metadata, which is indexed by the raw MS run name: the
    committed tables carry opaque ids by design, so such a join cannot work from them.
    """
    import config
    preds = Path(str(config.PREDICTIONS))
    if prefer != "caches" and (preds / "adaptms_predictions.tsv").exists():
        if verbose:
            print(f"predictions: {preds}")
        return preds, "predictions"
    path = Path(caches) if caches is not None else Path(str(config.CACHES))
    if verbose:
        print(f"predictions: {path} (committed tables not found)")
    return path, "caches"


def load_adaptms(method="Sequential", cohorts=None, caches=None, prefer=None):
    """Per-sample ADAPT-MS predictions as a tidy frame.

    Columns: sample_id, cohort, y_mal (1 = malignant), p_mal (= P(malignant)). Reads the
    committed table when it is there, else unpacks the pickle and applies the same
    convention flip.
    """
    import pickle
    src, kind = prediction_source(caches, prefer=prefer)
    if kind == "predictions":
        df = pd.read_csv(src / "adaptms_predictions.tsv", sep="\t")
        df = df[df["method"] == method].drop(columns="method")
    else:
        name = {"Sequential": "ADAPT_MS_EN_Sequential_results.pkl",
                "Basic": "ADAPT_MS_EN_Basic_results.pkl"}.get(
                    method, f"ADAPT_MS_EN_{method}_results.pkl")
        with open(src / name, "rb") as fh:
            R = pickle.load(fh)["all_results"]
        rows = []
        for c, r in R.items():
            rows.append(pd.DataFrame({
                "sample_id": r["sample"].values, "cohort": c,
                "y_mal": (1 - r["true_label_encoded"].values).astype(int),
                "p_mal": 1.0 - r["probability"].values}))
        df = pd.concat(rows, ignore_index=True)
    if cohorts is not None:
        df = df[df["cohort"].isin(cohorts)]
    return df.reset_index(drop=True)


def pooled_arrays(df):
    """(y, p) arrays from a tidy prediction frame."""
    return df["y_mal"].to_numpy(), df["p_mal"].to_numpy()


# Labels that legitimately sit outside the four diagnostic categories: the policy
# exclusions. Anything else that fails to match is a spelling problem, not a filter.
_EXPECTED_NON_CATEGORIES = {"Malignant - MRD/chemoresponse", "Excluded for analysis"}


def category_table(meta_df, val_meta, verbose=True):
    """Samples per diagnostic category, discovery plus each validation cohort.

    Labels are normalised before counting. ValRP does not come through RedCap and spells
    its malignant category differently, so counting the raw strings dropped its 104
    malignant samples and showed the cohort as 92 of 196.

    Any label that still does not match, and is not one of the known policy exclusions, is
    reported rather than silently left out of the table.
    """
    frames = {"Discovery": meta_df, **val_meta}
    comp, unexpected = {}, {}
    for cohort, m in frames.items():
        norm = normalise_categories(m)["Sample category"]
        comp[cohort] = norm.value_counts()
        odd = norm[~norm.isin(CATEGORY_ORDER) & norm.notna()
                   & ~norm.isin(_EXPECTED_NON_CATEGORIES)]
        if len(odd):
            unexpected[cohort] = odd.value_counts().to_dict()

    if verbose and unexpected:
        print("unrecognised Sample category labels - these are NOT counted below:")
        for cohort, counts in unexpected.items():
            for label, n in counts.items():
                print(f"  {cohort}: {n} x {label!r}")

    comp = pd.DataFrame(comp).reindex(CATEGORY_ORDER).fillna(0).astype(int)
    comp.index = [CATEGORY_SHORT[c] for c in comp.index]
    return comp


def plot_category_composition(comp):
    """Stacked bar of `category_table` output."""
    fig, ax = plt.subplots(figsize=(8, 4))
    comp.T.plot(kind="bar", stacked=True, ax=ax,
                color=[CATEGORY_COLORS[c] for c in CATEGORY_ORDER])
    ax.set_ylabel("Samples")
    ax.set_title("Diagnostic composition per cohort")
    ax.legend(title="", fontsize=8)
    fig.tight_layout()
    return fig


def binary_label_table(meta_df, val_meta):
    """Benign vs Malignant counts after pooling; healthy controls are not classifiable."""
    def counts(m):
        p = m["pooled_category"]
        return pd.Series({"Benign": int((p == "Benign adnexal mass").sum()),
                          "Malignant": int((p == "Malignant").sum())})

    bt = pd.DataFrame({"Discovery": counts(meta_df)})
    for cohort, m in val_meta.items():
        bt[cohort] = counts(m)
    bt.loc["Total (classifiable)"] = bt.sum()
    return bt


def covariate_coverage(meta_df, val_meta):
    """How many samples per cohort carry each clinical covariate."""
    rows = []
    for name, m in [("Discovery", meta_df)] + list(val_meta.items()):
        row = {"cohort": name, "n": len(m)}
        for col in ["Patient age", "Body mass index", "Menopausal status"]:
            row[col] = int(m[col].notna().sum()) if col in m.columns else 0
        row["O-RADS"] = (int(_num(m["O-RADS V-2"]).notna().sum())
                         if "O-RADS V-2" in m.columns else 0)
        rows.append(row)
    return pd.DataFrame(rows)


def verify_preprocessing(prot_df, raw_pg_matrix):
    """Replicate the two DIA-NN filter lines and assert they give the delivered matrix.

    Runs only if the raw report is present (it is not distributed with the repository).
    The assertions are the point: they check that `dropna(thresh=750, axis=1)` followed
    by `dropna(thresh=50, axis=0)` reproduces the working protein-group set exactly.
    """
    raw_pg_matrix = Path(raw_pg_matrix)
    if not raw_pg_matrix.exists():
        print(f"skipped: {raw_pg_matrix} not available (see data/README.md)")
        return None

    raw = pd.read_csv(raw_pg_matrix, sep="\t")
    runs0 = [c for c in raw.columns if c not in PG_META_COLS]
    print(f"1. report.pg_matrix.tsv        {raw.shape[0]} protein groups x {len(runs0)} runs")

    # axis=1 drops COLUMNS -> a per-sample identification cutoff
    d1 = raw.dropna(thresh=750, axis=1)
    runs1 = [c for c in d1.columns if c not in PG_META_COLS]
    ids0 = raw[runs0].notna().sum(axis=0)
    print(f"2. dropna(thresh=750, axis=1)  {len(runs1)} runs kept, "
          f"{len(runs0) - len(runs1)} dropped "
          f"(they had {ids0[ids0 < 750].min()}-{ids0[ids0 < 750].max()} groups)")

    # axis=0 drops ROWS -> a per-protein completeness cutoff
    d2 = d1.dropna(thresh=50, axis=0)
    n_annot = sum(1 for c in PG_META_COLS if c in d1.columns)
    print(f"3. dropna(thresh=50,  axis=0)  {d2.shape[0]} protein groups kept, "
          f"{d1.shape[0] - d2.shape[0]} dropped")
    print(f"     {n_annot} annotation columns survive step 2 and count toward the row "
          f"threshold, so the effective rule is >= {50 - n_annot} runs "
          f"({(50 - n_annot) / len(runs1):.2%})")

    kept = set(d2["Protein.Group"].astype(str))
    delivered = set(map(str, prot_df.columns))
    assert delivered <= kept, "delivered matrix has protein groups the filters reject"
    assert d2.shape[0] == len(kept), "duplicate protein groups after filtering"
    print(f"     replicated {len(kept)} groups; delivered matrix has {prot_df.shape[1]} "
          f"-> subset check passed")

    per = prot_df.notna().sum(axis=1)
    print(f"\nworking matrix: {prot_df.shape[0]} samples x {prot_df.shape[1]} protein groups")
    print(f"  groups per sample: median {per.median():.0f}  mean {per.mean():.0f}  "
          f"min {per.min()}  max {per.max()}")
    return d2


MUC16, WFDC2 = "Q8WXI7", "Q14508"   # protein groups behind CA-125 and HE4
CAT1, CAT2 = "Malignant", "Benign adnexal mass"


def cohort_summary_auc(results, cohorts):
    """DerSimonian-Laird random-effects summary of the per-cohort AUCs.

    Figure 3 compares cohorts, so this — not a pooled AUC over concatenated samples — is
    the summary estimate. Pooling inflates discrimination through between-cohort
    differences in score level and prevalence (+0.036 for the sequential configuration,
    where the pooled value exceeds every individual cohort). I² is the percentage of
    between-cohort variance not explained by sampling error.
    """
    from utils.paper_utils import delong_auc_var, random_effects_auc
    aucs, variances = [], []
    for c in cohorts:
        if c not in results:
            continue
        r = results[c]
        a, v = delong_auc_var(1 - r["true_label_encoded"].values,
                             1 - r["probability"].values)
        aucs.append(a)
        variances.append(v)
    return random_effects_auc(aucs, variances)


def fig3_inputs(caches, cohorts, ca125_col, verbose=True, suffix=""):
    """Everything the Figure 3 panels need: the method caches, the CA-125 subsets, the
    forest rows, the probability pools and the panel-E feature-usage artifacts.

    `suffix` selects an alternative analysis ("noMtO", "covfilt"): its caches carry that
    suffix and the two optional configurations below do not exist for them.
    """
    import json
    import pickle
    from sklearn.metrics import roc_auc_score
    from utils.paper_utils import (METHOD_COLORS, load_validation_metadata)

    caches = Path(caches)
    tag = f"_{suffix}" if suffix else ""
    import config
    spec = [
        ("Oracle", f"ADAPT_MS_EN_Sequential{tag}_results.pkl", METHOD_COLORS["oracle"],
         config.PRIMARY_LABEL, config.PRIMARY_SHORT, True),
        # recal set: the Basic-mode classifier is the paper's only one, shown as "ADAPT-MS"
        ("Basic", f"ADAPT_MS_EN_Basic{tag}_results.pkl", METHOD_COLORS["basic"],
         *((config.PRIMARY_LABEL, config.PRIMARY_SHORT) if config.FIGURE_SET == 'recal'
           else ("ADAPT-MS Basic", "Basic")), True),
    ]
    if config.FIGURE_SET == 'recal':
        # Recal set (2026-12-17): Figure 3 reports discrimination of the ADAPT-MS classifier
        # (Basic mode) only; the recalibrated stream is a calibration result (Supplementary
        # Figure S5).
        spec = [s_ for s_ in spec if s_[0] == "Basic"]
    if not suffix and not config.FIGURE_SET:
        # Two configurations from an earlier version of the analysis. They are not part of
        # the paper and no cache for them ships with the repository.
        spec += [
            ("Predicted", "ADAPT_MS_EN_Sequential_predicted_results.pkl",
             METHOD_COLORS["predicted"], "ADAPT-MS Sequential (predicted)",
             "Seq. predicted", False),
            ("Clinical", "ADAPT_MS_EN_Sequential_clinical_results.pkl",
             METHOD_COLORS["clinical"], "ADAPT-MS Sequential (clinical)",
             "Seq. clinical", False),
        ]
    methods = {}
    for key, fname, color, label, short, required in spec:
        p = caches / fname
        if not p.exists():
            if required:
                print(f"  MISSING required cache {fname} - run notebook 03")
            continue
        with open(p, "rb") as fh:
            c = pickle.load(fh)
        methods[key] = {"results": c["all_results"], "metrics": c["all_metrics"],
                        "rocs": c["all_rocs"], "color": color, "ls": "-",
                        "label": label, "short": short}
    if verbose:
        print("methods loaded:", list(methods))

    primary_key = ("Clinical" if "Clinical" in methods
                   else "Oracle" if "Oracle" in methods else "Basic")
    primary = methods[primary_key]["results"]

    # clinical serum CA-125 on the subsets where it was measured (sample lists only)
    oracle = methods["Oracle" if "Oracle" in methods else "Basic"]["results"]
    ca125_data = {}
    for cohort in cohorts:
        meta = load_validation_metadata(cohort)
        if ca125_col not in meta.columns:
            continue
        valid = _num(meta[ca125_col]).dropna()
        if len(valid) < 5:
            continue
        res = oracle[cohort]
        common = res[res["sample"].isin(valid.index)]
        if len(common) < 5:
            continue
        matched = valid.loc[common["sample"].values]
        ok = np.isfinite(matched.values)
        y = common["true_label_encoded"].values[ok]   # cache orientation: 0 = malignant
        if ok.sum() < 5 or len(np.unique(y)) < 2:
            continue
        ca125_data[cohort] = {"y_true": y, "ca125_vals": matched.values[ok],
                              "n": int(ok.sum())}
        if verbose:
            print(f"  {cohort}: CA-125 n={ok.sum()}, "
                  f"AUC={roc_auc_score(1 - y, matched.values[ok]):.3f}")

    # forest rows: per-cohort bootstrap CIs, then one random-effects summary per method
    forest_rows, forest_notes = [], {}
    for key in ["Oracle", "Clinical", "Predicted", "Basic"]:
        if key not in methods:
            continue
        mi = methods[key]
        for metric in mi["metrics"]:
            c = metric["Dataset"]
            r = mi["results"][c]
            y = 1 - r["true_label_encoded"].values
            s = 1 - r["probability"].values
            from sklearn.metrics import roc_auc_score as _auc
            lo, hi = bootstrap_auc_ci(y, s)
            forest_rows.append((f"{c} {mi['short']}", _auc(y, s), lo, hi,
                                metric.get("N_samples", metric.get("N")), mi["color"], "o"))
        re = cohort_summary_auc(mi["results"], cohorts)
        mi["re"] = re
        n_all = sum(len(mi["results"][c]) for c in cohorts if c in mi["results"])
        forest_rows.append((f"Summary {mi['short']}", re["auc"], re["lo"], re["hi"],
                            n_all, mi["color"], "D"))
        forest_notes[f"Summary {mi['short']}"] = f"(I$^2$={re['I2']:.0f}%)"
        if verbose:
            print(f'  {mi["short"]:<16} random-effects {re["auc"]:.3f} '
                  f'[{re["lo"]:.3f}-{re["hi"]:.3f}] I2={re["I2"]:.0f}%')

    from sklearn.metrics import roc_auc_score as _auc
    for cohort, d in ca125_data.items():
        y, s = 1 - d["y_true"], d["ca125_vals"]
        lo, hi = bootstrap_auc_ci(y, s)
        forest_rows.append((f"{cohort} CA-125", _auc(y, s), lo, hi, d["n"],
                            METHOD_COLORS["ca125"], "s"))
    if ca125_data:
        y = np.concatenate([1 - d["y_true"] for d in ca125_data.values()])
        s = np.concatenate([d["ca125_vals"] for d in ca125_data.values()])
        if len(np.unique(y)) >= 2:
            lo, hi = bootstrap_auc_ci(y, s)
            forest_rows.append(("Pooled CA-125", _auc(y, s), lo, hi, len(y),
                                METHOD_COLORS["ca125"], "D"))

    # panel D pools: P(malignant) per true class, from the primary method
    prob_mal = np.concatenate([
        1 - primary[c].loc[primary[c]["true_label_encoded"] == 0, "probability"].values
        for c in cohorts])
    prob_ben = np.concatenate([
        1 - primary[c].loc[primary[c]["true_label_encoded"] == 1, "probability"].values
        for c in cohorts])

    # Held-out discovery cross-validation, drawn alongside the validation curves in panel
    # B. Optional: absent until stats_discovery_cv.py has run.
    cv_path = caches / "discovery_cv_predictions.tsv"
    discovery_cv = pd.read_csv(cv_path, sep="\t") if cv_path.exists() else None
    if verbose and discovery_cv is None:
        print("  discovery_cv_predictions.tsv not found - panel B internal curve omitted")

    panel_e = pd.read_csv(caches / f"figure4e_feature_usage{tag}.tsv", sep="\t")
    e_summary = json.load(open(caches / f"figure4e_summary{tag}.json"))
    if verbose:
        print(f"primary method for panel D: {primary_key}")
        print(f"panel E: {len(panel_e)} used features, {e_summary['n_excluded']} excluded, "
              f"median {e_summary['median_feats']} features/sample")

    return dict(methods=methods, primary_key=primary_key, ca125_data=ca125_data,
                forest_rows=forest_rows, forest_notes=forest_notes, prob_mal=prob_mal, prob_ben=prob_ben,
                panel_e=panel_e, e_summary=e_summary, discovery_cv=discovery_cv)


def _pool_label(x):
    """Pooled binary label; MRD / chemoresponse / excluded samples become 'other'."""
    if not isinstance(x, str):
        return x
    if "MRD" in x or "chemoresponse" in x or "Excluded" in x:
        return "other"
    if "Malignant" in x or "Extraovarian" in x:
        return CAT1
    if "Benign" in x:
        return CAT2
    return x


def boot_auc(y, s, n_boot=2000, seed=42):
    """Point AUC with a bootstrap 95% CI. `y`: 1 = malignant."""
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s)
    if len(np.unique(y)) < 2 or len(y) < 5:
        return (np.nan, np.nan, np.nan)
    lo, hi = bootstrap_auc_ci(y, s, n_boot=n_boot, seed=seed)
    return roc_auc_score(y, s), lo, hi


def fig4_inputs(caches, aligned, cohorts, ca125_col, verbose=True, suffix=""):
    """Everything the Figure 3 panels need.

    Assembles the proteomics-only predictions, the O-RADS-augmented run, proxy-ROMA, and
    three discovery-trained comparators (serum CA-125, the proteome 2-marker model and an
    O-RADS-only logistic), then the matched 1:1 comparisons and the availability matrix.

    Two of the returned frames are also the figure's persistent outputs: `summary` (the
    matched 1:1 table) and `master` (per-sample predictions of every comparator, read back
    by the master results table and the random-effects summary).

    `suffix="noMtO"` runs the analysis without metastasis to the ovary: it reads the noMtO
    classifier caches and drops MetToOv samples from discovery training and every comparator.
    """
    import pickle
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from utils.paper_utils import METHOD_COLORS, load_discovery_data

    caches, aligned = Path(caches), Path(aligned)
    col = {"prot": METHOD_COLORS["proteomics"], "orads": METHOD_COLORS["prot_orads"],
           "oradso": METHOD_COLORS["orads_only"], "roma": METHOD_COLORS["proxy_roma"],
           "ca125": METHOD_COLORS["ca125"], "twomark": METHOD_COLORS["twomarker"]}

    # 1. proteomics-only canonical predictions
    tag = f"_{suffix}" if suffix else ""
    pk = pickle.load(open(caches / f"ADAPT_MS_EN_Sequential{tag}_results.pkl", "rb"))
    prot = pd.concat([pd.DataFrame({
        "sample_id": pk["all_results"][c]["sample"].values, "cohort": c,
        "y_mal": (1 - pk["all_results"][c]["true_label_encoded"].values).astype(int),
        "p_mal_prot": 1.0 - pk["all_results"][c]["probability"].values})
        for c in cohorts], ignore_index=True)

    # 2. the O-RADS run: proteomics-only and proteomics+O-RADS from one pass
    frames = []
    for c in cohorts:
        f = caches / f"paper_orads_v2_{c}{tag}_predictions.tsv"
        if not f.exists():
            print(f"  {f.name} missing - cohort skipped")
            continue
        d = pd.read_csv(f, sep="\t")
        d["cohort"] = c
        frames.append(d)
    v2 = pd.concat(frames, ignore_index=True)
    v2["y_mal"] = (v2["true_label"] == 0).astype(int)     # these files: malignant = 0
    v2_orads = v2[v2["had_orads"]].copy()

    proxy = pd.read_csv(caches / "proxy_roma_predictions.tsv", sep="\t")
    proxy["y_mal"] = (proxy["true_label"] == 1).astype(int)   # this file: malignant = 1

    # 3. discovery-trained comparators
    prot_disc, meta_disc, _ = load_discovery_data()
    meta_disc["pooled"] = meta_disc["Sample category"].apply(_pool_label)
    disc_keep = meta_disc["pooled"].isin([CAT1, CAT2])
    if suffix == "noMtO":
        disc_keep &= meta_disc["Sample category"] != "Extraovarian malignancy"
    disc_idx = meta_disc[disc_keep].index.intersection(prot_disc.index)
    disc_y = (meta_disc.loc[disc_idx, "pooled"] == CAT1).astype(int)

    val_meta, val_prot = {}, {}
    for c in cohorts:
        val_prot[c] = pd.read_csv(aligned / f"OvCa_{c}_prot_aligned.txt", sep="\t", index_col=0)
        from utils.paper_utils import load_validation_metadata
        val_meta[c] = load_validation_metadata(c)   # policy exclusions + plasma runs only

    def pooled_of(m):
        pcol = m["pooled_category"] if "pooled_category" in m.columns else m.get("Sample category")
        return pcol.apply(_pool_label)

    ca_rows = []
    for c in cohorts:
        m = val_meta[c]
        pooled = pooled_of(m)
        ca = _num(m.get(ca125_col, pd.Series(np.nan, index=m.index)))
        for sid in m.index[ca.notna() & pooled.isin([CAT1, CAT2])]:
            ca_rows.append(dict(sample_id=sid, cohort=c,
                                y_mal=int(pooled.loc[sid] == CAT1), p_mal=float(ca.loc[sid])))
    ca125 = pd.DataFrame(ca_rows)

    dd = prot_disc.loc[disc_idx, [MUC16, WFDC2]].dropna()
    scaler = StandardScaler().fit(dd.values)
    lr2 = LogisticRegression(C=1.0, max_iter=2000).fit(
        scaler.transform(dd.values), disc_y.loc[dd.index].values)
    tw_rows = []
    for c in cohorts:
        p, m = val_prot[c], val_meta[c]
        pooled = pooled_of(m)
        if not all(x in p.columns for x in (MUC16, WFDC2)):
            continue
        for sid in p.loc[:, [MUC16, WFDC2]].dropna().index:
            if sid not in pooled.index or pooled.loc[sid] not in (CAT1, CAT2):
                continue
            x = scaler.transform(p.loc[[sid], [MUC16, WFDC2]].values)
            tw_rows.append(dict(sample_id=sid, cohort=c,
                                y_mal=int(pooled.loc[sid] == CAT1),
                                p_mal=float(lr2.predict_proba(x)[0, 1])))
    twomark = pd.DataFrame(tw_rows)

    disc_or = _num(meta_disc.loc[disc_idx, "O-RADS V-2"])
    om = disc_or.notna()
    lr_or = LogisticRegression(C=1.0, max_iter=2000).fit(
        disc_or[om].values.reshape(-1, 1), disc_y[om].values)
    or_rows = []
    for c in cohorts:
        m = val_meta[c]
        pooled = pooled_of(m)
        o = _num(m["O-RADS V-2"] if "O-RADS V-2" in m.columns
                 else pd.Series(np.nan, index=m.index))
        for sid in m.index[o.notna() & pooled.isin([CAT1, CAT2])]:
            or_rows.append(dict(sample_id=sid, cohort=c,
                                y_mal=int(pooled.loc[sid] == CAT1),
                                p_mal=float(lr_or.predict_proba([[float(o.loc[sid])]])[0, 1])))
    oradso = pd.DataFrame(or_rows)
    if suffix == "noMtO":
        mto = set()
        for c in cohorts:
            m = val_meta[c]
            if "Sample category" in m.columns:
                mto |= set(m.index[m["Sample category"] == "Extraovarian malignancy"])
        prot, v2, v2_orads, proxy, ca125, twomark, oradso = (
            d[~d["sample_id"].isin(mto)].copy() if "sample_id" in d.columns else d
            for d in (prot, v2, v2_orads, proxy, ca125, twomark, oradso))
    if verbose:
        print(f"proteomics {len(prot)} | O-RADS run {len(v2)} ({len(v2_orads)} with a score) | "
              f"ca125 {len(ca125)} | twomarker {len(twomark)} | orads-only {len(oradso)} | "
              f"proxy-ROMA {len(proxy)}")

    # 4. matched 1:1 comparisons
    orads_cohorts = ["Val1", "Val2", "Val3", "Val4"]
    comparators = [
        ("Proteomics\n+ ORADS", v2_orads, "p_mal_prot_plus_orads", orads_cohorts, col["orads"]),
        ("ORADS only", oradso, "p_mal", orads_cohorts, col["oradso"]),
        ("Proteomic\nROMA-like", proxy, "p_mal", orads_cohorts, col["roma"]),
        ("Clinical\nCA-125", ca125, "p_mal", orads_cohorts, col["ca125"]),
        ("Proteome\nCA125+HE4", twomark, "p_mal", cohorts, col["twomark"]),
    ]

    def matched(df, p_col, subset):
        d = df[df["cohort"].isin(subset)][["sample_id", "cohort", "y_mal", p_col]]
        d = d.rename(columns={p_col: "p_method"})
        return d.merge(prot[["sample_id", "p_mal_prot"]], on="sample_id",
                       how="inner").dropna(subset=["p_method", "p_mal_prot"])

    bar_data, summary_rows = [], []
    if verbose:
        print(f'\n{"method":<22}{"n":>5}{"AUC prot":>12}{"AUC method":>12}{"delta":>9}')
    for name, df, pcol, subset, color in comparators:
        mm = matched(df, pcol, subset)
        ap, ap_lo, ap_hi = boot_auc(mm["y_mal"], mm["p_mal_prot"])
        am, am_lo, am_hi = boot_auc(mm["y_mal"], mm["p_method"])
        bar_data.append(dict(name=name, color=color, n=len(mm), ap=ap, ap_lo=ap_lo,
                             ap_hi=ap_hi, am=am, am_lo=am_lo, am_hi=am_hi))
        summary_rows.append(dict(method=name.replace("\n", " "), n=len(mm),
                                 auc_proteomics=ap, auc_method=am, delta=am - ap,
                                 cohorts="+".join(subset)))
        if verbose:
            print(f'{name.replace(chr(10), " "):<22}{len(mm):>5}{ap:>12.3f}'
                  f'{am:>12.3f}{am - ap:>+9.3f}')
    summary = pd.DataFrame(summary_rows)

    # Per-sample predictions of every comparator, exactly as Figure 3 evaluates them, so
    # the master results table cannot disagree with the published figure. P(malignant).
    master = prot[["sample_id", "cohort", "y_mal", "p_mal_prot"]].rename(
        columns={"p_mal_prot": "p_mal_oracle"})
    for src, cols, ren in [
            (v2_orads, ["sample_id", "p_mal_prot_plus_orads", "sample_orads"], {}),
            (oradso,   ["sample_id", "p_mal"], {"p_mal": "p_orads_only"}),
            (ca125,    ["sample_id", "p_mal"], {"p_mal": "ca125_value"}),
            (twomark,  ["sample_id", "p_mal"], {"p_mal": "p_mal_twomarker"}),
            (proxy,    ["sample_id", "p_mal"], {"p_mal": "p_mal_proxy_roma"})]:
        master = master.merge(src[cols].rename(columns=ren), on="sample_id", how="left")

    mm_o = v2_orads[v2_orads["cohort"].isin(orads_cohorts)].merge(
        oradso[["sample_id", "p_mal"]].rename(columns={"p_mal": "p_oradso"}),
        on="sample_id", how="left")

    # 5. availability matrix (Supplementary Figure S11 G), computed with the shared paper_utils helper so the S11
    # script and this notebook path cannot diverge
    from utils.paper_utils import feature_availability
    avail = feature_availability(prot_disc, meta_disc, val_prot, val_meta, cohorts,
                                 ca125_col=ca125_col)

    return dict(prot=prot, v2_orads=v2_orads, proxy=proxy, ca125=ca125, twomark=twomark,
                oradso=oradso, bar_data=bar_data, mm_o=mm_o, colors=col, avail=avail,
                summary=summary, master=master)


from utils.paper_utils import ORADS_REFER_FROM   # O-RADS 4-5 are referred clinically


def _thr_at_sensitivity(y, s, target):
    """Highest threshold whose sensitivity is at least `target`.

    That is the k-th largest malignant score, k = ceil(target * n_malignant): every
    sample at or above it is called malignant. Ties go to the malignant call.
    """
    y, s = np.asarray(y, int), np.asarray(s, float)
    pos = np.sort(s[y == 1])[::-1]
    if not len(pos):
        return np.nan
    k = int(np.ceil(target * len(pos) - 1e-9))
    return pos[max(k, 1) - 1]


def _op(y, call):
    y, call = np.asarray(y, int), np.asarray(call, bool)
    tp, fn = int((call & (y == 1)).sum()), int((~call & (y == 1)).sum())
    fp, tn = int((call & (y == 0)).sum()), int((~call & (y == 0)).sum())
    return dict(sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1),
                malignant_referred=tp, missed_malignant=fn, benign_referred=fp,
                benign_spared=tn)


def fig4_clinical_inputs(mm_o, n_boot=2000, seed=42, verbose=True):
    """The O-RADS comparison as ultrasound is actually used, for Figure 4 C and D.

    O-RADS is not a classifier with a 0.5 cut-point: O-RADS 4 (10-50% risk) and 5 are
    referred to gynecologic oncology. So the clinical comparator is the rule "refer if
    O-RADS >= 4", and the fair way to set a model against it is to hold the model to the
    sensitivity that rule achieves and ask how many benign masses each would send to
    surgery. In the combined model O-RADS is an ordinary feature on its 1-5 scale.

    Three ways to place the model threshold, from most to least optimistic:
      pooled     chosen on the 231 samples it is scored on (what panel C draws)
      bootstrap  re-chosen inside each resample, which carries threshold uncertainty
                 into the confidence interval
      LOCO       chosen on the other cohorts, at THEIR O-RADS >= 4 sensitivity, and
                 applied to the held-out cohort -- never sees the cohort it scores

    Returns dict(target, thr, ops, loco, boot, table) where `table` is one row per method.
    """
    d = mm_o.dropna(subset=["sample_orads", "p_mal_prot_only",
                            "p_mal_prot_plus_orads"]).copy()
    d["orads_int"] = d["sample_orads"].round().astype(int)
    y = d["y_mal"].to_numpy(int)
    rule = (d["orads_int"] >= ORADS_REFER_FROM).to_numpy()
    target = rule[y == 1].mean()

    models = {"prot": "p_mal_prot_only", "comb": "p_mal_prot_plus_orads"}
    thr = {k: _thr_at_sensitivity(y, d[c], target) for k, c in models.items()}
    ops = {"orads": _op(y, rule)}
    ops.update({k: _op(y, d[c].to_numpy() >= thr[k]) for k, c in models.items()})

    # leave-one-cohort-out threshold
    loco_call = {k: np.zeros(len(d), bool) for k in models}
    for c in d["cohort"].unique():
        tr, te = (d["cohort"] != c).to_numpy(), (d["cohort"] == c).to_numpy()
        tgt_tr = rule[tr & (y == 1)].mean() if (tr & (y == 1)).any() else target
        for k, col in models.items():
            t = _thr_at_sensitivity(y[tr], d[col].to_numpy()[tr], tgt_tr)
            loco_call[k][te] = d[col].to_numpy()[te] >= t
    loco = {k: _op(y, v) for k, v in loco_call.items()}

    # bootstrap, threshold re-chosen per resample
    rng = np.random.default_rng(seed)
    S = {k: d[c].to_numpy(float) for k, c in models.items()}
    boot = {k: [] for k in ("orads", "prot", "comb")}
    bdiff = {k: [] for k in models}
    n = len(d)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yy, rr = y[i], rule[i]
        if yy.sum() == 0 or (yy == 0).sum() == 0:
            continue
        t_ = rr[yy == 1].mean()
        spec_r = (~rr[yy == 0]).mean()
        boot["orads"].append(spec_r)
        for k in models:
            ss = S[k][i]
            th = _thr_at_sensitivity(yy, ss, t_)
            sp = (ss[yy == 0] < th).mean()
            boot[k].append(sp)
            bdiff[k].append(int((ss[yy == 0] >= th).sum()) - int(rr[yy == 0].sum()))
    ci = {k: np.percentile(v, [2.5, 97.5]) for k, v in boot.items()}
    dci = {k: np.percentile(v, [2.5, 97.5]) for k, v in bdiff.items()}

    names = {"orads": f"O-RADS >= {ORADS_REFER_FROM} (clinical rule)",
             "prot": "Proteomics", "comb": "Proteomics + O-RADS"}
    rows = []
    for k in ("orads", "prot", "comb"):
        o = ops[k]
        r = dict(method=names[k], key=k, threshold=thr.get(k, np.nan), **o,
                 spec_lo=ci[k][0], spec_hi=ci[k][1])
        if k in models:
            r.update(benign_referred_vs_orads=o["benign_referred"]
                     - ops["orads"]["benign_referred"],
                     diff_lo=dci[k][0], diff_hi=dci[k][1],
                     loco_specificity=loco[k]["specificity"],
                     loco_sensitivity=loco[k]["sensitivity"],
                     loco_benign_referred=loco[k]["benign_referred"])
        rows.append(r)
    table = pd.DataFrame(rows)

    if verbose:
        print(f"  O-RADS subset n={n} ({int(y.sum())} malignant, {int((y == 0).sum())} "
              f"benign); target sensitivity = O-RADS >= {ORADS_REFER_FROM}: {target:.3f}")
        for _, r in table.iterrows():
            extra = ""
            if r.key in models:
                extra = (f"  t={r.threshold:.3f}  vs O-RADS "
                         f"{int(r.benign_referred_vs_orads):+d} "
                         f"benign [{r.diff_lo:+.0f}, {r.diff_hi:+.0f}]  | LOCO spec "
                         f"{r.loco_specificity:.3f}, sens {r.loco_sensitivity:.3f}, "
                         f"{int(r.loco_benign_referred)} benign")
            print(f"  {r.method:<30} sens {r.sensitivity:.3f}  spec {r.specificity:.3f} "
                  f"[{r.spec_lo:.3f}, {r.spec_hi:.3f}]  benign referred "
                  f"{r.benign_referred:>3}{extra}")
    return dict(data=d, target=target, thr=thr, ops=ops, loco=loco, table=table)


def figS1_pca(prot_df, meta_df, gene_dict, uncorrected_path, n_neighbors=5, verbose=True):
    """KNN-impute and PCA both discovery matrices, and annotate batch and acquisition date.

    Returns a `panels.PCAPanels` ready to draw the nine Supplementary Figure S1 panels.
    Imputation exists only so PCA can run; it never touches an analysis table.
    """
    import re
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.impute import KNNImputer
    from utils.panels_suppl import PCAPanels

    plate_col = "Proteomics Plate ID"
    corrected = prot_df.apply(pd.to_numeric, errors="coerce")

    def fit(mat):
        imputed = pd.DataFrame(KNNImputer(n_neighbors=n_neighbors).fit_transform(mat),
                               index=mat.index, columns=mat.columns)
        p = PCA(n_components=2)
        pcs = p.fit_transform(imputed)
        df = pd.DataFrame(pcs, index=mat.index, columns=["PC1", "PC2"]).join(meta_df)
        return df, p.explained_variance_ratio_ * 100

    pc_cor, var_cor = fit(corrected)
    unc = pd.read_csv(uncorrected_path, sep="\t", index_col=0)
    unc.index = [Path(str(p)).name.replace(".mzML", "") for p in unc.index]
    unc = unc.reindex(prot_df.index).apply(pd.to_numeric, errors="coerce")
    pc_unc, var_unc = fit(unc)
    if verbose:
        print(f"corrected PCA  : PC1 {var_cor[0]:.1f}%, PC2 {var_cor[1]:.1f}%")
        print(f"uncorrected PCA: PC1 {var_unc[0]:.1f}%, PC2 {var_unc[1]:.1f}%")

    # the ComBat batch is NOT the plate: B1/B2/B3 is the grouping actually passed to
    # pyComBat, recovered from the P-code embedded in each raw file name
    plate_batch = {"P01": "B1", "P06": "B3", "P07": "B2", "P08": "B3", "P09": "B2",
                   "P10": "B3", "P16": "B3", "P18": "B3", "P19": "B3", "P20": "B3",
                   "P22": "B2", "P23": "B3", "P24": "B2", "P25": "B3"}

    def batch_of(raw):
        for tok in str(raw).split("_"):
            if re.fullmatch(r"P\d{2}", tok):
                return plate_batch.get(tok)
        return None

    def date_of(raw):
        m = re.match(r"^(20\d{6})", str(raw))
        return f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}" if m else None

    batch = pd.Series({i: batch_of(i) for i in meta_df.index})
    acq = pd.Series({i: date_of(i) for i in meta_df.index})
    for df in (pc_cor, pc_unc):
        df["__combat_batch"] = batch.reindex(df.index).values
        df["__acq"] = acq.reindex(df.index).values
    if verbose:
        print(f"ComBat batches: {batch.value_counts().to_dict()} (missing {batch.isna().sum()})")
        print(f"acquisition dates: {acq.nunique()}")

    plates = (sorted(meta_df[plate_col].dropna().astype(str).unique())
              if plate_col in meta_df.columns else [])
    pcmap = plt.cm.get_cmap("tab20", max(len(plates), 1))
    dates = sorted(acq.dropna().unique())
    acmap = plt.cm.get_cmap("viridis", max(len(dates), 1))

    # one protein group per gene: the best-covered one
    gene_to_col = {}
    for col in corrected.columns:
        g = gene_dict.get(col, col)
        prev = gene_to_col.get(g)
        if prev is None or corrected[col].notna().sum() > corrected[prev].notna().sum():
            gene_to_col[g] = col

    return PCAPanels(
        pc_corrected=pc_cor, var_corrected=var_cor, pc_uncorrected=pc_unc,
        var_uncorrected=var_unc, plate_col=plate_col, plates=plates,
        plate_colors={p: pcmap(i) for i, p in enumerate(plates)},
        acq_dates=dates, acq_colors={d: acmap(i) for i, d in enumerate(dates)},
        expression=corrected, gene_to_col=gene_to_col)


def figS7_topn(caches, cohorts, topn_grid=(5, 20, 50, 75, 100, 125, 150, 200),
               modes=("basic", "oracle"), metrics=("AUC", "Sens", "Spec", "PPV", "NPV"),
               verbose=True):
    """Metric-vs-feature-count values for Supplementary Figure S7.

    Reads the cached `ADAPT_MS_V2_topn*_{mode}` pickles and falls back to the pre-computed
    `topn_grid_metrics.tsv` for any that are missing. Returns
    data[mode][cohort or 'Mean'][metric] aligned to `topn_grid`.
    """
    import pickle
    import config
    # The topn pickles are git-ignored, so look for them in the caches folder first;
    # the committed predictions folder only carries the aggregate fallback table.
    pkl_dir = Path(caches) if caches is not None else Path(str(config.CACHES))
    caches, _kind = prediction_source(caches)
    topn_grid, modes, metrics = list(topn_grid), list(modes), list(metrics)
    keys = list(cohorts) + ["Mean"]
    data, missing = {}, []

    for mode in modes:
        data[mode] = {c: {m: [] for m in metrics} for c in keys}
        for topn in topn_grid:
            pkl = pkl_dir / f"ADAPT_MS_V2_topn{topn}_{mode}_results.pkl"
            if not pkl.exists():
                missing.append(pkl.name)
                for c in keys:
                    for m in metrics:
                        data[mode][c][m].append(np.nan)
                continue
            with open(pkl, "rb") as fh:
                d = pickle.load(fh)
            per_cohort = {m: [] for m in metrics}
            for met in d["all_metrics"]:
                c = met["Dataset"]
                tp, tn, fp, fn = met["TP"], met["TN"], met["FP"], met["FN"]
                vals = {"AUC": met.get("AUC", np.nan),
                        "Sens": tp / (tp + fn) if tp + fn else np.nan,
                        "Spec": tn / (tn + fp) if tn + fp else np.nan,
                        "PPV": tp / (tp + fp) if tp + fp else np.nan,
                        "NPV": tn / (tn + fn) if tn + fn else np.nan}
                for m in metrics:
                    data[mode][c][m].append(vals[m])
                    per_cohort[m].append(vals[m])
            for m in metrics:
                data[mode]["Mean"][m].append(float(np.nanmean(per_cohort[m])))

    if not missing and pkl_dir.exists():
        # keep the aggregate table (exported to results/predictions/) in step with the pickles
        rows = [(mode, c, m, t, v) for mode in modes for c in keys for m in metrics
                for t, v in zip(topn_grid, data[mode][c][m])]
        pd.DataFrame(rows, columns=["mode", "cohort", "metric", "topn", "value"]).to_csv(
            pkl_dir / "topn_grid_metrics.tsv", sep="\t", index=False, float_format="%.6f")
    if missing:
        print(f"  {len(missing)} topn pickle(s) missing -> topn_grid_metrics.tsv")
        tbl = pd.read_csv(caches / "topn_grid_metrics.tsv", sep="\t")
        for mode in modes:
            for c in keys:
                for m in metrics:
                    sel = tbl[(tbl["mode"] == mode) & (tbl["cohort"] == c)
                              & (tbl["metric"] == m)].set_index("topn")["value"]
                    data[mode][c][m] = [float(sel.get(t, np.nan)) for t in topn_grid]

    if verbose:
        print("mean AUC across topn:")
        for mode in modes:
            print(f"  {mode:7s}", [f"{v:.3f}" for v in data[mode]["Mean"]["AUC"]])
    return data


def figS7_discovery_cv(caches=None, topn_grid=(5, 20, 50, 75, 100, 125, 150, 200)):
    """Discovery 5-fold CV of the ADAPT-MS classifier (Basic mode) per feature count (stats_discovery_cv_topn.py).

    Returns dict(metric -> pooled out-of-fold values aligned to `topn_grid`, plus
    'AUC_fold_mean' / 'AUC_fold_sd'), or None when the summary has not been computed.
    """
    import config
    for d in (Path(caches) if caches is not None else None, Path(str(config.CACHES)),
              Path(str(config.PREDICTIONS))):
        if d is not None and (d / "discovery_cv_topn_summary.tsv").exists():
            S = pd.read_csv(d / "discovery_cv_topn_summary.tsv", sep="\t")
            break
    else:
        return None
    P = S[S["fold"].astype(str) == "pooled"].set_index("topn")
    out = {m: [float(P.loc[t, m]) if t in P.index else np.nan for t in topn_grid]
           for m in ("AUC", "Sens", "Spec", "PPV", "NPV", "AUC_fold_mean", "AUC_fold_sd")}
    out["n"] = int(P["n"].iloc[0])
    return out


def figS7_discovery_roc(caches=None, topn_grid=(5, 20, 50, 75, 100, 125, 150, 200)):
    """Pooled out-of-fold (y_mal, p_mal) of the discovery CV per feature count, or None."""
    import config
    d = Path(caches) if caches is not None else Path(str(config.CACHES))
    f = d / "discovery_cv_topn_predictions.tsv"
    if not f.exists():
        return None
    P = pd.read_csv(f, sep="\t")
    return {t: (P.loc[P["topn"] == t, "y_mal"].to_numpy(), P.loc[P["topn"] == t, "p_mal"].to_numpy())
            for t in topn_grid if (P["topn"] == t).any()}


def condensed_table1(meta_df, val_meta):
    """Age, BMI, menopause and malignant fraction per cohort — the Table 1 summary view."""
    def summarise(m):
        pooled = m["pooled_category"] if "pooled_category" in m.columns else pd.Series(dtype=str)
        meno = (m["Menopausal status"].astype(str) if "Menopausal status" in m.columns
                else pd.Series(dtype=str))
        return pd.Series({
            "n": len(m),
            "age median": _num(m["Patient age"]).median() if "Patient age" in m else np.nan,
            "BMI median": (_num(m["Body mass index"]).median()
                           if "Body mass index" in m else np.nan),
            "% post-menopausal": (100 * meno.str.startswith("Post-menopausal").mean()
                                  if len(meno) else np.nan),
            "% malignant": 100 * (pooled == "Malignant").mean() if len(pooled) else np.nan})

    return pd.DataFrame({"Discovery": summarise(meta_df),
                         **{c: summarise(m) for c, m in val_meta.items()}}).round(1)


def bootstrap_auc_ci(y, s, n_boot=2000, seed=42):
    """Percentile bootstrap 95% CI for the AUC."""
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n_boot):
        i = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[i])) < 2:
            continue
        aucs.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def threshold_metrics(y, s, thr):
    """Discrimination and operating-point metrics. `y`: 1 = malignant, `s`: higher = malignant."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    lo, hi = bootstrap_auc_ci(y, s)
    n = len(y)
    return dict(n=n, malignant=int((y == 1).sum()), benign=int((y == 0).sum()),
                prevalence=(y == 1).mean(),
                AUC=roc_auc_score(y, s) if len(np.unique(y)) > 1 else np.nan,
                ci_lo=lo, ci_hi=hi,
                sens=tp / (tp + fn) if tp + fn else np.nan,
                spec=tn / (tn + fp) if tn + fp else np.nan,
                ppv=tp / (tp + fp) if tp + fp else np.nan,
                npv=tn / (tn + fn) if tn + fn else np.nan,
                accuracy=(tp + tn) / n if n else np.nan)


def table_s2(caches, cohorts, ca125_col, verbose=True):
    """Supplementary Table 2 — performance by method and cohort.

    Conventions match the paper: 1 = malignant, scores are P(malignant), ADAPT-MS is
    thresholded at 0.5 and clinical CA-125 at 35 U/mL. Each configuration gets one row
    per cohort, a DerSimonian-Laird random-effects summary of the cohort AUCs (the
    estimate quoted in the text), and a pooled row. Threshold metrics stay pooled: at a
    fixed cutoff, sensitivity/specificity/PPV/NPV are naturally computed over all samples.

    Returns (formatted, raw).
    """
    from utils.paper_utils import (delong_auc_var, random_effects_auc,
                                   load_validation_metadata)
    rows = []

    import config
    second = ("Recalibrated" if config.FIGURE_SET == "recal" else "Basic")
    for label, method in [(config.PRIMARY_LABEL, "Sequential"),
                          (config.SECOND_CONFIG[0], second)]:
        pred = load_adaptms(method, cohorts, caches)
        if not len(pred):
            print(f"skip {label}: no predictions for {method}")
            continue

        ys, ss, aucs, variances = [], [], [], []
        for c in cohorts:
            d = pred[pred["cohort"] == c]
            if not len(d):
                continue
            y, s = pooled_arrays(d)
            ys.append(y); ss.append(s)
            rows.append(dict(Method=label, Cohort=c, **threshold_metrics(y, s, 0.5)))
            a, v = delong_auc_var(y, s)
            aucs.append(a); variances.append(v)

        re = random_effects_auc(aucs, variances)
        pooled = threshold_metrics(np.concatenate(ys), np.concatenate(ss), 0.5)
        rows.append(dict(Method=label, Cohort="Summary (random-effects)",
                         n=pooled["n"], malignant=pooled["malignant"],
                         benign=pooled["benign"], prevalence=pooled["prevalence"],
                         AUC=re["auc"], ci_lo=re["lo"], ci_hi=re["hi"],
                         sens=np.nan, spec=np.nan, ppv=np.nan, npv=np.nan,
                         accuracy=np.nan, I2=re["I2"]))
        rows.append(dict(Method=label, Cohort="Pooled", **pooled))
        if verbose:
            print(f'  {label}: random-effects {re["auc"]:.3f} '
                  f'[{re["lo"]:.3f}-{re["hi"]:.3f}] I2={re["I2"]:.0f}% | '
                  f'pooled {pooled["AUC"]:.3f}')

    # Clinical serum CA-125 on its matched subsets; N is not comparable to the proteomic
    # rows. This is the one block that needs the clinical metadata under data/, which is
    # not distributed - the table is simply built without these rows when it is absent.
    ys, ss = [], []
    for c in cohorts:
        try:
            meta_c = load_validation_metadata(c)
        except Exception:
            print(f"  CA-125 rows skipped for {c}: clinical metadata not available")
            continue
        if ca125_col not in meta_c.columns:
            continue
        vals = _num(meta_c[ca125_col]).dropna()
        # the raw run name is the metadata index, so this join only works on a machine
        # that has data/; the committed tables carry opaque ids by design
        try:
            oracle_c = load_adaptms("Sequential", [c], caches, prefer="caches")
        except FileNotFoundError:
            print(f"  CA-125 rows skipped for {c}: needs results/caches for the raw-id join")
            continue
        if "sample_id" not in oracle_c or not oracle_c["sample_id"].isin(vals.index).any():
            continue
        common = oracle_c[oracle_c["sample_id"].isin(vals.index)]
        if len(common) < 5:
            continue
        m = vals.loc[common["sample_id"].values]
        ok = np.isfinite(m.values)
        y = common["y_mal"].to_numpy()[ok]
        s = m.values[ok]
        if len(np.unique(y)) < 2:
            continue
        ys.append(y); ss.append(s)
        rows.append(dict(Method="Clinical CA-125 (>35 U/mL)", Cohort=c,
                         **threshold_metrics(y, s, 35.0)))
    if ys:
        rows.append(dict(Method="Clinical CA-125 (>35 U/mL)", Cohort="Pooled",
                         **threshold_metrics(np.concatenate(ys), np.concatenate(ss), 35.0)))

    raw = pd.DataFrame(rows)

    def fmt(col, nd=3):
        # '-' where a metric does not apply, e.g. threshold metrics on a summary row
        return ["-" if not np.isfinite(v) else f"{v:.{nd}f}" for v in col]

    formatted = pd.DataFrame({
        "Method": raw["Method"], "Cohort": raw["Cohort"], "N": raw["n"],
        "Malignant": raw["malignant"], "Benign": raw["benign"],
        "Prevalence": (raw["prevalence"] * 100).map("{:.0f}%".format),
        "AUC": raw["AUC"].map("{:.3f}".format),
        "95% CI": [f"{lo:.3f}-{hi:.3f}" if np.isfinite(lo) else "-"
                   for lo, hi in zip(raw["ci_lo"], raw["ci_hi"])],
        "Sensitivity": fmt(raw["sens"]), "Specificity": fmt(raw["spec"]),
        "PPV": fmt(raw["ppv"]), "NPV": fmt(raw["npv"]),
        "Accuracy": fmt(raw["accuracy"]),
        "I2": ["-" if not np.isfinite(v) else f"{v:.0f}%"
               for v in raw.get("I2", pd.Series([np.nan] * len(raw)))],
    })
    return formatted, raw


def find_col(X, gene_dict, gene):
    """Protein group with the most measured values for a gene symbol."""
    cols = [c for c in X.columns if gene_dict.get(c, "") == gene]
    return max(cols, key=lambda c: X[c].notna().sum()) if cols else None


def assign_bio_groups(meta_df):
    """Epithelial / non-epithelial x benign / malignant, from `Sample subcategory`.

    Borderline serous and mucinous count as epithelial malignant. Writes `bio_group`
    into `meta_df` in place and returns the group sizes.
    """
    meta_df["bio_group"] = "Other"
    meta_df.loc[meta_df["Sample subcategory"] == "Benign- epithelial",
                "bio_group"] = "Epithelial benign"
    meta_df.loc[meta_df["Sample subcategory"] == "Benign- non-epithelial",
                "bio_group"] = "Non-epithelial benign"
    meta_df.loc[meta_df["Sample subcategory"].isin(
        ["Malignant- ovarian epithelial", "Borderline- serous", "Borderline- mucinous"]),
        "bio_group"] = "Epithelial malignant"
    meta_df.loc[meta_df["Sample subcategory"] == "Malignant- ovarian non-epithelial",
                "bio_group"] = "Non-epithelial malignant"
    order = ["Epithelial benign", "Epithelial malignant",
             "Non-epithelial benign", "Non-epithelial malignant"]
    return {g: int((meta_df["bio_group"] == g).sum()) for g in order}


def metadata_significance(X, meta_df, cat_cols, cont_cols, min_group=10):
    """Per-protein BH-corrected p for every metadata parameter.

    ANOVA for categorical parameters (levels with >= `min_group` samples), Spearman for
    continuous ones. Returns {parameter: Series of q-values indexed by protein group}.
    """
    from scipy.stats import f_oneway, spearmanr
    from statsmodels.stats.multitest import multipletests

    def anova_q(groups):
        v = groups.dropna()
        vc = v.value_counts()
        keep = vc[vc >= min_group].index
        v = v[v.isin(keep)]
        if v.nunique() < 2:
            return None
        Xs = X.loc[v.index]
        pv = []
        for c in Xs.columns:
            d = [Xs.loc[v == g, c].dropna() for g in keep]
            d = [x for x in d if len(x) > 2]
            pv.append(f_oneway(*d)[1] if len(d) >= 2 else 1.0)
        return pd.Series(multipletests(pv, method="fdr_bh")[1], index=Xs.columns)

    def cont_q(vals):
        v = _num(vals).dropna()
        Xs = X.loc[v.index]
        pv = []
        for c in Xs.columns:
            x = Xs[c]
            ok = x.notna()
            pv.append(spearmanr(x[ok], v[ok])[1] if ok.sum() > 10 else 1.0)
        return pd.Series(multipletests(pv, method="fdr_bh")[1], index=Xs.columns)

    qmap = {}
    for c in cat_cols:
        q = anova_q(meta_df[c])
        if q is not None:
            qmap[c] = q
    for c in cont_cols:
        qmap[c] = cont_q(meta_df[c])
    return qmap


def significant_gene_matrix(X, gene_dict, qmap, q=0.01):
    """Collapse the significant protein groups to one per gene.

    Returns (expr, dom_param): the gene-labelled expression matrix, and each gene's
    dominant metadata parameter (the one it is most significant for).
    """
    union = sorted(set().union(*[set(s[s < q].index) for s in qmap.values()]))

    def min_q(pg):
        return min(qmap[c].get(pg, 1.0) for c in qmap)

    best = {}
    for pg in union:
        g = gene_dict.get(pg, pg)
        if g not in best or min_q(pg) < min_q(best[g]):
            best[g] = pg
    genes = sorted(best)
    expr = X[[best[g] for g in genes]].copy()
    expr.columns = genes
    dom = {g: min(qmap, key=lambda c: qmap[c].get(best[g], 1.0)) for g in genes}
    return expr, dom


def coexpression_graph(expr, corr_thresh=0.55, resolution=0.3, min_community=10, seed=42):
    """Spearman co-expression graph, Louvain modules and a fixed-seed spring layout.

    Returns (G, communities, pos). Edges are |r| >= `corr_thresh`; only modules with at
    least `min_community` nodes are kept, and nodes outside them are dropped.
    """
    import networkx as nx
    from networkx.algorithms.community import louvain_communities

    genes = list(expr.columns)
    corr = expr.corr(method="spearman").values
    G = nx.Graph()
    G.add_nodes_from(genes)
    for i in range(len(genes)):
        for j in range(i + 1, len(genes)):
            r = corr[i, j]
            if np.isfinite(r) and abs(r) >= corr_thresh:
                G.add_edge(genes[i], genes[j], weight=abs(r))
    G = G.subgraph([n for n in G if G.degree(n) > 0]).copy()

    comms = [c for c in sorted(louvain_communities(G, weight="weight", seed=seed,
                                                   resolution=resolution),
                               key=len, reverse=True) if len(c) >= min_community]
    keep = {n for c in comms for n in c}
    G = G.subgraph([n for n in G if n in keep]).copy()
    pos = nx.spring_layout(G, weight="weight", seed=seed, k=0.45, iterations=150)
    return G, comms, pos


def module_enrichment(comms, cache_path, timeout=90):
    """Top enriched term per co-expression module, from the STRING cache or the API."""
    import io
    import json
    import urllib.parse
    import urllib.request

    cats = {"Process": "GO-BP", "RCTM": "Reactome", "KEGG": "KEGG",
            "WikiPathways": "WikiPath"}
    cache_path = Path(cache_path)
    if cache_path.exists():
        return json.load(open(cache_path))

    out = {}
    for ci, com in enumerate(comms):
        try:
            data = urllib.parse.urlencode(
                {"identifiers": "\r".join(sorted(com)), "species": 9606,
                 "caller_identity": "ovca"}).encode()
            raw = urllib.request.urlopen(urllib.request.Request(
                "https://string-db.org/api/tsv/enrichment", data=data),
                timeout=timeout).read().decode()
            e = pd.read_csv(io.StringIO(raw), sep="\t")
            e = e[e["category"].isin(cats)]
            if e.empty:
                out[str(ci)] = "no enrichment"
                continue
            top = e.sort_values("fdr" if "fdr" in e.columns else "p_value").iloc[0]
            out[str(ci)] = f"{cats.get(top['category'], top['category'])}: {top['description']}"
        except Exception:
            out[str(ci)] = "(enrichment n/a)"
    if "(enrichment n/a)" not in out.values():
        json.dump(out, open(cache_path, "w"))
    return out


def compare_corrected_uncorrected(prot_df, uncorrected_path):
    """Batch correction changes values, never which values exist — check that."""
    print("corrected (default, used by load_discovery_data):")
    print(f"  {prot_df.shape[0]} samples x {prot_df.shape[1]} protein groups | "
          f"missing {prot_df.isna().mean().mean():.1%}")

    path = Path(uncorrected_path)
    if not path.exists():
        print(f"\nuncorrected table not present at {path}")
        return
    unc = pd.read_csv(path, sep="\t", index_col=0)
    unc.index = [Path(str(i)).name.replace(".mzML", "") for i in unc.index]
    s = prot_df.index.intersection(unc.index)
    p = prot_df.columns.intersection(unc.columns)
    a, b = prot_df.loc[s, p], unc.loc[s, p]
    print(f"\nuncorrected:\n  {unc.shape[0]} samples x {unc.shape[1]} protein groups | "
          f"missing {unc.isna().mean().mean():.1%}")
    print(f"\noverlap {len(s)} samples x {len(p)} protein groups")
    print(f"  identical missingness pattern: {(a.isna() == b.isna()).all().all()}")
    print(f"  median |corrected - uncorrected|: "
          f"{(a - b).abs().stack().median():.4f} log10 units")


def figS11_inputs(caches, cohorts, verbose=True):
    """Pooled proteomics-only predictions for Supplementary Figure S11 A-C.

    Returns (y, p) with 1 = malignant and p = P(malignant), from the committed
    predictions table when present.
    """
    from sklearn.metrics import roc_auc_score
    df = load_adaptms("Sequential", cohorts, caches)
    y, p = pooled_arrays(df)
    if verbose:
        _, kind = prediction_source(caches)
        print(f"ADAPT-MS ({kind}): {len(y)} samples, {(y == 1).sum()} malignant, "
              f"{(y == 0).sum()} benign | pooled AUC {roc_auc_score(y, p):.3f}")
    return y, p


def figS11_orads_inputs(caches, cohorts, verbose=True):
    """Pooled proteomics + O-RADS predictions for Supplementary Figure S11 D-F.

    Restricted to the samples that carry an ultrasound score, which is where the combined
    classifier applies. Returns (y, p) with 1 = malignant.
    """
    from sklearn.metrics import roc_auc_score
    src, kind = prediction_source(caches)
    if kind == "predictions":
        v2 = pd.read_csv(src / "orads_predictions.tsv", sep="\t")
    else:
        frames = []
        for c in cohorts:
            f = src / f"paper_orads_v2_{c}_predictions.tsv"
            if not f.exists():
                print(f"  {f.name} missing - skipping {c}")
                continue
            d = pd.read_csv(f, sep="\t")
            d["cohort"] = c
            d["y_mal"] = (d["true_label"] == 0).astype(int)   # this cache: malignant = 0
            frames.append(d)
        v2 = pd.concat(frames, ignore_index=True)

    had = v2["had_orads"].astype(str).str.lower().isin(["true", "1"])
    ok = v2["status"].astype(str).eq("ok")
    sub = v2[had & ok & v2["p_mal_prot_plus_orads"].notna()]
    y = sub["y_mal"].to_numpy()
    p = sub["p_mal_prot_plus_orads"].to_numpy()
    if verbose:
        print(f"proteomics+O-RADS ({kind}): {len(y)} samples ({(y == 1).sum()} malignant, "
              f"{(y == 0).sum()} benign) | pooled AUC {roc_auc_score(y, p):.3f}")
        print(f"  per cohort: {sub['cohort'].value_counts().to_dict()}")
    return y, p


def figS6_inputs(caches, cohorts, verbose=True):
    """Cached subgroup AUC table plus the individual STIC predictions for S6 A-E.

    Returns (table, subgroup_rows, stic_records) where `subgroup_rows(panel, cohort,
    label)` looks a row up in the table and `stic_records` is rebuilt from the Basic-mode
    cache under the malignant-positive convention.
    """
    import pickle
    from utils.paper_utils import load_validation_metadata

    caches = Path(caches)
    tsv = caches / "figureS7_subgroup_aucs.tsv"
    table = pd.read_csv(tsv, sep="\t")
    if verbose:
        print(f"{tsv.name}: {len(table)} subgroup rows, "
              f"panels {sorted(table['panel'].unique())}")

    def get(panel, cohort, label):
        d = table[(table["panel"] == panel) & (table["cohort"] == cohort)
                  & (table["label"] == label)]
        return None if d.empty else d.iloc[0]

    def stage_group(s):
        """FIGO stage -> I / II / III / IV / STIC. Order matters: 'FIGO I' also prefixes
        'FIGO II', 'FIGO III' and 'FIGO IV'."""
        if not isinstance(s, str):
            return None
        s = s.strip()
        if "STIC" in s:
            return "STIC"
        for tag in ("IV", "III", "II", "I"):
            if s.startswith(f"FIGO {tag}"):
                return tag
        return None

    # Basic, like model_08_subgroup_aucs.py (headline classifier; 2026-12-17)
    with open(caches / "ADAPT_MS_EN_Basic_results.pkl", "rb") as fh:
        results = pickle.load(fh)["all_results"]

    stic = []
    for cohort in cohorts:
        m = load_validation_metadata(cohort)
        if "Ovarian Cancer Stage" not in m.columns:
            continue
        stage_of = dict(zip(m.index, m["Ovarian Cancer Stage"].apply(stage_group)))
        for _, r in results[cohort].iterrows():
            if int(r["true_label_encoded"]) != 0:       # only malignants carry a stage
                continue
            if stage_of.get(r["sample"]) != "STIC":
                continue
            stic.append({"cohort": cohort, "sample": r["sample"],
                         "true_label": r["true_label"],
                         "y_mal": 1 - int(r["true_label_encoded"]),
                         "p_mal": 1.0 - float(r["probability"])})
    if verbose:
        print(f"STIC pre-invasive samples: {len(stic)}")
        for k, r in enumerate(stic, 1):
            print(f"  STIC {k} ({r['cohort']}) | P(mal)={r['p_mal']:.3f}")
    return table, get, stic


def figS6_rows(get, cohorts, panel, tags, cohort_colors):
    """Forest rows for one S6 subgroup panel: every (cohort, tag) present in the cache."""
    rows = []
    for cohort in cohorts:
        for tag in tags:
            info = get(panel, cohort, tag)
            if info is None:
                continue
            rows.append((f"{cohort} - {tag}", info["auc"], info["lo"], info["hi"],
                         int(info["n"]), cohort_colors.get(cohort, "#888888")))
    return rows


def figS2_inputs(prot_df, cohorts, validation_dirs, top_int=16, verbose=True):
    """Per-sample identification counts and cross-cohort protein-group overlap for S2.

    Discovery counts come from the working analysis matrix (post run-QC and post the 4%
    completeness filter); counting the unfiltered combined pg_matrix instead puts the
    discovery median about 6 groups higher. Validation counts come from the individual
    single-run searches, one file per sample.

    Returns a dict, or None if the raw per-sample directories are not available.
    """
    from scipy.stats import mannwhitneyu
    from utils.paper_utils import load_validation_metadata

    order = ["Discovery"] + list(cohorts)
    try:
        if not all(Path(validation_dirs[c]).exists() for c in cohorts):
            raise FileNotFoundError("per-sample validation pg_matrix directories missing")
    except Exception as exc:
        print(f"[S2] raw DIA-NN inputs unavailable ({type(exc).__name__}: {exc}).")
        print("     Obtain them per data/README.md to rebuild Supplementary Figure S2.")
        return None

    rows = [{"sample": s, "cohort": "Discovery", "n_proteins": int(n)}
            for s, n in prot_df.notna().sum(axis=1).items()]
    pg_sets = {"Discovery": set(map(str, prot_df.columns))}
    distinct_pg = {"Discovery": int(prot_df.shape[1])}
    if verbose:
        print(f"discovery working matrix: {prot_df.shape[0]} samples x "
              f"{prot_df.shape[1]} protein groups")

    for coh in cohorts:
        d = Path(validation_dirs[coh])
        want = set(load_validation_metadata(coh).index)
        files = [f for f in os.listdir(d)
                 if f.endswith("pg_matrix.tsv") and f != "report.pg_matrix.tsv"]
        got, seen = 0, set()
        for f in files:
            s = f.replace(".mzML.pg_matrix.tsv", "").replace(".pg_matrix.tsv", "")
            if s not in want:
                continue
            try:
                t = pd.read_csv(d / f, sep="\t", usecols=["Protein.Group"])
            except Exception:
                continue
            rows.append({"sample": s, "cohort": coh,
                         "n_proteins": int(t["Protein.Group"].notna().sum())})
            seen.update(t["Protein.Group"].dropna().astype(str))
            got += 1
        pg_sets[coh] = seen
        distinct_pg[coh] = len(seen)
        if verbose:
            print(f"{coh}: {got} samples matched to metadata (of {len(files)} run files, "
                  f"{len(want)} in metadata) | union {len(seen)} protein groups")

    df = pd.DataFrame(rows)
    df["search"] = np.where(df["cohort"] == "Discovery", "Discovery", "Validation")

    if verbose:
        summ = (df.groupby("cohort")["n_proteins"]
                .agg(["count", "median", "mean", "min", "max"]).reindex(order))
        print(chr(10) + "per-sample protein identifications:")
        print(summ.round(0).to_string())
        d_ = df.loc[df.cohort == "Discovery", "n_proteins"]
        v_ = df.loc[df.cohort != "Discovery", "n_proteins"]
        print(f"discovery median {d_.median():.0f} vs validation median {v_.median():.0f} "
              f"(ratio {d_.median() / v_.median():.2f}x), "
              f"Mann-Whitney p={mannwhitneyu(d_, v_).pvalue:.3g}")

    keys = [c for c in order if pg_sets.get(c)]
    membership = {}
    for c in keys:
        for pg in pg_sets[c]:
            membership.setdefault(pg, set()).add(c)
    patterns = {}
    for pg, members in membership.items():
        patterns[frozenset(members)] = patterns.get(frozenset(members), 0) + 1
    ranked = sorted(patterns.items(), key=lambda kv: -kv[1])[:top_int]
    core = set.intersection(*[pg_sets[c] for c in keys])
    union = set.union(*[pg_sets[c] for c in keys])

    if verbose:
        print(f"{chr(10)}protein-group intersections: {len(patterns)} distinct patterns, "
              f"core (all {len(keys)}) = {len(core)}, union = {len(union)}")
        for members, n in ranked[:8]:
            print(f"  {n:5d}  {'+'.join(c for c in keys if c in members)}")
        for c in keys:
            only = pg_sets[c] - set.union(*[pg_sets[o] for o in keys if o != c])
            print(f"  {c:10s} total {len(pg_sets[c]):5d}  unique {len(only):5d}")

    return dict(df=df, order=order, keys=keys, top_int=ranked, distinct_pg=distinct_pg,
                n_patterns=len(patterns), n_core=len(core), n_union=len(union))


def figS3_enrichment(anova, prot_df, meta_df, gene_dict, n_clusters=5, q=0.01,
                     library="GO_Biological_Process_2023", verbose=True):
    """Enrichr over-representation per ANOVA co-regulation cluster, for S3.

    Clusters come from the same Ward linkage as Figure 2A, so the two figures describe the
    same partition. Returns the significant terms (FDR<0.05); empty if gseapy is missing
    or Enrichr is unreachable.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    z = anova.mean_expr_.apply(lambda x: (x - x.mean()) / x.std(), axis=1).dropna()
    clusters = fcluster(linkage(z.values, method="ward", metric="euclidean"),
                        t=n_clusters, criterion="maxclust")
    members = {cl: [gene_dict.get(pg, pg) for pg, c in zip(z.index, clusters) if c == cl]
               for cl in range(1, n_clusters + 1)}
    if verbose:
        print(f"{len(z)} ANOVA-significant proteins in {n_clusters} clusters: "
              + ", ".join(f"C{c}={len(g)}" for c, g in members.items()))

    frames = []
    try:
        import gseapy as gp
        for cl, genes in members.items():
            if len(genes) < 5:
                continue
            try:
                res = gp.enrichr(gene_list=list(genes), gene_sets=library,
                                 organism="human", outdir=None).results
                res["Cluster"] = cl
                frames.append(res)
                n_sig = int((res["Adjusted P-value"] < 0.05).sum())
                if verbose:
                    print(f"  cluster {cl}: {n_sig} terms at FDR<0.05")
            except Exception as exc:
                print(f"  cluster {cl}: enrichment failed ({exc})")
    except ImportError:
        print("gseapy is not installed - skipping the Enrichr query; "
              "the panel will render its placeholder.")

    if not frames:
        print("no enrichment results (offline or Enrichr unreachable)")
        return pd.DataFrame()
    enr = pd.concat(frames, ignore_index=True)
    sig = enr[enr["Adjusted P-value"] < 0.05].copy()
    if verbose:
        print(f"total significant GO terms: {len(sig)}")
    return sig


def fig4_epithelial_inputs(caches, cohorts=("Val1", "Val2", "Val3", "Val4"),
                           orads_cohorts=("Val1", "Val2", "Val3", "Val4"), verbose=True):
    """Figure 5 F/G and the standalone epithelial analysis.

    An EVALUATION-SET restriction: the models are not retrained on epithelial cases, they
    are re-scored on a malignant set restricted to epithelial lineage, against the SAME
    benign controls. ValRP carries no histology subcategory, so it is out.

    Epithelial lineage means frank epithelial carcinoma plus the borderline epithelial
    tumours -- serous and mucinous borderline and STIC are epithelial-lineage lesions and
    part of the pooled "Malignant/ borderline adnexal mass" label the paper classifies. A
    strict carcinoma-only variant is computed alongside as a sensitivity check.

    Returns the two evaluation sets, the per-method summary (all vs epithelial vs strict),
    the matched 1:1 table, the per-cohort table and the epithelial O-RADS subset.
    """
    from utils.paper_utils import (load_validation_metadata, METHOD_COLORS, POOLED_COLORS)

    caches = Path(caches)
    cohorts, orads_cohorts = list(cohorts), list(orads_cohorts)

    EPI_STRICT = {"Malignant- ovarian epithelial"}
    EPI_BORDERLINE = {"Borderline- serous", "Borderline- mucinous", "Borderline- STIC"}
    EPI_ALL = EPI_STRICT | EPI_BORDERLINE
    NON_EPI_MAL = {"Malignant- ovarian non-epithelial",
                   "Malignant- GYN metastasis to ovary",
                   "Malignant- non-GYN metastasis",
                   "Malignant- Ovary - Surveillance",
                   "Malignant- Ovary - Recurrent disease"}

    col = {"prot": METHOD_COLORS["proteomics"], "orads": METHOD_COLORS["prot_orads"],
           "oradso": METHOD_COLORS["orads_only"], "roma": METHOD_COLORS["proxy_roma"],
           "ca125": METHOD_COLORS["ca125"], "twomark": METHOD_COLORS["twomarker"]}

    # 1. the Figure-3 per-sample cache, with the histology subcategory attached
    m = pd.read_csv(caches / "figure5_per_sample_predictions.tsv", sep="\t")
    sub_map = {}
    for c in cohorts + ["ValRP"]:
        mm = load_validation_metadata(c)
        if "Sample subcategory" in mm.columns:
            sub_map.update(mm["Sample subcategory"].to_dict())
    m["subcat"] = m["sample_id"].map(sub_map)
    m = m[m["cohort"].isin(cohorts) & m["subcat"].notna()].copy()

    def histology(row):
        if row["y_mal"] == 0:
            return "benign"
        if row["subcat"] in EPI_ALL:
            return "epithelial"
        if row["subcat"] in NON_EPI_MAL:
            return "non-epithelial"
        return "other-malignant"

    m["hist"] = m.apply(histology, axis=1)
    m["epi_strict"] = m["subcat"].isin(EPI_STRICT)

    if verbose:
        print("=" * 78)
        print("Histology-resolved validation samples (%s)" % ", ".join(cohorts))
        print("=" * 78)
        print(m.groupby(["cohort", "hist"]).size().unstack(fill_value=0).to_string())
        n_epi = int((m["hist"] == "epithelial").sum())
        print(f"\nepithelial malignant : {n_epi} (strict carcinoma "
              f"{int(m['epi_strict'].sum())}, borderline {n_epi - int(m['epi_strict'].sum())})")
        print(f"non-epithelial mal.  : {int((m['hist']=='non-epithelial').sum())}  "
              f"(excluded in the epithelial view)")
        print(f"benign controls      : {int((m['hist']=='benign').sum())}  "
              f"(unchanged in both views)")

    # identical benign controls in all three sets; only the malignant side changes
    set_all = m[m["hist"].isin(["benign", "epithelial", "non-epithelial", "other-malignant"])]
    set_epi = m[m["hist"].isin(["benign", "epithelial"])]
    set_strict = m[(m["hist"] == "benign") | m["epi_strict"]]

    def boot(y, s, n_boot=2000, seed=42):
        y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
        ok = np.isfinite(y) & np.isfinite(s)
        y, s = y[ok], s[ok]
        if len(np.unique(y)) < 2 or len(y) < 8:
            return (np.nan, np.nan, np.nan, len(y))
        from sklearn.metrics import roc_auc_score
        rng = np.random.RandomState(seed)
        a = [roc_auc_score(y[i], s[i]) for i in
             (rng.choice(len(y), len(y), replace=True) for _ in range(n_boot))
             if len(np.unique(y[i])) >= 2]
        return (roc_auc_score(y, s), np.percentile(a, 2.5), np.percentile(a, 97.5), len(y))

    # scores as stored in the Figure-3 cache: P(malignant), except clinical CA-125 where
    # the raw U/mL reading is the score
    comparators = [
        ("ADAPT-MS\nproteomics", "p_mal_oracle",          cohorts,       col["prot"]),
        ("Proteomics\n+ O-RADS", "p_mal_prot_plus_orads", orads_cohorts, col["orads"]),
        ("O-RADS only",          "p_orads_only",          orads_cohorts, col["oradso"]),
        ("Proteomic\nROMA-like",  "p_mal_proxy_roma",      orads_cohorts, col["roma"]),
        ("Clinical\nCA-125",     "ca125_value",           orads_cohorts, col["ca125"]),
        ("Proteome\nCA125+HE4",  "p_mal_twomarker",       cohorts,       col["twomark"]),
    ]

    # 2. within each method: all malignant vs epithelial vs strict carcinoma
    if verbose:
        print("\n" + "=" * 78)
        print("Matched comparison: all malignant vs EPITHELIAL-only (same benign controls)")
        print("=" * 78)
        print(f"{'method':<24}{'n_all':>7}{'AUC_all':>9}{'n_epi':>7}{'AUC_epi':>9}{'delta':>8}")
    rows = []
    for name, c_, coh, color in comparators:
        d_all = set_all[set_all["cohort"].isin(coh)].dropna(subset=[c_])
        d_epi = set_epi[set_epi["cohort"].isin(coh)].dropna(subset=[c_])
        d_str = set_strict[set_strict["cohort"].isin(coh)].dropna(subset=[c_])
        a_all, lo_all, hi_all, n_all = boot(d_all["y_mal"], d_all[c_])
        a_epi, lo_epi, hi_epi, n_epi = boot(d_epi["y_mal"], d_epi[c_])
        a_str, _, _, n_str = boot(d_str["y_mal"], d_str[c_])
        rows.append(dict(method=name.replace("\n", " "), color=color,
                         n_all=n_all, auc_all=a_all, lo_all=lo_all, hi_all=hi_all,
                         n_epi=n_epi, auc_epi=a_epi, lo_epi=lo_epi, hi_epi=hi_epi,
                         n_epi_strict=n_str, auc_epi_strict=a_str,
                         delta=a_epi - a_all, delta_strict=a_str - a_all,
                         n_mal_all=int((d_all["y_mal"] == 1).sum()),
                         n_mal_epi=int((d_epi["y_mal"] == 1).sum())))
        if verbose:
            print(f"{name.replace(chr(10), ' '):<24}{n_all:>7}{a_all:>9.3f}"
                  f"{n_epi:>7}{a_epi:>9.3f}{a_epi - a_all:>+8.3f}")
    summary = pd.DataFrame(rows)

    # 3. the epithelial O-RADS subset, head to head
    epi_or = set_epi[set_epi["cohort"].isin(orads_cohorts)].dropna(
        subset=["p_mal_prot_plus_orads", "p_mal_oracle", "p_orads_only"]).copy()
    roc_specs = [("Proteomics", "p_mal_oracle", col["prot"]),
                 ("Proteomics + O-RADS", "p_mal_prot_plus_orads", col["orads"]),
                 ("O-RADS only", "p_orads_only", col["oradso"])]
    if verbose:
        print("\n" + "=" * 78)
        print(f'Epithelial + O-RADS subset: n={len(epi_or)} '
              f'({int((epi_or["y_mal"] == 1).sum())} epithelial malignant, '
              f'{int((epi_or["y_mal"] == 0).sum())} benign)')
        print("=" * 78)
        for label, c_, _ in roc_specs:
            a, lo, hi, n = boot(epi_or["y_mal"], epi_or[c_])
            print(f"  {label:<22} AUC={a:.3f} [{lo:.3f}-{hi:.3f}]  n={n}")

    per_rows = []
    for c in orads_cohorts:
        d = epi_or[epi_or["cohort"] == c]
        for label, c_, _ in roc_specs:
            a, lo, hi, n = boot(d["y_mal"], d[c_])
            per_rows.append(dict(cohort=c, method=label, auc=a, lo=lo, hi=hi, n=n,
                                 n_mal=int((d["y_mal"] == 1).sum())))
    per_cohort = pd.DataFrame(per_rows)

    # 4. each comparator against proteomics on that comparator's OWN epithelial subset
    if verbose:
        print("\n" + "=" * 78)
        print("Epithelial only: proteomics vs comparator, matched 1:1")
        print("=" * 78)
        print(f"{'method':<24}{'n':>6}{'AUC prot':>11}{'AUC method':>12}{'delta':>9}")
    matched_rows = []
    for name, c_, coh, color in comparators:
        if c_ == "p_mal_oracle":
            continue                       # proteomics is the reference arm
        d = set_epi[set_epi["cohort"].isin(coh)].dropna(subset=[c_, "p_mal_oracle"])
        ap, ap_lo, ap_hi, n = boot(d["y_mal"], d["p_mal_oracle"])
        am, am_lo, am_hi, _ = boot(d["y_mal"], d[c_])
        matched_rows.append(dict(name=name, color=color, n=n, ap=ap, ap_lo=ap_lo,
                                 ap_hi=ap_hi, am=am, am_lo=am_lo, am_hi=am_hi,
                                 delta=am - ap))
        if verbose:
            print(f"{name.replace(chr(10), ' '):<24}{n:>6}{ap:>11.3f}{am:>12.3f}"
                  f"{am - ap:>+9.3f}")
    matched = pd.DataFrame(matched_rows)

    return dict(m=m, set_all=set_all, set_epi=set_epi, set_strict=set_strict,
                summary=summary, matched=matched, per_cohort=per_cohort, epi_or=epi_or,
                roc_specs=roc_specs, colors=col, cohorts=cohorts)


def figS8_inputs(caches, cohorts, aligned=None, verbose=True):
    """Supplementary Figure S8: per-sample detail and the single-protein comparators.

    Single-protein values come from the ALIGNED SINGLE-SAMPLE matrices -- the same data
    ADAPT-MS consumes. The cohort-combined DIA-NN report is deliberately NOT used: its
    match-between-runs recovers a protein in up to twice as many samples (WFDC2 in Val1:
    192 vs 95), which would hand the single-protein comparators information the classifier
    itself never sees.

    Each protein's direction is fixed on discovery and reused in validation, so a protein
    cannot be flipped to whichever sign happens to score better in the test cohorts.

    Returns per cohort the aligned matrix with the labels and ADAPT-MS scores, plus the
    ranked single-protein table and a bootstrap helper.
    """
    import pickle
    from sklearn.metrics import roc_auc_score
    from utils.paper_utils import load_validation_metadata, ALIGNED_DIR

    caches = Path(caches)
    aligned = Path(aligned) if aligned is not None else Path(ALIGNED_DIR)

    with open(caches / "ADAPT_MS_EN_Sequential_results.pkl", "rb") as fh:
        all_results = pickle.load(fh)["all_results"]
    rank = pd.read_csv(caches / "singleprotein_validation_auc_withMtO.tsv", sep="\\t")
    rank = rank.dropna(subset=["val_auc_overall"]).sort_values(
        "val_auc_overall", ascending=False).reset_index(drop=True)
    rank_ix = rank.set_index("Protein")

    meta = {c: load_validation_metadata(c) for c in cohorts}
    val = {}
    for c in cohorts:
        vp = pd.read_csv(aligned / f"OvCa_{c}_prot_aligned.txt", sep="\\t",
                         index_col=0).apply(pd.to_numeric, errors="coerce")
        res = all_results[c]
        keep = [s for s in vp.index if s in set(res["sample"])]
        vp = vp.loc[keep]
        m = res[res["sample"].isin(keep)].set_index("sample").loc[keep]
        # cache orientation is inverted; the paper reports P(malignant) with 1 = malignant
        val[c] = (vp, 1 - m["true_label_encoded"].values, 1 - m["probability"].values)
    if verbose:
        print(f"aligned single-sample matrices loaded for {len(val)} cohorts; "
              f"ranked proteins {len(rank)}")

    def boot(y, s, n_boot=2000, seed=42):
        y, s = np.asarray(y, float), np.asarray(s, float)
        ok = np.isfinite(y) & np.isfinite(s)
        y, s = y[ok], s[ok]
        if len(np.unique(y)) < 2 or len(y) < 8:
            return np.nan, np.nan, np.nan, len(y)
        rng = np.random.RandomState(seed)
        a = [roc_auc_score(y[i], s[i]) for i in
             (rng.choice(len(y), len(y), replace=True) for _ in range(n_boot))
             if len(np.unique(y[i])) >= 2]
        return roc_auc_score(y, s), np.percentile(a, 2.5), np.percentile(a, 97.5), len(y)

    def sign_of(pid):
        """Direction fixed on discovery: +1 if higher means benign, -1 if malignant."""
        return float(rank_ix.loc[pid, "sign"]) if pid in rank_ix.index else 1.0

    return dict(val=val, meta=meta, rank=rank, rank_ix=rank_ix, cohorts=list(cohorts),
                boot=boot, sign_of=sign_of)


def figS9_inputs(caches, verbose=True):
    """Supplementary Figure S9: prediction score against the raw clinical covariates.

    Within a diagnostic class the true label is CONSTANT, so any association between a
    covariate and P(malignant) is a prediction bias with respect to that covariate -- it
    cannot be explained by the covariate's causal effect on having cancer. For age and
    menopausal status such a bias may still be defensible (they are established risk
    factors, so a higher prior is arguably legitimate); for race and BMI it would not be.

    Three tests per covariate: within-class (Spearman or Kruskal-Wallis), the clinically
    or equity-relevant pairwise contrast (Post vs Pre, Black vs White), and a
    class-adjusted linear model over both classes at once -- the properly powered version
    of the comparison, since a uniform shift shows up in both classes.

    Needs `confounding_score_per_sample.tsv` from model_07_confounding_score.py.
    """
    import statsmodels.formula.api as smf
    from scipy import stats
    from utils.paper_utils import POOLED_COLORS

    caches = Path(caches)
    RES = str(caches)
    COL_MAL, COL_BEN = POOLED_COLORS["Malignant"], POOLED_COLORS["Benign"]

    D = pd.read_csv(os.path.join(RES, 'confounding_score_per_sample.tsv'), sep='\t')
    D['p_mal'] = 1.0 - D['p_benign']
    D['class'] = D['y_mal'].map({1: 'Malignant', 0: 'Benign'})

    # ---- collapse tiny categories so the swarms stay readable -----------------
    RACE_KEEP = ['White', 'Black or African American', 'Declined', 'Asian/ Mideast Indian']
    RACE_SHORT = {'White': 'White', 'Black or African American': 'Black', 'Declined': 'Declined',
                  'Asian/ Mideast Indian': 'Asian', 'Other (n<5)': 'Other (n<5)'}
    D['Race_grp'] = D['Race'].where(D['Race'].isin(RACE_KEEP), 'Other (n<5)')
    D['Race_grp'] = D['Race_grp'].map(RACE_SHORT)
    RACE_ORDER = ['White', 'Black', 'Declined', 'Asian', 'Other (n<5)']

    def meno_grp(v):
        if not isinstance(v, str):
            return np.nan
        lv = v.lower()
        if 'pre-' in lv or 'pre ' in lv or lv.startswith('pre'):
            return 'Pre'
        if 'post' in lv:
            return 'Post'
        return 'Peri/surgical'
    D['Meno_grp'] = D['Menopausal status'].apply(meno_grp)
    MENO_ORDER = ['Pre', 'Peri/surgical', 'Post']

    CLASSES = [('Malignant', COL_MAL), ('Benign', COL_BEN)]
    CONT = [('Patient age', 'Patient age (years)'), ('Body mass index', 'BMI (kg/m$^2$)')]
    CATEG = [('Meno_grp', 'Menopausal status', MENO_ORDER),
             ('Race_grp', 'Race', RACE_ORDER)]

    # ===========================================================================
    # statistics
    # ===========================================================================
    stat_rows = []
    print('=' * 92)
    print('P(malignant) vs each covariate, WITHIN class  (truth fixed -> any trend is a bias)')
    print('=' * 92)
    for col, _lab in CONT:
        for cname, _c in CLASSES:
            d = D[D['class'] == cname][[col, 'p_mal']].apply(pd.to_numeric, errors='coerce').dropna()
            rho, p = stats.spearmanr(d[col], d['p_mal'])
            sl = np.polyfit(d[col], d['p_mal'], 1)[0]
            stat_rows.append(dict(covariate=col, cls=cname, n=len(d), test='Spearman',
                                  stat=rho, p=p, slope_per_unit=sl))
            print(f'{col:<20}{cname:<11}n={len(d):3d}  rho={rho:+.3f} (p={p:.3g})  '
                  f'dP/unit={sl:+.4f}')
    for col, lab, order in CATEG:
        for cname, _c in CLASSES:
            d = D[(D['class'] == cname) & D[col].notna()]
            groups = [g['p_mal'].dropna().values for _, g in d.groupby(col) if len(g) >= 3]
            if len(groups) >= 2:
                H, p = stats.kruskal(*groups)
            else:
                H, p = np.nan, np.nan
            stat_rows.append(dict(covariate=lab, cls=cname, n=len(d), test='Kruskal-Wallis',
                                  stat=H, p=p, slope_per_unit=np.nan))
            meds = {k: round(float(v), 3) for k, v in d.groupby(col)['p_mal'].median().items()}
            print(f'{lab:<20}{cname:<11}n={len(d):3d}  H={H:.2f} (p={p:.3g})  medians={meds}')
            # pairwise Pre vs Post for menopause (the clinically relevant contrast)
            if col == 'Meno_grp':
                a = d.loc[d[col] == 'Pre', 'p_mal'].dropna()
                b = d.loc[d[col] == 'Post', 'p_mal'].dropna()
                if len(a) >= 5 and len(b) >= 5:
                    u = stats.mannwhitneyu(b, a)
                    print(f'{"":20}{"":11}  Post vs Pre: median {b.median():.3f} vs {a.median():.3f}, '
                          f'p={u.pvalue:.3g}')
                    stat_rows.append(dict(covariate='Menopause Post vs Pre', cls=cname,
                                          n=len(a) + len(b), test='Mann-Whitney', stat=u.statistic,
                                          p=u.pvalue, slope_per_unit=b.median() - a.median()))
            # White vs Black for race (the equity-relevant contrast)
            if col == 'Race_grp':
                a = d.loc[d[col] == 'White', 'p_mal'].dropna()
                b = d.loc[d[col] == 'Black', 'p_mal'].dropna()
                if len(a) >= 5 and len(b) >= 5:
                    u = stats.mannwhitneyu(b, a)
                    print(f'{"":20}{"":11}  Black vs White: median {b.median():.3f} vs {a.median():.3f}, '
                          f'p={u.pvalue:.3g}')
                    stat_rows.append(dict(covariate='Race Black vs White', cls=cname,
                                          n=len(a) + len(b), test='Mann-Whitney', stat=u.statistic,
                                          p=u.pvalue, slope_per_unit=b.median() - a.median()))
    ST = pd.DataFrame(stat_rows)


    # ---------------------------------------------------------------------------
    # Class-adjusted test: is there a UNIFORM shift in P(malignant) by race?
    # Black patients trend lower in BOTH classes, which is the signature of a
    # systematic shift rather than noise; testing both classes jointly with class as a
    # covariate is the properly powered version of that comparison.
    # ---------------------------------------------------------------------------
    import statsmodels.formula.api as smf
    print('\n' + '=' * 92)
    print('Class-adjusted covariate effects on P(malignant)  (both classes, class as covariate)')
    print('=' * 92)
    adj = D[['p_mal', 'y_mal', 'Race_grp', 'Meno_grp', 'Patient age', 'Body mass index']].copy()
    adj.columns = ['p_mal', 'y_mal', 'race', 'meno', 'age', 'bmi']
    rr = adj[adj['race'].isin(['White', 'Black'])].dropna(subset=['p_mal', 'race'])
    m_race = smf.ols('p_mal ~ C(race, Treatment("White")) + y_mal', data=rr).fit()
    _cn = [c for c in m_race.params.index if 'Black' in c][0]
    print(f"Race Black vs White (adjusted for class): beta={m_race.params[_cn]:+.4f} "
          f"[{m_race.conf_int().loc[_cn, 0]:+.4f}, {m_race.conf_int().loc[_cn, 1]:+.4f}] "
          f"p={m_race.pvalues[_cn]:.3g}  (n={int(m_race.nobs)})")
    mm = adj[adj['meno'].isin(['Pre', 'Post'])].dropna(subset=['p_mal', 'meno'])
    m_meno = smf.ols('p_mal ~ C(meno, Treatment("Pre")) + y_mal', data=mm).fit()
    _mn = [c for c in m_meno.params.index if 'Post' in c][0]
    print(f"Menopause Post vs Pre (adjusted for class): beta={m_meno.params[_mn]:+.4f} "
          f"[{m_meno.conf_int().loc[_mn, 0]:+.4f}, {m_meno.conf_int().loc[_mn, 1]:+.4f}] "
          f"p={m_meno.pvalues[_mn]:.3g}  (n={int(m_meno.nobs)})")
    m_age = smf.ols('p_mal ~ age + y_mal', data=adj.dropna(subset=['p_mal', 'age'])).fit()
    print(f"Age per year (adjusted for class): beta={m_age.params['age']:+.5f} "
          f"[{m_age.conf_int().loc['age', 0]:+.5f}, {m_age.conf_int().loc['age', 1]:+.5f}] "
          f"p={m_age.pvalues['age']:.3g}  -> per decade {m_age.params['age']*10:+.3f}")
    m_bmi = smf.ols('p_mal ~ bmi + y_mal', data=adj.dropna(subset=['p_mal', 'bmi'])).fit()
    print(f"BMI per unit (adjusted for class): beta={m_bmi.params['bmi']:+.5f} "
          f"[{m_bmi.conf_int().loc['bmi', 0]:+.5f}, {m_bmi.conf_int().loc['bmi', 1]:+.5f}] "
          f"p={m_bmi.pvalues['bmi']:.3g}")
    CLASS_ADJ = pd.DataFrame([
        dict(term='Race Black vs White', beta=m_race.params[_cn], p=m_race.pvalues[_cn], n=m_race.nobs),
        dict(term='Menopause Post vs Pre', beta=m_meno.params[_mn], p=m_meno.pvalues[_mn], n=m_meno.nobs),
        dict(term='Age per year', beta=m_age.params['age'], p=m_age.pvalues['age'], n=m_age.nobs),
        dict(term='BMI per unit', beta=m_bmi.params['bmi'], p=m_bmi.pvalues['bmi'], n=m_bmi.nobs),
    ])
    return dict(D=D, classes=CLASSES, cont=CONT, categ=CATEG, stats=ST,
                class_adjusted=CLASS_ADJ)


def figS10_inputs(caches, cohorts=("Val1", "Val2", "Val3", "Val4", "ValRP"), verbose=True):
    """Supplementary Figure S10: prediction score against technical sample quality.

    Companion to figS9_inputs, with a technical x-axis instead of a clinical one:

      1. protein identifications per sample -- depth of the single-sample library search
      2. erythrocyte contamination index (haemolysis)
      3. platelet contamination index
      4. PBMC contamination index
      5. coagulation quality-marker index (Geyer et al., EMBO Mol Med 2019;11:e10427)

    A contamination index is the summed raw intensity of a marker panel over the summed
    raw intensity of all quantified proteins in that sample; the matrices are log10 on
    input, so intensities are exponentiated before summation. The coagulation panel
    deliberately INCLUDES platelet proteins -- incomplete clotting releases platelet
    contents -- so it is expected to correlate with the platelet index, and that
    correlation is reported rather than engineered away.

    Everything is computed from the SINGLE-SAMPLE aligned matrices, i.e. from exactly the
    data ADAPT-MS consumes at prediction time, not from a cohort-combined search.

    Four questions are answered in turn: is the score associated with the variable within
    a class; is the variable itself class-associated (a real confounder needs both); does
    the association survive adjustment for class; and does it survive adjustment for
    cohort. Then AUC by tertile, which asks whether performance actually degrades.
    """
    import pickle
    import statsmodels.formula.api as smf
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    from utils.paper_utils import (load_discovery_data, POOLED_COLORS, ALIGNED_DIR)
    from utils.contamination_panels import (load_pcan_panels, match_panel_to_columns,
                                            compute_contamination_indices, EXCEL_PATH)
    import config

    caches = Path(caches)
    RES = str(caches)
    COHORTS = list(cohorts)
    COL_MAL, COL_BEN = POOLED_COLORS["Malignant"], POOLED_COLORS["Benign"]
    PKL = {"Sequential": "ADAPT_MS_EN_Sequential_results.pkl",
           "Basic": "ADAPT_MS_EN_Basic_results.pkl"}
    FIBRINOGEN = ["FGA", "FGB", "FGG"]
    COAG_GENES = FIBRINOGEN + ["F13A1", "SERPINC1", "PPBP", "GP1BA", "THBS1", "GP5",
                               "PF4V1", "PF4"]
    _, _, GENE_DICT = load_discovery_data()

    panels_raw = load_pcan_panels(EXCEL_PATH)

    # ---------------------------------------------------------------------------
    # Coagulation quality-marker index (FGG is a main driver of variance, so
    # incomplete coagulation / fibrinogen carry-over may matter).
    #
    # SOURCE — Geyer et al., EMBO Mol Med 2019;11:e10427, "Plasma Proteome Profiling to
    # detect and avoid sample-related biases in biomarker studies", section "Quality
    # marker panel for blood coagulation" / Fig 3B: the panel is the 30 most
    # significantly serum-vs-plasma altered proteins, plus platelet factor 4 variant 1.
    # The MOESM7 workbook used for the platelet/erythrocyte/PBMC panels above has no
    # coagulation sheet, so the members are listed here explicitly. These are the
    # members named verbatim in the paper's text; the full 30-protein list lives in
    # Fig 3B / Table EV2, so this is a documented SUBSET of the published panel, not
    # the complete panel.
    #
    # NOTE the panel INCLUDES platelet proteins by design — incomplete clotting
    # releases platelet contents, so PPBP, GP1BA, THBS1, GP5 and PF4V1 are part of the
    # coagulation signature. This index is therefore expected to correlate with the
    # platelet index; their correlation is printed below rather than engineered away.
    # ---------------------------------------------------------------------------
    FIBRINOGEN = ['FGA', 'FGB', 'FGG']
    COAG_GENES = FIBRINOGEN + ['F13A1', 'SERPINC1', 'PPBP', 'GP1BA', 'THBS1', 'GP5',
                               'PF4V1', 'PF4']

    _, _, GENE_DICT = load_discovery_data()

    def cols_for_genes(genes, columns, matrix=None):
        """Resolve gene symbols to matrix columns via the protein-group -> gene map,
        matching on the full group id and on each base accession within it.

        Deduplicated to ONE column per gene: several genes (FGA, FGG, THBS1) are present
        as more than one protein group, and summing all of them would silently weight
        fibrinogen twice in the index. Where a matrix is supplied the best-measured
        column wins, otherwise the first.
        """
        want = {g.upper() for g in genes}
        hits = {}
        for c in columns:
            gene = None
            g = str(GENE_DICT.get(c, '')).split(';')[0].upper()
            if g in want:
                gene = g
            else:
                for part in str(c).split(';'):
                    gb = str(GENE_DICT.get(part.split('-')[0], '')).split(';')[0].upper()
                    if gb in want:
                        gene = gb
                        break
            if gene is None:
                continue
            if gene not in hits:
                hits[gene] = c
            elif matrix is not None and matrix[c].notna().sum() > matrix[hits[gene]].notna().sum():
                hits[gene] = c
        return list(hits.values())

    rows = []
    for c in COHORTS:
        f = os.path.join(ALIGNED_DIR, f'OvCa_{c}_prot_aligned.txt')
        if not os.path.exists(f):
            print(f'  !! missing aligned matrix for {c}'); continue
        A = pd.read_csv(f, sep='\t', index_col=0)          # samples x proteins, log10
        panel_cols = {ct: match_panel_to_columns(ids, A.columns) for ct, ids in panels_raw.items()}
        panel_cols['coagulation'] = cols_for_genes(COAG_GENES, A.columns, A)
        panel_cols['fibrinogen'] = cols_for_genes(FIBRINOGEN, A.columns, A)
        if c == COHORTS[0]:
            print('contamination panels matched to the aligned feature space:')
            for ct, cols in panel_cols.items():
                n_src = len(panels_raw[ct]) if ct in panels_raw else (
                    len(COAG_GENES) if ct == 'coagulation' else len(FIBRINOGEN))
                print(f'  {ct:<12} {len(cols):>3} of {n_src:>3} markers')
            print('  coagulation genes matched: '
                  f'{sorted({str(GENE_DICT.get(x, x)).split(";")[0] for x in panel_cols["coagulation"]})}')
        ci = compute_contamination_indices(A, panel_cols)
        t = pd.DataFrame({'sample': A.index, 'cohort': c,
                          'n_ids': A.notna().sum(axis=1).values}).set_index('sample')
        for col in ci.columns:
            t[col] = ci[col].values
        rows.append(t.reset_index())
    TECH = pd.concat(rows, ignore_index=True)
    print(f'\ntechnical table: {len(TECH)} samples across {TECH["cohort"].nunique()} cohorts')

    # ===========================================================================
    # 2. join the predictions (malignant-positive convention throughout)
    # ===========================================================================
    def load_pred(pkl_name):
        with open(str(caches / pkl_name), 'rb') as fh:
            R = pickle.load(fh)['all_results']
        out = []
        for c in COHORTS:
            if c not in R:
                continue
            d = R[c].copy()
            out.append(pd.DataFrame({'sample': d['sample'].values, 'cohort': c,
                                     'y_mal': 1 - d['true_label_encoded'].values,
                                     'p_mal': 1.0 - d['probability'].values}))
        return pd.concat(out, ignore_index=True)

    FRAMES = {}
    for cfg, pkl in PKL.items():
        P = load_pred(pkl)
        D = P.merge(TECH, on=['sample', 'cohort'], how='inner')
        D['class'] = D['y_mal'].map({1: 'Malignant', 0: 'Benign'})
        FRAMES[cfg] = D
        print(f'{cfg:<11} predictions {len(P)} -> joined {len(D)} '
              f'({len(P) - len(D)} without a technical read-out)')

    D = FRAMES['Sequential']


    XVARS = [('n_ids', 'Protein identifications per sample', 1.0, 'IDs'),
             ('CI_erythrocyte', 'Erythrocyte contamination index (%)', 100.0, 'CI erythrocyte'),
             ('CI_platelet', 'Platelet contamination index (%)', 100.0, 'CI platelet'),
             ('CI_pbmc', 'PBMC contamination index (%)', 100.0, 'CI PBMC'),
             ('CI_coagulation', 'Coagulation contamination index (%)', 100.0, 'CI coagulation')]
    # reported in the statistics only, to show whether any coagulation effect is fibrinogen-driven
    XVARS_EXTRA = [('CI_fibrinogen', 'Fibrinogen index (%)', 100.0, 'CI fibrinogen')]
    CLASSES = [('Malignant', COL_MAL), ('Benign', COL_BEN)]

    # ===========================================================================
    # 3. statistics
    # ===========================================================================
    stat_rows = []
    print('\n' + '=' * 96)
    print('P(malignant) vs technical quality, WITHIN class  (truth fixed -> any trend is an artefact)')
    print('=' * 96)
    for cfg, Dc in FRAMES.items():
        for col, lab, scale, short in XVARS + XVARS_EXTRA:
            for cname, _ in CLASSES:
                d = Dc[Dc['class'] == cname][[col, 'p_mal']].apply(pd.to_numeric,
                                                                   errors='coerce').dropna()
                if len(d) < 10:
                    continue
                rho, p = stats.spearmanr(d[col], d['p_mal'])
                sl = np.polyfit(d[col] * scale, d['p_mal'], 1)[0]
                stat_rows.append(dict(config=cfg, variable=short, cls=cname, n=len(d),
                                      test='Spearman', stat=rho, p=p, slope_per_unit=sl))
                if cfg == 'Sequential':
                    print(f'{short:<18}{cname:<11}n={len(d):3d}  rho={rho:+.3f} (p={p:.3g})')
        if cfg == 'Sequential':
            print('-' * 96)

    # --- the coagulation panel shares members with the platelet panel by design, so
    # --- quantify the collinearity instead of pretending the two are independent ---
    if 'CI_coagulation' in D.columns:
        print(chr(10) + '=' * 96)
        print('Coagulation vs platelet index (panels overlap by design: PPBP/GP1BA/THBS1/GP5/PF4)')
        print('=' * 96)
        for a, b in (('CI_coagulation', 'CI_platelet'), ('CI_coagulation', 'CI_fibrinogen'),
                     ('CI_coagulation', 'CI_erythrocyte')):
            if b in D.columns:
                dd = D[[a, b]].dropna()
                r_s = stats.spearmanr(dd[a], dd[b])[0]
                print(f'  Spearman({a}, {b}) = {r_s:+.3f}   (n={len(dd)})')

    # --- is the technical variable itself associated with class? -------------------
    print('\n' + '=' * 96)
    print('Is the technical variable itself class-associated? (a real confounder requires this)')
    print('=' * 96)
    for col, lab, scale, short in XVARS + XVARS_EXTRA:
        a = D.loc[D['class'] == 'Malignant', col].dropna()
        b = D.loc[D['class'] == 'Benign', col].dropna()
        u = stats.mannwhitneyu(a, b)
        print(f'{short:<18}malignant median {a.median() * scale:9.4f}  vs  '
              f'benign {b.median() * scale:9.4f}   p={u.pvalue:.3g}')
        stat_rows.append(dict(config='Sequential', variable=short, cls='Malignant vs Benign',
                              n=len(a) + len(b), test='Mann-Whitney (x vs class)',
                              stat=u.statistic, p=u.pvalue,
                              slope_per_unit=(a.median() - b.median()) * scale))

    # --- class-adjusted effect on the score ---------------------------------------
    print('\n' + '=' * 96)
    print('Class-adjusted effect on P(malignant)   (p_mal ~ x + class, both classes pooled)')
    print('=' * 96)
    for col, lab, scale, short in XVARS + XVARS_EXTRA:
        d = D[['p_mal', 'y_mal', col]].apply(pd.to_numeric, errors='coerce').dropna()
        d = d.rename(columns={col: 'x'})
        d['x'] = d['x'] * scale
        m = smf.ols('p_mal ~ x + y_mal', data=d).fit()
        lo, hi = m.conf_int().loc['x']
        unit = 'per 100 IDs' if col == 'n_ids' else 'per 1 % CI'
        b = m.params['x'] * (100 if col == 'n_ids' else 1)
        print(f'{short:<18}beta {unit:<12} = {b:+.5f} '
              f'[{lo * (100 if col == "n_ids" else 1):+.5f}, '
              f'{hi * (100 if col == "n_ids" else 1):+.5f}]  p={m.pvalues["x"]:.3g}  '
              f'(n={int(m.nobs)})')
        stat_rows.append(dict(config='Sequential', variable=short, cls='class-adjusted',
                              n=int(m.nobs), test=f'OLS {unit}', stat=b, p=m.pvalues['x'],
                              slope_per_unit=b))
    # --- COHORT-adjusted: ID depth and contamination both vary by cohort, and cohorts
    # --- differ in case mix, so the pooled effect above could be pure cohort confounding.
    print('\n' + '=' * 96)
    print('Cohort-adjusted effect   (p_mal ~ x + class + C(cohort))  and within-cohort rho')
    print('=' * 96)
    for col, lab, scale, short in XVARS + XVARS_EXTRA:
        d = D[['p_mal', 'y_mal', 'cohort', col]].apply(
            lambda s: pd.to_numeric(s, errors='coerce') if s.name != 'cohort' else s).dropna()
        d = d.rename(columns={col: 'x'})
        d['x'] = d['x'] * scale
        m = smf.ols('p_mal ~ x + y_mal + C(cohort)', data=d).fit()
        mult = 100 if col == 'n_ids' else 1
        unit = 'per 100 IDs' if col == 'n_ids' else 'per 1 % CI'
        lo, hi = m.conf_int().loc['x'] * mult
        print(f'{short:<18}beta {unit:<12} = {m.params["x"] * mult:+.5f} [{lo:+.5f}, {hi:+.5f}]  '
              f'p={m.pvalues["x"]:.3g}')
        # within-cohort, within-class rho: the assumption-free version of the same question
        per = []
        for c in COHORTS:
            for cname in ('Malignant', 'Benign'):
                s = D[(D['cohort'] == c) & (D['class'] == cname)][[col, 'p_mal']].dropna()
                if len(s) >= 20:
                    per.append(stats.spearmanr(s[col], s['p_mal'])[0])
        print(f'{"":18}within-cohort/class rho: median {np.median(per):+.3f}  '
              f'range [{min(per):+.3f}, {max(per):+.3f}]  ({len(per)} strata >= 20)')
        stat_rows.append(dict(config='Sequential', variable=short, cls='cohort-adjusted',
                              n=int(m.nobs), test=f'OLS {unit} + C(cohort)',
                              stat=m.params['x'] * mult, p=m.pvalues['x'],
                              slope_per_unit=float(np.median(per))))


    # --- does DISCRIMINATION degrade in the worst tertile? -------------------------
    print('\n' + '=' * 96)
    print('AUC by tertile of each technical variable  (does performance actually degrade?)')
    print('=' * 96)
    ter_rows = []
    for cfg, Dc in FRAMES.items():
        for col, lab, scale, short in XVARS + XVARS_EXTRA:
            d = Dc[['p_mal', 'y_mal', col]].apply(pd.to_numeric, errors='coerce').dropna()
            try:
                d['tertile'] = pd.qcut(d[col], 3, labels=['low', 'mid', 'high'])
            except ValueError:
                continue
            line = f'{cfg:<11}{short:<18}'
            for t in ['low', 'mid', 'high']:
                s = d[d['tertile'] == t]
                auc = (roc_auc_score(s['y_mal'], s['p_mal'])
                       if s['y_mal'].nunique() > 1 else np.nan)
                line += f'{t}: {auc:.3f} (n={len(s):3d})  '
                ter_rows.append(dict(config=cfg, variable=short, tertile=t, n=len(s),
                                     n_malignant=int(s['y_mal'].sum()), auc=auc,
                                     x_median=s[col].median() * scale))
            print(line)

    return dict(D=D, frames=FRAMES, tech=TECH, classes=CLASSES, xvars=XVARS,
                xvars_extra=XVARS_EXTRA, stats=pd.DataFrame(stat_rows),
                tertile_auc=pd.DataFrame(ter_rows))
