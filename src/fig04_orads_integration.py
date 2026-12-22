"""Figure 5 -- O-RADS and single-biomarker integration with ADAPT-MS, panel by panel.

  A  ROC on the O-RADS-available subset: proteomics / proteomics + O-RADS / O-RADS only
  B  per-sample P(malignant) shift, proteomics -> proteomics + O-RADS, at the 0.5 model
     threshold
  C  the clinical O-RADS referral rule (O-RADS 4-5 referred) -> proteomics + O-RADS, with
     the model threshold set to match the rule's sensitivity
  D  specificity of the O-RADS 4-5 rule, proteomics and proteomics + O-RADS at that
     sensitivity, bootstrap 95% CI, benign masses referred annotated
  E  matched 1:1 AUC bars, proteomics against each comparator on that comparator's own
     subset, pooled, bootstrap 95% CI, n annotated
  F  ROC on the epithelial + O-RADS subset
  G  per-method AUC change from restricting to epithelial malignancy

Every comparator is judged against ADAPT-MS on the SAME matched subset -- the samples where
that comparator is actually available -- so no method is credited for samples it could not
have scored. This figure pools rather than using a random-effects summary: it is one subset
analysis, not a cross-cohort comparison.

O-RADS assigns a risk category, not a diagnosis, so in C and D it enters as the clinical
referral rule rather than as a classifier cut at 0.5 (a logistic fit on the 1-5 score cut
at 0.5 falls between O-RADS 4 and 5 and would call only O-RADS 5 malignant). In the
combined model O-RADS is an ordinary feature on its 1-5 scale.

Panels F and G restrict the malignant cases to epithelial lineage without retraining
anything; ValRP has no histological subcategory and is excluded from them. The
feature-availability matrix and the histology composition belong to the supplementary
O-RADS clinical-utility figure, which draws the composition from the same
`nbutils.fig4_epithelial_inputs`.

Set OVCA_VARIANT to "noMtO" or "covfilt" for an alternative analysis. The epithelial panels
(F, G) are only produced for the paper analysis.

Each panel is drawn by the builder in `utils/panels.py` that the notebook calls, and is
saved on its own -- the figures in the paper were assembled from these panels.

Reads
  config.CACHES/ADAPT_MS_EN_Sequential_results.pkl, paper_orads_v2_{cohort}_predictions.tsv,
  proxy_roma_predictions.tsv; discovery + validation aligned tables

Writes
  config.PANELS/Figure5/{A..G}_*.{svg,pdf,png}
  config.CACHES/figure5_matched_summary.tsv, figure5_per_sample_predictions.tsv,
  figure5_epithelial_{summary,per_cohort}.tsv, figure4_orads_clinical_rule.tsv
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from utils.paper_utils import set_lancet_style, save_panel, CA125_COL
from utils import panels, nbutils
from utils.variant_utils import VARIANTS

warnings.filterwarnings('ignore')
set_lancet_style()

COHORTS = ['Val1', 'Val2', 'Val3', 'Val4', 'ValRP']

_VARIANT = os.environ.get('OVCA_VARIANT', '').strip()
SUFFIX = VARIANTS[_VARIANT]['suffix'] if _VARIANT in VARIANTS else ''
TAG = f'_{SUFFIX}' if SUFFIX else ''
FIG = f'Figure5_{SUFFIX}' if SUFFIX else 'Figure5'   # Figure 4 before 2026-12-22
if SUFFIX:
    print(f'ALTERNATIVE ANALYSIS: {VARIANTS[_VARIANT]["title"]}')

# ---------------------------------------------------------------------------
# 1. Inputs
# ---------------------------------------------------------------------------
# Assembles the proteomics-only run, the O-RADS-augmented run, proxy-ROMA and the three
# discovery-trained comparators, then the matched 1:1 comparisons. The notebooks call the
# same function, so figure and notebook cannot diverge.
f5 = nbutils.fig4_inputs(config.CACHES, config.ALIGNED_METADATA, COHORTS, CA125_COL,
                         suffix='noMtO' if SUFFIX == 'noMtO' else '')

# Two of those frames are persistent outputs, read back by the master results table and by
# the random-effects summary.
f5['summary'].to_csv(config.CACHES / f'figure5_matched_summary{TAG}.tsv',
                     sep='\t', index=False, float_format='%.4f')
f5['master'].to_csv(config.CACHES / f'figure5_per_sample_predictions{TAG}.tsv',
                    sep='\t', index=False)
print(f'\nwrote figure5_matched_summary{TAG}.tsv and '
      f'figure5_per_sample_predictions{TAG}.tsv')

# ---------------------------------------------------------------------------
# 2. Panels
# ---------------------------------------------------------------------------
print(f'\nwriting panels -> {config.rel(config.PANELS / FIG)}')

save_panel(panels.fig4_roc(f5['mm_o'], f5['colors']), FIG, 'A', 'roc_orads_subset')

# B: what O-RADS adds to proteomics, sample by sample, at the 0.5 model threshold.
save_panel(panels.fig4_shift(f5['mm_o'], 'p_mal_prot_only', 'p_mal_prot_plus_orads',
                             'Proteomics', 'Proteomics\n+ O-RADS', 'B',
                             'Adding O-RADS to proteomics'),
           FIG, 'B', 'shift_proteomics_to_combined')

# C and D: O-RADS as it is used clinically. The comparator is the rule "refer O-RADS 4-5",
# and each model is held to that rule's sensitivity, so the methods differ only in how
# many benign masses they send to surgery.
print('\nclinical O-RADS rule (C, D):')
clin = nbutils.fig4_clinical_inputs(f5['mm_o'])
save_panel(panels.fig4_clinical_shift(clin, 'C'), FIG, 'C', 'orads_rule_vs_combined')
save_panel(panels.fig4_matched_specificity(clin, f5['colors'], 'D'),
           FIG, 'D', 'specificity_at_orads_sensitivity')
clin['table'].to_csv(config.CACHES / f'figure4_orads_clinical_rule{TAG}.tsv', sep='\t',
                     index=False, float_format='%.4f')
print(f'wrote figure4_orads_clinical_rule{TAG}.tsv')

save_panel(panels.fig4_matched_bars(f5['bar_data'], f5['colors'], 'E'),
           FIG, 'E', 'matched_comparisons')

# F and G: an EVALUATION-SET restriction to epithelial malignancy. The models are not
# retrained, only re-scored on a malignant set restricted to epithelial lineage, against
# the same benign controls. Only for the paper analysis -- the variants have no
# histology-resolved cache.
if not SUFFIX:
    epi = nbutils.fig4_epithelial_inputs(config.CACHES)
    save_panel(panels.fig4_epi_roc(epi['epi_or'], epi['roc_specs'], 'F'),
               FIG, 'F', 'roc_epithelial_orads')
    save_panel(panels.fig4_epi_delta(epi['summary'], 'G'),
               FIG, 'G', 'auc_change_epithelial')

    # Provenance for the two panels above, plus a strict-carcinoma sensitivity column.
    epi['summary'].drop(columns='color').to_csv(
        config.CACHES / 'figure5_epithelial_summary.tsv', sep='\t', index=False,
        float_format='%.4f')
    epi['per_cohort'].to_csv(config.CACHES / 'figure5_epithelial_per_cohort.tsv',
                             sep='\t', index=False, float_format='%.4f')

    # Sensitivity check, NOT a manuscript number: excluding the borderline and STIC cases
    # as well drops a third of the positives (49 -> 39) while keeping all 159 benigns, so
    # the task gets easier rather than the model better. The manuscript reports the
    # epithelial-lineage figures (panel E) and argues against restricting the assay.
    print('\n' + '=' * 78)
    print('Sensitivity - strict epithelial carcinoma only (borderline/STIC excluded)')
    print('=' * 78)
    print(f"{'method':<24}{'n':>7}{'AUC':>9}{'delta vs all':>14}")
    for _, r in epi['summary'].iterrows():
        print(f"{r['method']:<24}{int(r['n_epi_strict']):>7}{r['auc_epi_strict']:>9.3f}"
              f"{r['delta_strict']:>+14.3f}")

print('\nFigure 5 panels complete.')
