# Numbers to update in the manuscript

All values come from the files in `results/` (run date 2026-11-27, seed 42).
"Old" = the submitted manuscript.

## Headline results

| Item | Old | New |
|---|---|---|
| Final classifier | Logistic Regression | **Linear SVM** (chosen by the inner loop on the training set) |
| Final k | 16 | **16** (same genes, same ANOVA F-scores) |
| Cross-validation Macro F1 (same CV used to pick k) | 0.9974 | keep only as "optimistic" |
| **Nested CV Macro F1** (5 outer folds) | not reported | **0.978 +/- 0.036** (95% CI across folds 0.934-1.000) |
| Nested CV accuracy | not reported | 0.984 +/- 0.024 |
| k chosen in each outer fold | not reported | 11, 17, 16, 13, 14 (16 in 1 of 5 folds) |
| Classifier chosen in each outer fold | not reported | SVM, SVM, LR, SVM, LR |
| Repeated CV (5x10) Macro F1 at k=16 | 0.9920 +/- 0.0087 (LR) | 0.9940 +/- 0.0073 (SVM) |
| **Held-out test accuracy** | 97.52% (157/161) | **98.14% (158/161)** |
| **Held-out test Macro F1** | 0.9619 | **0.9715** (bootstrap 95% CI 0.934-1.000) |
| Test errors | 4 (1 COAD->KIRC, 3 LUAD->COAD) | 3 (all LUAD->COAD) |
| Stability: genes with frequency >= 80% | 13 of 16 | 13 of 16 (unchanged) |
| Mean pairwise Jaccard | 0.778 +/- 0.090 | 0.778 +/- 0.090 (unchanged) |

Why the test number moved: the revised procedure picked a different classifier (SVM),
not a different gene set. The reviewer asked for the held-out value to be the main
figure; this is it. Do **not** choose between LR and SVM by looking at which has the
better test score.

## Comment 1 - effect of moving the zero-variance filter inside the pipeline

* 267 genes are constant over all 801 samples; **277** are constant in the 640 training
  samples (10 more).
* Mean CV Macro F1 for every k = 1..20 and for the full-feature model is **identical**
  (max difference 0.0), and the 16-gene set is identical. Expected: a constant gene has
  no class information and can never be among the top-ranked genes.
* Reproduction check: the old numbers are reproduced to within 5e-5 (rounding).

## Comment 3 - facts for the preprocessing paragraph (`results/data_audit.json`)

* 801 samples x 20,531 genes, **no missing values**, no negative values.
* Values are continuous, range 0 to 20.78, median 7.61, mean 6.44, 14.2% exact zeros.
  Most likely log-scale expression, but the file itself does not say; check the UCI /
  TCGA documentation before stating the transformation.
* No normalization beyond `StandardScaler` (inside the pipeline) was applied.
* Batch effects: not corrected (TCGA samples come from many centers) - state as a limitation.

## Comment 4 / Recommended 2 - 16-gene panel vs 13-gene stable core

| Panel | Repeated-CV Macro F1 | COAD F1 (repeated CV) | Test Macro F1 (secondary) |
|---|---|---|---|
| 13 genes with frequency >= 80% | 0.9694 +/- 0.0336 | 0.887 | 0.9715 |
| 16 genes | 0.9940 +/- 0.0073 | 0.987 | 0.9715 |

The three less-stable genes are CHRNA2 (76%), SLC22A2 (58%), AGXT2 (40%). Dropping them
costs about 2.5 Macro-F1 points in cross-validation (mostly COAD) but nothing on the test
set. The jump from k=15 to k=16 in the sweep is the same for all three classifiers.
The test column is secondary and was not used to choose anything.

## Recommended - error analysis (`results/test_misclassified_samples.csv`)

* All 3 test errors are LUAD predicted as COAD (sample_106, sample_507, sample_129).
* In the training data the lung markers are strongly high in LUAD (SFTA3 and SFTPB,
  class-mean z about +2.1). These 3 samples have SFTA3 z of -0.3 to -0.5 and SFTPB z of
  -0.1 to +0.7, i.e. they do not express the lung markers.
* The panel has markers for PRAD (KLK2, KLK3, TMEFF2, CHRNA2), LUAD (SFTA3, SFTPB) and
  KIRC (ACSM2A/B, PRODH2, POU3F3, CDH16, FXYD2, SLC22A2, AGXT2, HNF1B; GRHL2 is low in
  KIRC), but **none specific to BRCA or COAD**. Those two are recognised mostly by absence
  of the other markers, so a LUAD sample that lacks the lung markers falls to COAD.
* Pooled out-of-fold (nested CV): COAD recall 0.887 (6 of 62 COAD predicted BRCA).
  Verify each gene's tissue specificity in the Human Protein Atlas / literature before
  writing it as fact; the z-scores above are data-derived, the biology is a hypothesis.

## Files to cite or attach

* `supplementary/gene_mapping_selected_genes.csv` - UCI feature, column position,
  original gene id, symbol, Entrez ID (source: public mapping table, paper ref [13]).
* `results/final_panel_table.csv` - Table 3 with symbols, F-scores, frequencies.
* Figures: `results/fig_test_confusion_matrix.png`, `fig_selection_frequency.png`,
  `fig_inner_search.png`.

## Not re-run / still open

* Table 1 (benchmark of the four classifiers) was not regenerated; the logistic-regression
  full-feature value was reproduced (0.9954). Re-run the old notebook cell if the table
  must be refreshed with the same seed.
* Comment 5: scripts are ready (`05_*`, `06_*`); the external cohort still has to be
  downloaded and the results added here.
* Comment 7 (25-30 references), manuscript formatting,
  abstract length (277 words; limit 250) and in-text citation style are paper edits.

## Table 1 - model comparison, all genes (`results/table1_model_comparison_all_genes.csv`)

Regenerated with the zero-variance filter inside each CV fold (`07_table1_model_comparison.py`,
training set only). **Values are identical to the submitted Table 1** (as expected, see
comment 1), so the numbers do not change; only the method description does.

| Model | CV accuracy | CV Macro F1 |
|---|---|---|
| Dummy classifier | 0.3750 +/- 0.0000 | 0.1091 +/- 0.0000 |
| Logistic regression | 0.9953 +/- 0.0062 | 0.9954 +/- 0.0065 |
| Linear SVM | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 |
| Random forest | 0.9969 +/- 0.0038 | 0.9974 +/- 0.0032 |

Caveat for the text: this is a plain (non-nested) CV on all genes, a baseline, not the
final performance estimate. The headline estimate is the nested CV / held-out test.
