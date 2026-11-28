# Revised analysis (response to reviewer comments)

Scripts that replace the old notebook's model-selection steps with a leakage-free,
nested-cross-validation workflow. The original notebooks in the repository root are
unchanged so the old and new results can be compared.

## How to run

```bash
pip install -r revision/requirements.txt      # data.csv / labels.csv come via Git LFS
cd revision
python 01_data_audit.py                        # ~10 s    comments 1, 3
python 02_reproduce_and_compare.py             # ~1 min   comment 1 (before/after)
python 03_nested_cv.py                         # ~10 min  comment 2 (2 CPU cores)
python 04_final_evaluation.py --run-test-set   # ~1 min   comments 4, 5, recommended items
```

Run them in order. **Step 4 uses the held-out test set, once.** It refuses to run
without `--run-test-set` and refuses a second run (it writes
`results/TEST_SET_EVALUATED.txt`). Nothing in steps 1-3 touches the test set.
In Google Colab: `!git lfs pull` after cloning, then `!python 03_nested_cv.py` etc.

## What changed, and which reviewer comment it answers

| Comment | Change | Where |
|---|---|---|
| Major 1 - zero-variance filter used all 801 samples | Filter is now a `VarianceThreshold` step inside the pipeline (fit on training data only). Old vs new compared. | `pipeline_lib.py`, `02_*`, `results/reproduce_and_compare_*` |
| Major 2 - model-selection bias | Nested CV: inner folds choose classifier (LR / linear SVM / RF) **and** k; outer folds score the whole procedure; chosen k is recorded per outer fold. Test set untouched until step 4. | `03_nested_cv.py`, `results/nested_cv_*` |
| Major 3 - normalization / missing values / batch | Numbers for the Methods paragraph (missing values, value range, zero fraction). | `01_data_audit.py`, `results/data_audit.json` |
| Major 4 - unstable genes in the panel | Stability table, stable-core vs full-panel comparison. | `04_*`, `results/final_panel_table.csv`, `results/panel_comparison_core_vs_full.csv` |
| Major 6 - preprocessing order | One order everywhere: VarianceThreshold -> SelectKBest (ANOVA) -> StandardScaler -> classifier. | `pipeline_lib.make_pipeline` |
| Recommended - CIs | 2,000-sample bootstrap 95% CI on the test set; t-interval across outer folds for nested CV. | `results/final_summary.json` |
| Recommended - mapping data | UCI feature -> column index -> original gene id -> symbol -> Entrez ID. | `supplementary/gene_mapping_selected_genes.csv` |
| Recommended - COAD error analysis | Misclassified samples with panel-gene z-scores, class-mean z-scores, pooled out-of-fold confusion matrix. | `results/test_misclassified_samples.csv`, `results/panel_gene_class_mean_zscores.csv`, `results/nested_cv_pooled_*` |

Comments 5 (external dataset) and 7 (literature review) are not covered by these
scripts. Comment 5 needs an independent cohort and has not been done yet.

## Design notes

* **Inner-loop rule.** Best inner Macro F1 over all (classifier, k) is the reference;
  every candidate within 0.01 of it is eligible; the smallest k wins (ties: higher score,
  then simpler model LR < SVM < RF). This is the paper's parsimony rule, with the best
  inner score as reference instead of the full-feature model.
* **k grid.** 1-20, then 25, 30, 40, 50, 100, 200, 500.
* **Fast path.** `FoldRanking` computes the ANOVA ranking once per training fold and
  reuses it for every k. `check_fast_path_matches_pipeline` asserts it gives the same
  genes and predictions as the real sklearn `Pipeline` before each run.
* **Seeds.** Same split (`random_state=42`, stratified 80/20) and fold seeds as the
  original notebook. Step 2 reproduces the published Table 2 to within rounding.
