"""
Step 3 - Nested cross-validation (reviewer comment 2) + final model selection.

OUTER loop (5-fold, stratified, training set only)
    - holds out one fold for scoring
INNER loop (5-fold on the remaining outer-training data)
    - tries every (classifier, k) combination: LR / linear SVM / random forest, with
      k in DEFAULT_KS genes (ANOVA F-test, scaling and variance filter all fit inside
      each inner training fold)
    - picks the winner with the parsimony rule (smallest k within 0.01 Macro F1 of the
      best inner score; ties -> simpler model)
The winning (classifier, k) is refit on the whole outer-training data and scored on the
held-out outer fold.  Averaging those outer scores estimates the performance of the
WHOLE procedure, including the choice of k and classifier.  We record the k and
classifier chosen in each outer fold.

FINAL SELECTION: the same inner search is run once on the whole training set (n=640);
its winner is the final (classifier, k) used in step 4.

The held-out TEST SET is never touched in this script.

Run:  python 03_nested_cv.py [--outer-repeats 1]
Time: roughly 15-40 minutes on 2 CPU cores (outer-repeats=1).
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from pipeline_lib import (  # noqa: E402
    CLASSIFIER_ORDER, DEFAULT_KS, RANDOM_STATE, RESULTS_DIR, TOLERANCE,
    check_fast_path_matches_pipeline, choose_parsimonious, get_split, inner_search,
    load_data, macro_f1, make_pipeline, per_class_f1,
)

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("--outer-repeats", type=int, default=1)
parser.add_argument("--outer-splits", type=int, default=5)
parser.add_argument("--inner-splits", type=int, default=5)
args = parser.parse_args()

RESULTS_DIR.mkdir(exist_ok=True)
X, y, sample_ids, genes = load_data()
train_idx, _ = get_split(y)          # test indices deliberately not even loaded
X_train, y_train = X[train_idx], y[train_idx]
ids_train = sample_ids[train_idx]
classes = np.unique(y_train)

check_fast_path_matches_pipeline(X, y, train_idx)

# -----------------------------------------------------------------------------
# Nested cross-validation
# -----------------------------------------------------------------------------
outer = RepeatedStratifiedKFold(n_splits=args.outer_splits, n_repeats=args.outer_repeats,
                                random_state=RANDOM_STATE)
fold_rows, pred_rows, grid_frames = [], [], []
t0 = time.time()
for fold_no, (tr, va) in enumerate(outer.split(X_train, y_train), start=1):
    repeat = (fold_no - 1) // args.outer_splits + 1
    grid = inner_search(X_train[tr], y_train[tr], n_splits=args.inner_splits)
    clf_name, k, inner_best = choose_parsimonious(grid, TOLERANCE)

    model = make_pipeline(clf_name, k).fit(X_train[tr], y_train[tr])   # real sklearn Pipeline
    pred = model.predict(X_train[va])
    f1 = macro_f1(y_train[va], pred)
    acc = accuracy_score(y_train[va], pred)
    pcf1 = per_class_f1(y_train[va], pred, classes)

    row = {"outer_fold": fold_no, "repeat": repeat, "chosen_classifier": clf_name,
           "chosen_k": k, "inner_best_macro_f1": inner_best,
           "outer_macro_f1": f1, "outer_accuracy": acc}
    row.update({f"f1_{c}": v for c, v in zip(classes, pcf1)})
    fold_rows.append(row)
    pred_rows += [{"repeat": repeat, "outer_fold": fold_no, "sample_id": ids_train[i],
                   "true": y_train[i], "pred": p} for i, p in zip(va, pred)]
    grid.insert(0, "outer_fold", fold_no)
    grid_frames.append(grid)
    print(f"outer fold {fold_no}: chose {clf_name}, k={k} (inner best "
          f"{inner_best:.4f}) -> outer Macro F1 {f1:.4f}   [{time.time()-t0:.0f}s]", flush=True)

folds = pd.DataFrame(fold_rows)
preds = pd.DataFrame(pred_rows)
folds.to_csv(RESULTS_DIR / "nested_cv_per_outer_fold.csv", index=False)
preds.to_csv(RESULTS_DIR / "nested_cv_outer_predictions.csv", index=False)
pd.concat(grid_frames).to_csv(RESULTS_DIR / "nested_cv_inner_grids.csv", index=False)

# -----------------------------------------------------------------------------
# Summaries
# -----------------------------------------------------------------------------
def mean_sd_ci(v):
    v = np.asarray(v, float)
    m, sd = v.mean(), v.std(ddof=1)
    lo, hi = stats.t.interval(0.95, len(v) - 1, loc=m, scale=sd / np.sqrt(len(v)))
    # F1 / accuracy cannot exceed 1, so clip the t-interval to [0, 1]
    return float(m), float(sd), float(max(lo, 0.0)), float(min(hi, 1.0))


summary = {"n_outer_folds": int(len(folds)), "outer_repeats": args.outer_repeats,
           "inner_splits": args.inner_splits, "tolerance": TOLERANCE,
           "k_grid": DEFAULT_KS, "classifiers": CLASSIFIER_ORDER}
for col, name in [("outer_macro_f1", "macro_f1"), ("outer_accuracy", "accuracy")]:
    m, sd, lo, hi = mean_sd_ci(folds[col])
    summary[f"nested_{name}_mean"], summary[f"nested_{name}_sd"] = m, sd
    summary[f"nested_{name}_95ci_across_folds"] = [lo, hi]
summary["chosen_k_per_outer_fold"] = folds["chosen_k"].tolist()
summary["chosen_classifier_per_outer_fold"] = folds["chosen_classifier"].tolist()
summary["chosen_k_median"] = float(folds["chosen_k"].median())
summary["chosen_k_min_max"] = [int(folds["chosen_k"].min()), int(folds["chosen_k"].max())]
summary["chosen_k_equals_16_in_n_folds"] = int((folds["chosen_k"] == 16).sum())

# pooled out-of-fold performance (each training sample predicted once per repeat)
pooled = []
for r, grp in preds.groupby("repeat"):
    p, rc, f, _ = precision_recall_fscore_support(grp["true"], grp["pred"], labels=classes,
                                                  zero_division=0)
    pooled.append(pd.DataFrame({"repeat": r, "class": classes, "precision": p,
                                "recall": rc, "f1": f}))
    summary[f"pooled_oof_macro_f1_repeat{r}"] = macro_f1(grp["true"], grp["pred"])
pooled = pd.concat(pooled)
pooled.groupby("class")[["precision", "recall", "f1"]].mean().to_csv(
    RESULTS_DIR / "nested_cv_pooled_per_class.csv")
cm = confusion_matrix(preds["true"], preds["pred"], labels=classes)
pd.DataFrame(cm, index=[f"true_{c}" for c in classes],
             columns=[f"pred_{c}" for c in classes]).to_csv(
    RESULTS_DIR / "nested_cv_pooled_confusion_matrix.csv")

# -----------------------------------------------------------------------------
# FINAL selection on the whole training set (same inner procedure)
# -----------------------------------------------------------------------------
print("\nFinal selection on the whole training set ...", flush=True)
final_grid = inner_search(X_train, y_train, n_splits=args.inner_splits)
final_clf, final_k, final_best = choose_parsimonious(final_grid, TOLERANCE)
final_grid.to_csv(RESULTS_DIR / "final_selection_inner_grid.csv", index=False)
final = {"classifier": final_clf, "k": final_k, "inner_best_macro_f1": final_best,
         "tolerance": TOLERANCE, "inner_splits": args.inner_splits,
         "note": "Chosen by the inner-loop procedure on the 640 training samples; "
                 "the test set was not used."}
with open(RESULTS_DIR / "final_selection.json", "w") as f:
    json.dump(final, f, indent=2)
summary["final_selection"] = final
with open(RESULTS_DIR / "nested_cv_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== NESTED CV SUMMARY ===")
print(folds.round(4).to_string(index=False))
print(json.dumps({k: v for k, v in summary.items() if k != "k_grid"}, indent=2))
print(f"\nTotal time: {time.time()-t0:.0f}s")
