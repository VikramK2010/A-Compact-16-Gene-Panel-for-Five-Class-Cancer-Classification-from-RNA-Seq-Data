"""
Step 2 - Reproduce the ORIGINAL paper numbers, then show the effect of the revised
zero-variance handling (reviewer comment 1: "evaluate and report how the revised
procedure affects the results").

  LEGACY  : drop the 267 genes that are constant over all 801 samples BEFORE the split,
            then SelectKBest -> StandardScaler -> LogisticRegression  (original notebook)
  REVISED : keep all 20,531 genes; VarianceThreshold is a pipeline step and is fit on
            the training folds only; same split, same folds, same seeds.

Everything here uses real sklearn Pipelines (no fast path) so it is a faithful replay.
The held-out test set is NOT used in this script.

Run:  python 02_reproduce_and_compare.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from pipeline_lib import RANDOM_STATE, RESULTS_DIR, get_split, load_data, make_pipeline  # noqa: E402

# Genes that are constant inside a training fold give harmless 0/0 warnings in
# f_classif (they get the lowest rank); silence them to keep the log readable.
warnings.filterwarnings("ignore")

RESULTS_DIR.mkdir(exist_ok=True)
X, y, sample_ids, genes = load_data()
train_idx, _test_idx_not_used = get_split(y)

# Published values (original manuscript, Table 2 and text), mean CV Macro F1
PUBLISHED = {11: .9549, 12: .9549, 13: .9695, 14: .9667, 15: .9694,
             16: .9974, 17: .9974, 18: .9987, 19: .9974, 20: .9974}
PUBLISHED_FULL = 0.9954

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def cv_scores(make, Xtr, ytr):
    f1s, accs = [], []
    for tr, va in cv.split(Xtr, ytr):
        model = make().fit(Xtr[tr], ytr[tr])
        pred = model.predict(Xtr[va])
        f1s.append(f1_score(ytr[va], pred, average="macro"))
        accs.append(accuracy_score(ytr[va], pred))
    return np.mean(f1s), np.std(f1s), np.mean(accs), np.std(accs)


def legacy_pipe(k):  # exactly as in the original notebook (no variance step)
    steps = []
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps += [("scaler", StandardScaler()),
              ("classifier", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]
    return Pipeline(steps)


# ---- LEGACY data: constant-over-all-801 genes removed before the split ----
legacy_cols = np.flatnonzero(X.var(axis=0) > 0)
X_legacy_train, y_train = X[train_idx][:, legacy_cols], y[train_idx]
# ---- REVISED data: all genes, filter happens inside each training fold ----
X_rev_train = X[train_idx]

rows = []
t0 = time.time()
for k in list(range(1, 21)) + [None]:
    lm, ls, la, las = cv_scores(lambda: legacy_pipe(k), X_legacy_train, y_train)
    rm, rs, ra, ras = cv_scores(lambda: make_pipeline("LR", k, drop_constant=True),
                                X_rev_train, y_train)
    rows.append({
        "k": "all" if k is None else k,
        "legacy_mean_cv_macro_f1": lm, "legacy_sd": ls,
        "revised_mean_cv_macro_f1": rm, "revised_sd": rs,
        "legacy_mean_cv_accuracy": la, "revised_mean_cv_accuracy": ra,
        "difference_revised_minus_legacy": rm - lm,
        "published_in_original_paper": PUBLISHED.get(k, PUBLISHED_FULL if k is None else np.nan),
    })
    print(f"k={k}: legacy={lm:.4f}  revised={rm:.4f}  ({time.time()-t0:.0f}s)", flush=True)

sweep = pd.DataFrame(rows)
sweep.to_csv(RESULTS_DIR / "reproduce_and_compare_k_sweep.csv", index=False)

# ---- Panel selected on the complete training set: same genes? -------------
legacy_final = legacy_pipe(16).fit(X_legacy_train, y_train)
rev_final = make_pipeline("LR", 16).fit(X_rev_train, y_train)
legacy_genes = genes[legacy_cols][legacy_final.named_steps["select"].get_support()]
rev_genes = genes[np.flatnonzero(rev_final.named_steps["variance"].get_support())][
    rev_final.named_steps["select"].get_support()]
panel = {
    "legacy_k16_genes": sorted(legacy_genes.tolist()),
    "revised_k16_genes": sorted(rev_genes.tolist()),
    "same_gene_set": set(legacy_genes) == set(rev_genes),
    "n_features_entering_pipeline_legacy": int(len(legacy_cols)),
    "n_features_entering_pipeline_revised": int(X.shape[1]),
    "n_features_removed_by_variance_step_in_training_set": int(
        X.shape[1] - rev_final.named_steps["variance"].get_support().sum()),
}
pd.Series(panel).to_json(RESULTS_DIR / "reproduce_and_compare_panel.json", indent=2)

print("\n=== SUMMARY ===")
print(sweep.round(4).to_string(index=False))
print("\nSame 16-gene set with legacy vs revised filtering:", panel["same_gene_set"])
print("Max |revised - legacy| mean CV Macro F1:",
      float(sweep["difference_revised_minus_legacy"].abs().max()))
print("Max |reproduced - published| for k=11..20:",
      float((sweep[sweep.k.isin(PUBLISHED)].assign(k=lambda d: d.k.astype(int))
             .set_index("k")["legacy_mean_cv_macro_f1"]
             - pd.Series(PUBLISHED)).abs().max()))
