"""
Step 1 - Data audit (reviewer comments 1 and 3).

Documents, with numbers, what the data look like so the Methods section can state:
  * whether values are missing,
  * what the expression values look like (scale, integer vs continuous, zeros),
  * how many features are constant in ALL samples vs only in the training set.

Run:  python 01_data_audit.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pipeline_lib import RESULTS_DIR, get_split, load_data  # noqa: E402

RESULTS_DIR.mkdir(exist_ok=True)
X, y, sample_ids, genes = load_data()
train_idx, test_idx = get_split(y)
n, p = X.shape

out = {"n_samples": int(n), "n_features": int(p)}

# --- gene naming / order -----------------------------------------------------
out["gene_columns_in_order_gene_0_to_gene_N"] = bool(
    all(g == f"gene_{i}" for i, g in enumerate(genes))
)

# --- missing values ----------------------------------------------------------
out["n_missing_values"] = int(np.isnan(X).sum())
out["n_negative_values"] = int((X < 0).sum())

# --- what do the values look like? ------------------------------------------
flat = X.ravel()
out["min"], out["max"] = float(flat.min()), float(flat.max())
out["mean"], out["median"] = float(flat.mean()), float(np.median(flat))
out["fraction_exact_zeros"] = float((flat == 0).mean())
out["fraction_integer_valued"] = float((flat == np.round(flat)).mean())
out["per_gene_mean_quantiles_5_50_95"] = [
    float(v) for v in np.quantile(X.mean(axis=0), [0.05, 0.5, 0.95])
]
out["per_sample_mean_quantiles_5_50_95"] = [
    float(v) for v in np.quantile(X.mean(axis=1), [0.05, 0.5, 0.95])
]

# --- zero-variance features: all 801 samples vs training set only ----------
const_all = X.var(axis=0) == 0
const_train = X[train_idx].var(axis=0) == 0
out["n_constant_in_all_801_samples"] = int(const_all.sum())
out["n_constant_in_training_640_only"] = int(const_train.sum())
out["constant_in_train_but_not_in_all"] = int((const_train & ~const_all).sum())
out["constant_in_all_but_not_in_train"] = int((const_all & ~const_train).sum())  # must be 0

# --- class counts ------------------------------------------------------------
classes, counts = np.unique(y, return_counts=True)
out["class_counts_all"] = dict(zip(classes.tolist(), counts.tolist()))
tr_classes, tr_counts = np.unique(y[train_idx], return_counts=True)
out["class_counts_train"] = dict(zip(tr_classes.tolist(), tr_counts.tolist()))
te_classes, te_counts = np.unique(y[test_idx], return_counts=True)
out["class_counts_test"] = dict(zip(te_classes.tolist(), te_counts.tolist()))
out["n_train"], out["n_test"] = int(len(train_idx)), int(len(test_idx))

with open(RESULTS_DIR / "data_audit.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
