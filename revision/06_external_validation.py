"""
Step 6 - External validation (reviewer comment 5).

Applies the FINAL model (classifier and k chosen in step 3, trained on the 640 TCGA
training samples only) to an independent cohort, with nothing re-tuned.  The held-out
TCGA test set is not loaded here, and nothing in this script feeds back into the model.

Input CSV (see external/external_16genes_template.csv):
    sample_id, cancer_type, <the 16 gene symbols>
Values are in the unit given by --units (tpm / fpkm are log2(x+1)-transformed here;
use --units log2 if the values are already on a log2 scale).

Two ways of applying the model are reported, because the external data come from a
different processing pipeline than the UCI/TCGA training data:

  A. direct       - training-set scaling, exactly as the model was trained.
  B. recalibrated - each gene is z-scored using the EXTERNAL cohort's own mean/SD
                    (labels are never used). This assumes a cancer-type mix that is not
                    wildly different from training; it is a platform-shift correction,
                    not a model change.

Run:  python 06_external_validation.py --input external/external_16genes.csv --units tpm
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).parent))
from pipeline_lib import (REPO_ROOT, RESULTS_DIR, get_split, load_data,  # noqa: E402
                          make_pipeline)

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path,
                    default=REPO_ROOT / "revision" / "external" / "external_16genes.csv")
parser.add_argument("--units", choices=["tpm", "fpkm", "log2"], required=True)
parser.add_argument("--out", type=Path, default=RESULTS_DIR / "external")
parser.add_argument("--n-bootstrap", type=int, default=2000)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

# ---- final model, trained on the TCGA TRAINING set only -------------------------
sel = json.load(open(RESULTS_DIR / "final_selection.json"))
CLF, K = sel["classifier"], int(sel["k"])
panel = pd.read_csv(RESULTS_DIR / "final_panel_table.csv")
X, y, _, _ = load_data()
train_idx, _test_not_used = get_split(y)
X_train, y_train = X[train_idx], y[train_idx]
model = make_pipeline(CLF, K).fit(X_train, y_train)
kept = np.flatnonzero(model.named_steps["variance"].get_support())
cols = kept[model.named_steps["select"].get_support()]          # ascending order
if set(cols) != set(panel["column_index"]):
    sys.exit("Retrained panel differs from results/final_panel_table.csv - rerun steps 3-4.")
sym_of = dict(zip(panel["column_index"], panel["symbol"]))
symbols = [sym_of[c] for c in cols]                             # same order the model uses
scaler = model.named_steps.get("scaler")
clf = model.named_steps["classifier"]
classes_model = list(clf.classes_)

# ---- external data ---------------------------------------------------------------
ext = pd.read_csv(args.input)
missing = [c for c in ["sample_id", "cancer_type"] + symbols if c not in ext.columns]
if missing:
    sys.exit(f"Input is missing columns: {missing}")
unknown = set(ext["cancer_type"]) - set(classes_model)
if unknown:
    sys.exit(f"Unknown cancer_type values {unknown}; expected a subset of {classes_model}")
Xe = ext[symbols].to_numpy(dtype=float)
if np.isnan(Xe).any() or (Xe < 0).any():
    sys.exit("External values contain NaN or negative numbers; check the extraction/units.")
if args.units in ("tpm", "fpkm"):
    Xe = np.log2(Xe + 1.0)
ye = ext["cancer_type"].to_numpy()
present = [c for c in classes_model if c in set(ye)]
absent = [c for c in classes_model if c not in set(ye)]
print(f"External cohort: {len(ye)} samples; classes present: "
      f"{dict(zip(*np.unique(ye, return_counts=True)))}")
if absent:
    print(f"NOTE: no {absent} samples. Macro F1 below averages over the PRESENT classes only; "
          "a sample predicted as an absent class still counts as an error.")

# ---- how different are the two data sources? (diagnostic) ------------------------
tr = X_train[:, cols]
pd.DataFrame({"gene": symbols,
              "train_mean": tr.mean(0), "train_sd": tr.std(0),
              "external_mean": Xe.mean(0), "external_sd": Xe.std(0)}
             ).to_csv(args.out / "external_gene_range_check.csv", index=False)

# ---- variants --------------------------------------------------------------------
def to_model_space(variant):
    if variant == "direct":
        return scaler.transform(Xe) if scaler is not None else Xe
    sd = Xe.std(0)
    sd[sd == 0] = 1.0
    return (Xe - Xe.mean(0)) / sd


rng = np.random.default_rng(0)
summary = {"classifier": CLF, "k": K, "n_external": int(len(ye)),
           "classes_present": present, "classes_absent": absent, "units": args.units}
for variant in ["direct", "recalibrated"]:
    pred = clf.predict(to_model_space(variant))
    f1 = f1_score(ye, pred, labels=present, average="macro")
    acc = accuracy_score(ye, pred)
    boots_f1, boots_acc = [], []
    for _ in range(args.n_bootstrap):
        b = rng.integers(0, len(ye), len(ye))
        boots_f1.append(f1_score(ye[b], pred[b], labels=present, average="macro"))
        boots_acc.append(accuracy_score(ye[b], pred[b]))
    p, r, f, s = precision_recall_fscore_support(ye, pred, labels=present, zero_division=0)
    pd.DataFrame({"class": present, "precision": p, "recall": r, "f1": f, "support": s}
                 ).to_csv(args.out / f"external_per_class_{variant}.csv", index=False)
    cm = confusion_matrix(ye, pred, labels=classes_model)
    pd.DataFrame(cm, index=[f"true_{c}" for c in classes_model],
                 columns=[f"pred_{c}" for c in classes_model]
                 ).loc[[f"true_{c}" for c in present]].to_csv(
        args.out / f"external_confusion_{variant}.csv")
    pd.DataFrame({"sample_id": ext["sample_id"], "true": ye, "pred": pred,
                  "correct": ye == pred}).to_csv(
        args.out / f"external_predictions_{variant}.csv", index=False)
    summary[variant] = {
        "accuracy": float(acc), "macro_f1_present_classes": float(f1),
        "accuracy_bootstrap_95ci": [float(np.percentile(boots_acc, 2.5)),
                                    float(np.percentile(boots_acc, 97.5))],
        "macro_f1_bootstrap_95ci": [float(np.percentile(boots_f1, 2.5)),
                                    float(np.percentile(boots_f1, 97.5))],
        "n_errors": int((pred != ye).sum())}
    print(f"\n--- {variant} ---  accuracy {acc:.4f}   Macro F1 {f1:.4f}   "
          f"errors {int((pred != ye).sum())}/{len(ye)}")
    print(pd.DataFrame(cm, index=classes_model, columns=classes_model)
          .loc[present].to_string())

with open(args.out / "external_summary.json", "w") as fh:
    json.dump(summary, fh, indent=2)
print(f"\nSaved results to {args.out}")
