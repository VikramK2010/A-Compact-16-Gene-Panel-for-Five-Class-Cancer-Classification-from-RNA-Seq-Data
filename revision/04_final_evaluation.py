"""
Step 4 - Final model: stability, panel comparison, held-out test set, error analysis,
gene mapping and figures.

Covers reviewer comments 4, 5(mapping), and recommended items 2, 3, 5, 7.

THE TEST SET IS USED HERE, ONCE.  The script refuses to run without --run-test-set and
refuses to run a second time (a marker file is written) unless --force is given.
Everything that CHOOSES the classifier, k or genes (steps 2-3 and the stability
analysis below) uses the 640 training samples only.

Run:  python 04_final_evaluation.py --run-test-set
"""
import argparse
import json
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,  # noqa: E402
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from pipeline_lib import (RANDOM_STATE, RESULTS_DIR, REPO_ROOT, FoldRanking,  # noqa: E402
                          fit_predict, get_split, load_data, macro_f1, make_pipeline,
                          per_class_f1)

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("--run-test-set", action="store_true",
                    help="required: confirms you are ready to use the test set once")
parser.add_argument("--force", action="store_true", help="allow a second test-set run")
parser.add_argument("--stability-threshold", type=float, default=0.80)
parser.add_argument("--n-bootstrap", type=int, default=2000)
parser.add_argument("--mapping-url", default=(
    "https://raw.githubusercontent.com/Roman-Young/tcga-pancan-tumor-classifier/main/"
    "gene_mapping.csv"))
args = parser.parse_args()

if not args.run_test_set:
    sys.exit("Refusing to run: pass --run-test-set once steps 1-3 are final.")
marker = RESULTS_DIR / "TEST_SET_EVALUATED.txt"
if marker.exists() and not args.force:
    sys.exit(f"The test set was already evaluated ({marker.read_text().strip()}). "
             "Use --force only if you understand this reuses the test set.")

SUPP_DIR = REPO_ROOT / "revision" / "supplementary"
SUPP_DIR.mkdir(exist_ok=True)
sel = json.load(open(RESULTS_DIR / "final_selection.json"))
CLF, K = sel["classifier"], int(sel["k"])
print(f"Final procedure chosen on the training set: classifier={CLF}, k={K}")

X, y, sample_ids, genes = load_data()
train_idx, test_idx = get_split(y)
X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]
ids_test = sample_ids[test_idx]
classes = np.unique(y_train)
summary = {"classifier": CLF, "k": K}

# =============================================================================
# 1. Final model, fit on the training set ONLY
# =============================================================================
final_model = make_pipeline(CLF, K).fit(X_train, y_train)
kept = np.flatnonzero(final_model.named_steps["variance"].get_support())
sel_mask = final_model.named_steps["select"].get_support()
panel_idx = kept[sel_mask]
panel_scores = final_model.named_steps["select"].scores_[sel_mask]
panel_pvals = final_model.named_steps["select"].pvalues_[sel_mask]
order = np.argsort(-panel_scores)
panel_idx, panel_scores, panel_pvals = panel_idx[order], panel_scores[order], panel_pvals[order]
panel_names = genes[panel_idx]
summary["n_features_removed_by_variance_step_(training_set)"] = int(X.shape[1] - len(kept))

# =============================================================================
# 2. Feature-selection stability (training set only, 5-fold x 10 repeats)
# =============================================================================
rep_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
rep_runs, sets, f1_k, acc_k, pcf1_k = [], [], [], [], []
t0 = time.time()
for tr, va in rep_cv.split(X_train, y_train):
    rk = FoldRanking(X_train[tr], y_train[tr])
    pred = fit_predict(rk, X_train[tr], y_train[tr], X_train[va], K, CLF)
    rep_runs.append((rk, tr, va))
    sets.append(set(rk.top_k(K).tolist()))
    f1_k.append(macro_f1(y_train[va], pred))
    acc_k.append(accuracy_score(y_train[va], pred))
    pcf1_k.append(per_class_f1(y_train[va], pred, classes))
n_runs = len(sets)
print(f"Stability runs done: {n_runs} in {time.time()-t0:.0f}s")

counter = Counter(g for s in sets for g in s)
freq = (pd.DataFrame({"column_index": list(counter.keys()),
                      "selection_count": list(counter.values())})
        .assign(uci_name=lambda d: genes[d.column_index],
                selection_frequency=lambda d: d.selection_count / n_runs)
        .sort_values(["selection_frequency", "uci_name"], ascending=[False, True])
        .reset_index(drop=True))
freq_lookup = dict(zip(freq.column_index, freq.selection_frequency))
panel_freq = np.array([freq_lookup.get(i, 0.0) for i in panel_idx])

jac = np.array([len(a & b) / len(a | b) for a, b in combinations(sets, 2)])
core_mask = panel_freq >= args.stability_threshold
K_CORE = int(core_mask.sum())
summary.update({
    "repeated_cv_runs": n_runs,
    "repeated_cv_macro_f1_mean": float(np.mean(f1_k)),
    "repeated_cv_macro_f1_sd": float(np.std(f1_k, ddof=1)),
    "jaccard_mean": float(jac.mean()), "jaccard_sd": float(jac.std(ddof=1)),
    "jaccard_min": float(jac.min()), "jaccard_max": float(jac.max()),
    "n_jaccard_pairs": int(len(jac)),
    "n_panel_genes_with_freq_>=_threshold": K_CORE,
    "stability_threshold": args.stability_threshold,
    "panel_genes_below_threshold": panel_names[~core_mask].tolist(),
    "panel_frequencies_below_threshold": panel_freq[~core_mask].round(3).tolist(),
})

# =============================================================================
# 3. Gene mapping (UCI dummy name -> original gene id / symbol / Entrez ID)
# =============================================================================
mapping = None
try:
    mapping = pd.read_csv(args.mapping_url)
    ok = (len(mapping) == len(genes)) and (mapping["uci_name"].to_numpy() == genes).all()
    if not ok:
        raise ValueError("mapping rows do not line up with data.csv columns")
    mapping.insert(1, "column_index", np.arange(len(genes)))
    summary["gene_mapping_validated"] = True
except Exception as exc:  # noqa: BLE001
    print("Gene mapping could not be downloaded/validated:", exc)
    local = SUPP_DIR / "gene_mapping_selected_genes.csv"
    mapping = pd.read_csv(local) if local.exists() else None
    summary["gene_mapping_validated"] = False


def map_cols(df, idx_col="column_index"):
    if mapping is None:
        return df
    m = mapping[["column_index", "gene_id", "symbol", "entrez_id"]]
    return df.merge(m, left_on=idx_col, right_on="column_index", how="left",
                    suffixes=("", "_map"))


# =============================================================================
# 4. Panel table (Table 3 of the paper) + stability table + supplementary mapping
# =============================================================================
panel_df = pd.DataFrame({
    "rank": np.arange(1, K + 1), "uci_name": panel_names, "column_index": panel_idx,
    "anova_f_score": panel_scores, "anova_p_value": panel_pvals,
    "selection_frequency_repeated_cv": panel_freq,
    "meets_stability_threshold": panel_freq >= args.stability_threshold})
panel_df = map_cols(panel_df)
panel_df = panel_df.drop(columns=[c for c in panel_df if c.endswith("_map")])
panel_df.to_csv(RESULTS_DIR / "final_panel_table.csv", index=False)
freq_full = map_cols(freq)
freq_full.to_csv(RESULTS_DIR / "all_gene_selection_frequencies.csv", index=False)
if mapping is not None:
    needed = sorted(set(freq.column_index))
    mapping[mapping.column_index.isin(needed)][
        ["uci_name", "column_index", "gene_id", "symbol", "entrez_id"]
    ].to_csv(SUPP_DIR / "gene_mapping_selected_genes.csv", index=False)

# =============================================================================
# 5. Compare the full panel with its stable core (Recommended #2)
#    Both are evaluated as PROCEDURES inside the repeated CV (selection redone in
#    every training fold), so the comparison itself does not leak.
# =============================================================================
comp_rows = []
ks_to_compare = [K] if K_CORE in (0, K) else [K_CORE, K]
for kk in ks_to_compare:
    f1s, accs, pcs = [], [], []
    for rk, tr, va in rep_runs:
        pred = fit_predict(rk, X_train[tr], y_train[tr], X_train[va], kk, CLF)
        f1s.append(macro_f1(y_train[va], pred)); accs.append(accuracy_score(y_train[va], pred))
        pcs.append(per_class_f1(y_train[va], pred, classes))
    row = {"k": kk, "repeated_cv_macro_f1_mean": np.mean(f1s),
           "repeated_cv_macro_f1_sd": np.std(f1s, ddof=1),
           "repeated_cv_accuracy_mean": np.mean(accs)}
    row.update({f"f1_{c}": v for c, v in zip(classes, np.mean(pcs, axis=0))})
    comp_rows.append(row)
comparison = pd.DataFrame(comp_rows)

# =============================================================================
# 6. HELD-OUT TEST SET (used once)
# =============================================================================
pred_test = final_model.predict(X_test)
test_f1 = macro_f1(y_test, pred_test)
test_acc = accuracy_score(y_test, pred_test)
p, r, f, s = precision_recall_fscore_support(y_test, pred_test, labels=classes, zero_division=0)
per_class = pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f, "support": s})
per_class.to_csv(RESULTS_DIR / "test_per_class.csv", index=False)
cm = confusion_matrix(y_test, pred_test, labels=classes)
pd.DataFrame(cm, index=[f"true_{c}" for c in classes],
             columns=[f"pred_{c}" for c in classes]).to_csv(
    RESULTS_DIR / "test_confusion_matrix.csv")

# bootstrap 95% CI on the test set (resample the 161 test samples)
rng = np.random.default_rng(0)
boot_f1, boot_acc, boot_cls = [], [], []
for _ in range(args.n_bootstrap):
    b = rng.integers(0, len(y_test), len(y_test))
    boot_f1.append(f1_score(y_test[b], pred_test[b], average="macro"))
    boot_acc.append(accuracy_score(y_test[b], pred_test[b]))
    boot_cls.append(f1_score(y_test[b], pred_test[b], labels=classes, average=None,
                             zero_division=0))
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
per_class["f1_95ci_low"] = np.percentile(boot_cls, 2.5, axis=0)
per_class["f1_95ci_high"] = np.percentile(boot_cls, 97.5, axis=0)
per_class.to_csv(RESULTS_DIR / "test_per_class.csv", index=False)

summary.update({
    "test_n": int(len(y_test)), "test_n_errors": int((pred_test != y_test).sum()),
    "test_accuracy": float(test_acc), "test_macro_f1": float(test_f1),
    "test_macro_f1_bootstrap_95ci": ci(boot_f1),
    "test_accuracy_bootstrap_95ci": ci(boot_acc),
    "n_bootstrap": args.n_bootstrap,
})

# predictions + scores for error analysis
pred_df = pd.DataFrame({"sample_id": ids_test, "true": y_test, "pred": pred_test,
                        "correct": pred_test == y_test})
cls_ = final_model.named_steps["classifier"]
if hasattr(final_model, "predict_proba"):
    for c, col in zip(cls_.classes_, final_model.predict_proba(X_test).T):
        pred_df[f"prob_{c}"] = col
else:
    for c, col in zip(cls_.classes_, final_model.decision_function(X_test).T):
        pred_df[f"score_{c}"] = col
pred_df.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

# misclassified samples: z-scores of the panel genes (vs training mean/sd)
mu, sd = X_train[:, panel_idx].mean(0), X_train[:, panel_idx].std(0)
wrong = np.flatnonzero(pred_test != y_test)
label = (panel_df["symbol"].where(panel_df["symbol"].notna() & (panel_df["symbol"] != "?"),
                                  panel_df["uci_name"]).to_numpy()
         if "symbol" in panel_df else panel_names)
mis = pred_df.iloc[wrong].copy().reset_index(drop=True)
zs = (X_test[wrong][:, panel_idx] - mu) / sd
mis = pd.concat([mis, pd.DataFrame(zs, columns=[f"z_{l}" for l in label])], axis=1)
mis.to_csv(RESULTS_DIR / "test_misclassified_samples.csv", index=False)
class_means = pd.DataFrame(
    {c: ((X_train[y_train == c][:, panel_idx].mean(0) - mu) / sd) for c in classes},
    index=label).T
class_means.to_csv(RESULTS_DIR / "panel_gene_class_mean_zscores.csv")

# ---- secondary: the stable-core panel on the test set (reported AFTER the choice
# of the main panel was fixed; descriptive only, never used to pick anything) ----
if K_CORE not in (0, K):
    core_model = make_pipeline(CLF, K_CORE).fit(X_train, y_train)
    core_pred = core_model.predict(X_test)
    comparison.loc[comparison.k == K_CORE, "test_macro_f1_secondary"] = macro_f1(y_test, core_pred)
    comparison.loc[comparison.k == K_CORE, "test_accuracy_secondary"] = accuracy_score(y_test, core_pred)
comparison.loc[comparison.k == K, "test_macro_f1_secondary"] = test_f1
comparison.loc[comparison.k == K, "test_accuracy_secondary"] = test_acc
comparison.to_csv(RESULTS_DIR / "panel_comparison_core_vs_full.csv", index=False)

if CLF == "LR":
    pd.DataFrame(cls_.coef_, index=cls_.classes_, columns=label).to_csv(
        RESULTS_DIR / "logistic_regression_coefficients.csv")

# =============================================================================
# 7. Figures
# =============================================================================
fig, ax = plt.subplots(figsize=(4.6, 4))
ConfusionMatrixDisplay.from_predictions(y_test, pred_test, labels=classes, ax=ax,
                                        colorbar=False)
ax.set_title(f"Held-out test set ({CLF}, k = {K})")
plt.tight_layout(); plt.savefig(RESULTS_DIR / "fig_test_confusion_matrix.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(label[::-1], panel_freq[::-1],
        color=["#1f77b4" if v >= args.stability_threshold else "#d62728"
               for v in panel_freq[::-1]])
ax.axvline(args.stability_threshold, ls="--", color="k",
           label=f"{args.stability_threshold:.0%} threshold")
ax.set_xlim(0, 1); ax.set_xlabel("Selection frequency (50 repeated-CV runs)")
ax.set_title(f"Stability of the {K}-gene panel"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(RESULTS_DIR / "fig_selection_frequency.png", dpi=300)
plt.close()

grid = pd.read_csv(RESULTS_DIR / "final_selection_inner_grid.csv")
fig, ax = plt.subplots(figsize=(6.4, 4))
for c, g in grid.groupby("classifier"):
    g = g[g.k <= 30].sort_values("k")
    ax.errorbar(g.k, g.mean_macro_f1, yerr=g.sd_macro_f1, marker="o", ms=3, capsize=2, label=c)
ax.axhline(grid.mean_macro_f1.max() - sel["tolerance"], ls="--", color="k",
           label="best - 0.01")
ax.axvline(K, ls=":", color="gray", label=f"selected k = {K}")
ax.set_xlabel("Number of selected genes (k)"); ax.set_ylabel("Mean 5-fold CV Macro F1 (training set)")
ax.set_title("Inner-loop search on the training set"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(RESULTS_DIR / "fig_inner_search.png", dpi=300); plt.close()

# =============================================================================
# 8. Save + print
# =============================================================================
summary["panel"] = [{"rank": int(i + 1), "uci_name": n, "selection_frequency": float(fr)}
                    for i, (n, fr) in enumerate(zip(panel_names, panel_freq))]
with open(RESULTS_DIR / "final_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
marker.write_text(f"Test set evaluated once on {datetime.now().isoformat(timespec='seconds')} "
                  f"for classifier={CLF}, k={K}\n")

pd.set_option("display.width", 200)
print("\n=== FINAL PANEL ===\n", panel_df.round(4).to_string(index=False))
print("\n=== PANEL vs STABLE CORE (repeated CV; test = secondary) ===\n",
      comparison.round(4).to_string(index=False))
print("\n=== TEST SET ===\n", per_class.round(3).to_string(index=False))
print(json.dumps({k: v for k, v in summary.items() if k != "panel"}, indent=2))
