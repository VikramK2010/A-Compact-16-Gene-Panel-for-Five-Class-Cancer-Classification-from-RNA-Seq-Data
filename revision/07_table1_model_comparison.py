"""Regenerate Table 1 (model comparison, all genes) with the leakage-safe pipeline.

Training set only (640 samples); the held-out test set is NOT touched.
Same CV as the original notebook: StratifiedKFold(5, shuffle=True, random_state=42).
Difference from the submitted version: the zero-variance filter is a pipeline step
fit inside each training fold (reviewer comment 1).
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from pipeline_lib import RESULTS_DIR, RANDOM_STATE, get_split, load_data, make_pipeline

warnings.filterwarnings("ignore")

X, y, _, _ = load_data()
train_idx, _test_idx = get_split(y)          # test indices are never used here
Xtr, ytr = X[train_idx], y[train_idx]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {"accuracy": "accuracy", "macro_f1": "f1_macro"}

models = {
    "Dummy classifier": DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE),
    "Logistic regression": make_pipeline("LR"),
    "Linear SVM": make_pipeline("SVM"),
    "Random forest": make_pipeline("RF"),
}
rows = []
for name, model in models.items():
    s = cross_validate(model, Xtr, ytr, scoring=scoring, cv=cv, n_jobs=2)
    rows.append({
        "Model": name,
        "Mean CV accuracy": s["test_accuracy"].mean(),
        "SD CV accuracy": s["test_accuracy"].std(),
        "Mean CV macro F1": s["test_macro_f1"].mean(),
        "SD CV macro F1": s["test_macro_f1"].std(),
    })
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(RESULTS_DIR / "table1_model_comparison_all_genes.csv", index=False)

fig, ax = plt.subplots(figsize=(4.5, 4))
df.plot(x="Model", y="Mean CV macro F1", kind="bar", yerr="SD CV macro F1",
        capsize=4, legend=False, ax=ax)
ax.set_ylabel("Mean cross-validation macro F1")
ax.set_title("Comparison of classification models (all genes)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
fig.savefig(RESULTS_DIR / "fig_table1_model_comparison.png", dpi=300)
print(df.round(4).to_string(index=False))
