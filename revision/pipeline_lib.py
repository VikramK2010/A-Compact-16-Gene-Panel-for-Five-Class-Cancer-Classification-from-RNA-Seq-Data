"""
Shared code for the revised analysis (response to reviewer comments).

Key design points
-----------------
* The zero-variance filter is now a step INSIDE the pipeline (VarianceThreshold),
  so it is fit only on training data (reviewer comment 1).
* The step order is ALWAYS:  VarianceThreshold -> SelectKBest (ANOVA F-test)
  -> StandardScaler -> classifier  (reviewer comment 6).
* `rank_features` / `fit_predict` are a fast path that computes the ANOVA ranking
  once per training fold and then reuses it for many values of k.  It gives exactly
  the same genes and predictions as the sklearn Pipeline (this is verified by
  `check_fast_path_matches_pipeline`, which the scripts run before anything else).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
TEST_SIZE = 0.20
# Order used to break ties in favour of the simpler model.
CLASSIFIER_ORDER = ["LR", "SVM", "RF"]
CLASSIFIER_LABELS = {
    "LR": "L2 Logistic Regression",
    "SVM": "Linear SVM",
    "RF": "Random Forest (300 trees)",
}
# Candidate numbers of genes searched in the inner loop of the nested CV.
DEFAULT_KS = list(range(1, 21)) + [25, 30, 40, 50, 100, 200, 500]
TOLERANCE = 0.01

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(data_dir=REPO_ROOT):
    """Return X (float array), y (str array), sample_ids, gene_names (UCI names)."""
    data_dir = Path(data_dir)
    X_df = pd.read_csv(data_dir / "data.csv", index_col=0)
    labels = pd.read_csv(data_dir / "labels.csv", index_col=0)["Class"]
    if not (X_df.index == labels.index).all():
        raise ValueError("Sample IDs in data.csv and labels.csv are not aligned.")
    return (
        X_df.to_numpy(dtype=np.float64),
        labels.to_numpy(),
        X_df.index.to_numpy(),
        X_df.columns.to_numpy(),
    )


def get_split(y):
    """The same stratified 80/20 split as the original notebook (random_state=42)."""
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return train_idx, test_idx


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def make_classifier(name):
    if name == "LR":
        return LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    if name == "SVM":
        return SVC(kernel="linear", random_state=RANDOM_STATE)
    if name == "RF":
        return RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        )
    raise ValueError(name)


def make_pipeline(clf_name, k=None, drop_constant=True):
    """VarianceThreshold -> SelectKBest -> StandardScaler -> classifier.

    k=None means all features (no SelectKBest step).
    RF is not scaled (trees are scale-invariant), as in the original notebook.
    """
    steps = []
    if drop_constant:
        steps.append(("variance", VarianceThreshold(0.0)))
    if k is not None:
        steps.append(("select", SelectKBest(score_func=f_classif, k=k)))
    if clf_name != "RF":
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", make_classifier(clf_name)))
    return Pipeline(steps)


# ----------------------------------------------------------------------------
# Fast path: rank genes once per training fold, reuse for many k
# ----------------------------------------------------------------------------
class FoldRanking:
    """ANOVA F-test ranking computed on ONE training set only."""

    def __init__(self, X_train, y_train):
        vt = VarianceThreshold(0.0).fit(X_train)
        self.kept = np.flatnonzero(vt.get_support())  # columns that survive
        scores, _ = f_classif(X_train[:, self.kept], y_train)
        scores = np.asarray(scores, dtype=float)
        # identical NaN handling to sklearn's SelectKBest
        scores = np.where(np.isnan(scores), np.finfo(scores.dtype).min, scores)
        self.scores = scores
        self.order = np.argsort(scores, kind="mergesort")  # ascending, like sklearn

    def top_k(self, k):
        """Original column indices of the k best genes (sorted ascending)."""
        return self.kept[np.sort(self.order[-k:])]


def fit_predict(ranking, X_train, y_train, X_val, k, clf_name):
    cols = ranking.top_k(k)
    Xt, Xv = X_train[:, cols], X_val[:, cols]
    if clf_name != "RF":
        scaler = StandardScaler().fit(Xt)
        Xt, Xv = scaler.transform(Xt), scaler.transform(Xv)
    clf = make_classifier(clf_name).fit(Xt, y_train)
    return clf.predict(Xv)


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def check_fast_path_matches_pipeline(X, y, train_idx):
    """Safety check: fast path == real sklearn Pipeline (genes AND predictions)."""
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    Xtr_all, ytr_all = X[train_idx], y[train_idx]
    tr, va = next(skf.split(Xtr_all, ytr_all))
    ranking = FoldRanking(Xtr_all[tr], ytr_all[tr])
    for clf_name, k in [("LR", 16), ("SVM", 5), ("RF", 10)]:
        pipe = make_pipeline(clf_name, k).fit(Xtr_all[tr], ytr_all[tr])
        genes_pipe = np.flatnonzero(
            pipe.named_steps["variance"].get_support()
        )[pipe.named_steps["select"].get_support()]
        if not np.array_equal(genes_pipe, ranking.top_k(k)):
            raise AssertionError(f"Gene sets differ for {clf_name}, k={k}")
        pred_fast = fit_predict(ranking, Xtr_all[tr], ytr_all[tr], Xtr_all[va], k, clf_name)
        pred_pipe = pipe.predict(Xtr_all[va])
        if not np.array_equal(pred_fast, pred_pipe):
            raise AssertionError(f"Predictions differ for {clf_name}, k={k}")
    print("Fast-path check passed: identical genes and predictions to sklearn Pipeline.")


# ----------------------------------------------------------------------------
# Inner-loop model selection (classifier + number of genes)
# ----------------------------------------------------------------------------
def inner_search(X, y, ks=DEFAULT_KS, clf_names=CLASSIFIER_ORDER, n_splits=5,
                 seed=RANDOM_STATE):
    """Cross-validate every (classifier, k) on (X, y). Returns a tidy DataFrame."""
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    fold_scores = {(c, k): [] for c in clf_names for k in ks}
    for tr, va in skf.split(X, y):
        ranking = FoldRanking(X[tr], y[tr])
        for c in clf_names:
            for k in ks:
                pred = fit_predict(ranking, X[tr], y[tr], X[va], k, c)
                fold_scores[(c, k)].append(macro_f1(y[va], pred))
    rows = [
        {"classifier": c, "k": k, "mean_macro_f1": np.mean(v),
         "sd_macro_f1": np.std(v, ddof=0)}
        for (c, k), v in fold_scores.items()
    ]
    return pd.DataFrame(rows)


def choose_parsimonious(grid, tol=TOLERANCE):
    """Parsimony rule applied to the INNER-loop results only.

    1. best = highest mean inner Macro F1 over all (classifier, k).
    2. eligible = every candidate within `tol` of best.
    3. choose the smallest k; ties -> higher score, then simpler classifier.
    """
    best = grid["mean_macro_f1"].max()
    eligible = grid[grid["mean_macro_f1"] >= best - tol].copy()
    eligible["order"] = eligible["classifier"].map(CLASSIFIER_ORDER.index)
    eligible = eligible.sort_values(
        ["k", "mean_macro_f1", "order"], ascending=[True, False, True]
    )
    row = eligible.iloc[0]
    return row["classifier"], int(row["k"]), float(best)


def per_class_f1(y_true, y_pred, classes):
    return f1_score(y_true, y_pred, labels=classes, average=None)
