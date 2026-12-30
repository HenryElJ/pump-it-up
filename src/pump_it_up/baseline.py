"""Development-only, paired cross-validation of selected model candidates."""

from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .eda import SEED, TARGET

LABELS = ("functional", "functional needs repair", "non functional")
N_FOLDS = 5


def predictors(frame):
    return frame.drop(columns=["id", TARGET], errors="ignore")


def categorical_strings(frame):
    """Normalize nullable booleans, text and ISO calendar dates before imputation."""
    return frame.astype("string").fillna("__MISSING__").to_numpy(dtype=object)


def build_pipeline(features, estimator):
    features = predictors(features)
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [name for name in features if name not in numeric]
    numbers = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categories = Pipeline([
        ("strings", FunctionTransformer(categorical_strings)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    transform = ColumnTransformer(
        [("numeric", numbers, numeric), ("categorical", categories, categorical)],
        sparse_threshold=1.0,
    )
    return Pipeline([("preprocess", transform), ("classifier", estimator)])


DEFAULT_MODELS = ("majority", "logistic")


def candidates():
    logistic = LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=SEED)
    forest = RandomForestClassifier(
        n_estimators=100, max_features="sqrt", random_state=SEED, n_jobs=1
    )
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": logistic,
        "logistic_balanced": clone(logistic).set_params(class_weight="balanced"),
        "forest": forest,
        "forest_balanced": clone(forest).set_params(class_weight="balanced"),
    }


def development_folds(target):
    counts = target.value_counts()
    if set(counts.index) != set(LABELS) or counts.min() < N_FOLDS or target.isna().any():
        raise ValueError("Each expected class needs at least five complete labels")
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(target)), target))


def scores(actual, predicted):
    precision, recall, _, _ = precision_recall_fscore_support(
        actual, predicted, labels=LABELS, zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro", labels=LABELS, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
    }
    for label, p, r in zip(LABELS, precision, recall):
        key = label.replace(" ", "_")
        metrics[f"precision_{key}"] = float(p)
        metrics[f"recall_{key}"] = float(r)
    return metrics


def evaluate(pipeline, features, target, folds, *, on_fold=None, audit=None):
    """Return only fold summaries and a pooled matrix, never row predictions."""
    if not features.index.equals(target.index) or not features.index.is_unique:
        raise ValueError("Expected matched unique development keys")
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    results = []
    for step, (train, valid) in enumerate(folds, start=1):
        model = clone(pipeline)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            start = perf_counter()
            model.fit(features.iloc[train], target.iloc[train])
            elapsed = perf_counter() - start
        predicted = model.predict(features.iloc[valid])
        actual = target.iloc[valid]
        matrix += confusion_matrix(actual, predicted, labels=LABELS)
        results.append({
            **scores(actual, predicted),
            "fit_seconds": elapsed,
            "fit_warnings": len(caught),
            "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
        })
        if "features" in model.named_steps:
            results[-1]["feature_count"] = model["preprocess"].n_features_in_
        if audit is not None:
            audit(step, model, features.iloc[valid], target.iloc[train], actual, predicted)
        del model  # Release the fitted trees before the next fold starts.
        if on_fold is not None:
            on_fold(step, results[-1])
    return pd.DataFrame(results), matrix
