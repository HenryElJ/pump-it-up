"""Secondary, development-only robustness checks for water points in unseen regions."""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .baseline import LABELS, N_FOLDS
from .eda import SEED

TEXT_SPATIAL = ("normalize", "spatial")
CONFIGURATIONS = (
    (), ("normalize",), ("spatial",), TEXT_SPATIAL, (*TEXT_SPATIAL, "interactions"),
)


def distribution(labels):
    counts = labels.value_counts().reindex(LABELS, fill_value=0)
    return {
        "size": len(labels),
        "counts": counts.tolist(),
        "shares": (counts / len(labels)).tolist(),
    }


def region_folds(target, region):
    """Build and audit a complete region partition once. Never log row keys."""
    if not target.index.is_unique or not target.index.equals(region.index):
        raise ValueError("Region and target require identical unique keys")
    if target.isna().any() or set(target) != set(LABELS):
        raise ValueError("Expected complete multiclass labels")
    names = region.astype("string").str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)
    if names.isna().any() or names.eq("").any() or names.nunique() < N_FOLDS:
        raise ValueError("Five-fold validation requires complete region names and at least five regions")
    # Sorted integer aliases are stable within this snapshot and omit private names.
    groups, levels = names.factorize(sort=True)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(np.zeros(len(target)), target, groups=groups))
    seen = np.zeros(len(target), dtype=int)
    assigned = set()
    reports = []
    for step, (fit, valid) in enumerate(folds, 1):
        training = set(groups[fit])
        held = set(groups[valid])
        if not held or training & held or assigned & held:
            raise ValueError("Missing or repeated validation region")
        if set(target.iloc[fit]) != set(LABELS):
            raise ValueError("Region partition leaves a class out of training")
        if not np.array_equal(np.sort(np.concatenate([fit, valid])), np.arange(len(target))):
            raise ValueError("Fold is not a complete disjoint row partition")
        assigned.update(held)
        seen[valid] += 1
        reports.append({
            "step": step, "train": distribution(target.iloc[fit]),
            "validation": distribution(target.iloc[valid]),
            "training_regions": len(training), "overlap": len(training & held),
            "validation_regions": sorted(map(int, held)),
        })
    if len(assigned) != len(levels) or not np.all(seen == 1):
        raise ValueError("Expected exactly one validation prediction per development key and region")
    return folds, {
        "labels": list(LABELS),
        "development": distribution(target),
        "region_count": len(levels),
        "folds": reports,
    }


def pooled_scores(counts):
    """Compute pooled out-of-fold metrics directly from validation counts."""
    matrix = np.asarray(counts)
    if matrix.shape != (len(LABELS), len(LABELS)) or (matrix < 0).any():
        raise ValueError("Invalid confusion matrix")
    support = matrix.sum(axis=1)
    if (support == 0).any():
        raise ValueError("Incomplete pooled class coverage")
    predicted = matrix.sum(axis=0)
    correct = matrix.diagonal()
    recall = correct / support
    precision = correct / np.maximum(predicted, 1)
    result = {
        "accuracy": correct.sum() / matrix.sum(),
        "macro_f1": (2 * correct / (support + predicted)).mean(),
        "balanced_accuracy": recall.mean(),
    }
    for i, label in enumerate(LABELS):
        key = label.replace(" ", "_")
        result["recall_" + key] = recall[i]
        result["precision_" + key] = precision[i]
    return result
