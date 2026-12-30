"""Aggregate-only checks for the fixed, class-balanced LightGBM comparison."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from .baseline import LABELS
from .geography import pooled_scores

REPAIR = LABELS.index("functional needs repair")


def repair_counts(matrix):
    """The middle column holds repair alerts, the middle row holds true repairs."""
    table = np.asarray(matrix)
    tp = int(table[REPAIR, REPAIR])
    alerts = int(table[:, REPAIR].sum())
    support = int(table[REPAIR].sum())
    negatives = int(table.sum()) - support
    return {
        "repair_support": support,
        "repair_alerts": alerts,
        "repair_hits": tp,
        "false_repair_alerts": alerts - tp,
        "missed_repairs": support - tp,
        "false_repair_rate": (alerts - tp) / negatives if negatives else 0.0,
    }


def audit_fold(model, X, training_labels, actual, predicted):
    """Check native decoding and unknown levels without retaining individual outputs."""
    transformer = model["preprocess"]
    estimator = model["classifier"].model_
    encoded = transformer.transform(X)
    classes = np.asarray(estimator.classes_)
    if set(classes) != set(LABELS) or estimator.class_weight != "balanced":
        raise ValueError("Unexpected LightGBM labels or weighting")
    probabilities = estimator.predict_proba(encoded)
    if (probabilities.shape != (len(actual), len(LABELS)) or not np.isfinite(probabilities).all()
            or not np.allclose(probabilities.sum(axis=1), 1)
            or not np.array_equal(classes[probabilities.argmax(axis=1)], predicted)):
        raise ValueError("Native probability columns disagree with predicted class names")
    unknown = {}
    for key, levels in transformer.levels_.items():
        text = X[key].astype("string")
        unseen = text.notna() & ~text.isin(levels.categories)
        if not np.array_equal(encoded[key].isna(), text.isna() | unseen):
            raise ValueError("Unexpected categorical missing or unknown handling")
        unknown[key] = {"unseen": int(unseen.sum()), "missing": int(text.isna().sum())}
    counts = confusion_matrix(actual, predicted, labels=LABELS)
    if counts.sum() != len(actual):
        raise ValueError("Unexpected class outside the scoring vocabulary")
    weights = compute_class_weight("balanced", classes=classes, y=training_labels.to_numpy())
    return {
        "labels": list(LABELS), "native_order": classes.tolist(),
        "class_weights": dict(zip(classes.tolist(), weights.tolist(), strict=True)),
        "train_support": training_labels.value_counts().reindex(LABELS).tolist(),
        "validation_support": counts.sum(axis=1).tolist(),
        "predicted_support": counts.sum(axis=0).tolist(),
        "counts": counts.tolist(), "unknowns": unknown,
        "decoding_mismatches": 0, "categorical_mismatches": 0,
        "mean_repair_score_when_needed": float(probabilities[np.asarray(actual) == LABELS[REPAIR],
                                                              list(classes).index(LABELS[REPAIR])].mean())
            if (actual == LABELS[REPAIR]).any() else None,
    }


def read_dict(client, run_id, filename):
    return json.loads(Path(client.download_artifacts(run_id, filename)).read_text())


def verify_folds(client, run_id, history, target, folds, assignment):
    """Reconcile reconstructed support and scores with recorded control evidence."""
    stored = read_dict(client, run_id, "confusion_matrix.json")
    if stored["actual_rows"] != list(LABELS) or stored["predicted_columns"] != list(LABELS):
        raise ValueError("Unexpected reference label order")
    matrix = np.asarray(stored["counts"])
    if not np.array_equal(matrix.sum(axis=1), target.value_counts().reindex(LABELS).to_numpy()):
        raise ValueError("Reference development support changed")
    if assignment is not None and read_dict(client, run_id, "region_folds.json") != assignment:
        raise ValueError("Reference region assignments changed")
    # Validate that historical recalls and precisions are consistent with the
    # reconstructed class counts at every ordered step, not just in the pool.
    correct = np.zeros(len(LABELS), dtype=int)
    predicted = np.zeros_like(correct)
    ambiguous = np.zeros_like(correct, dtype=bool)
    for (_, valid), (_, row) in zip(folds, history.iterrows(), strict=True):
        support = target.iloc[valid].value_counts().reindex(LABELS, fill_value=0).to_numpy()
        hits = np.array([row["recall_" + label.replace(" ", "_")] for label in LABELS]) * support
        if (not np.allclose(hits, np.rint(hits), atol=1e-7, rtol=0)
                or abs(hits.sum() - row.accuracy * len(valid)) > 1e-6):
            raise ValueError("Fold support or ordering differs from control")
        correct += np.rint(hits).astype(int)
        for i, label in enumerate(LABELS):
            precision = row["precision_" + label.replace(" ", "_")]
            if precision == 0:
                if round(hits[i]) != 0:
                    raise ValueError("Nonzero hits with zero precision")
                ambiguous[i] = True  # No hits cannot distinguish no predictions from false alerts.
                continue
            alerts = hits[i] / precision
            if abs(alerts - round(alerts)) > 1e-6:
                raise ValueError("Incompatible validation precision")
            predicted[i] += round(alerts)
    if not np.array_equal(predicted[~ambiguous], matrix.sum(axis=0)[~ambiguous]):
        raise ValueError("Reference predicted counts changed")
    if not np.array_equal(correct, matrix.diagonal()):
        raise ValueError("Archived and reconstructed class totals differ")
    return {**pooled_scores(matrix), **repair_counts(matrix)}
