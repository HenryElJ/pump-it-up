"""Isolated checks for the two fixed class-weight comparisons."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.pump_it_up import train
from src.pump_it_up.baseline import LABELS, development_folds, scores
from src.pump_it_up.boosting import lightgbm, native_pipeline
from src.pump_it_up.eda import TARGET
from src.pump_it_up.geography import pooled_scores
from src.pump_it_up.repair import audit_fold, repair_counts, verify_folds
from test_eda import synthetic_database


class RepairTests(unittest.TestCase):
    def test_decoding_unseen_and_missing(self):
        target = pd.Series([LABELS[2]]*60 + [LABELS[0]]*90 + [LABELS[1]]*30)
        frame = pd.DataFrame({
            "population": np.repeat([1, 200, 4000], [60, 90, 30]),
            "region": ["seen"] * 180,
            "installer": ["a", "b", None] * 60,
        })
        validation = frame.iloc[[0, 60, 150]].copy()
        validation["region"] = ["new", "new", None]
        validation["installer"] = ["a", "c", None]
        actual = target.loc[validation.index]
        base = lightgbm()
        for weighting in [None, "balanced"]:
            estimator = lightgbm().set_params(class_weight=weighting)
            self.assertEqual(estimator.get_params(), {**base.get_params(), "class_weight": weighting})
            pipeline = native_pipeline("lightgbm", frame, estimator, groups=()).fit(frame, target)
            encoded = pipeline["preprocess"].transform(validation)
            np.testing.assert_array_equal(encoded["region"].cat.codes, [-1, -1, -1])
            np.testing.assert_array_equal(encoded["installer"].cat.codes, [0, -1, -1])
            self.assertNotIn("c", encoded["installer"].cat.categories)
            model = pipeline["classifier"].model_
            np.testing.assert_array_equal(model.classes_, LABELS)
            named = pipeline.predict(validation)
            decoded = model.classes_[model.predict_proba(encoded).argmax(axis=1)]
            np.testing.assert_array_equal(named, decoded)
            np.testing.assert_array_equal(named, actual)
            as_missing = validation.assign(region=None, installer=["a", None, None])
            np.testing.assert_allclose(model.predict_proba(encoded),
                                       model.predict_proba(pipeline["preprocess"].transform(as_missing)))
            if weighting:
                report = audit_fold(pipeline, validation, target, actual, named)
                self.assertEqual(report["unknowns"]["region"], {"unseen": 2, "missing": 1})
                self.assertEqual(report["class_weights"][LABELS[1]], 2)
                self.assertEqual(report["counts"], np.eye(3, dtype=int).tolist())
                with self.assertRaisesRegex(ValueError, "probability"):
                    audit_fold(pipeline, validation, target, actual, named[::-1])

    def test_orientation_alerts_and_no_alerts(self):
        f, r, n = LABELS
        actual = [f, f, r, r, r, n, n]
        predicted = [r, r, f, r, n, r, n]
        matrix = confusion_matrix(actual, predicted, labels=LABELS)
        self.assertEqual(matrix.tolist(), [[0, 2, 0], [1, 1, 1], [0, 1, 1]])
        counts = repair_counts(matrix)
        self.assertEqual(counts["false_repair_alerts"], 3)
        self.assertEqual(counts["missed_repairs"], 2)
        self.assertEqual(counts["repair_alerts"], 4)
        self.assertAlmostEqual(counts["false_repair_rate"], 3/4)
        for metric, value in scores(actual, predicted).items():
            self.assertAlmostEqual(pooled_scores(matrix)[metric], value)
        never = confusion_matrix(actual, [f]*7, labels=LABELS)
        self.assertEqual(repair_counts(never)["repair_alerts"], 0)
        self.assertEqual(repair_counts(never)["missed_repairs"], 3)
        self.assertEqual(pooled_scores(never)["precision_functional_needs_repair"], 0)

    def test_two_matching_protocols(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "synthetic.duckdb"
            synthetic_database(db)
            with duckdb.connect(str(db)) as con:
                con.execute("DROP VIEW analytics.stg_test_features")
                con.execute("UPDATE analytics.synthetic SET region='group-' || (id::int // 12)::VARCHAR")
            store = root / "tracking"
            settings = train.metadata(train.DEFAULT_MODELS)
            settings["dirty_tree"] = False
            with patch.object(train, "metadata", side_effect=lambda models: settings.copy()):
                train.train(db, store, groups=("construction",))
                client, primary = train.local_client(store)
                control = client.search_runs([primary], order_by=["start_time ASC"])[0].info.run_id
                with patch.object(train, "CONFIGURATIONS", ((),)):
                    train.train(db, store, geographic=True, reference_run=control)
                experiment = client.get_experiment_by_name(train.EXPERIMENT + "-geographic")
                geo = client.search_runs([experiment.experiment_id])[0].info.run_id
                train.train(db, store, repair_check=True, reference_run=geo)
            study = client.get_experiment_by_name(train.EXPERIMENT + "-repair-check")
            runs = client.search_runs([study.experiment_id])
            self.assertEqual(len(runs), 2)
            for run in runs:
                self.assertEqual(run.info.status, "FINISHED")
                params = run.data.params
                self.assertEqual(params["class_weight"], "balanced")
                self.assertEqual(params["feature_groups"], "reference")
                previous = client.get_run(params["matched_control"])
                for key in ("seed", "cv", "learning_rate", "n_estimators", "num_leaves", "n_jobs"):
                    self.assertEqual(params[key], previous.data.params[key])
                self.assertEqual(previous.data.params["class_weight"], "None")
                self.assertIn(params["matched_control"], (control, geo))
                self.assertGreater(run.data.metrics["total.fit_seconds"], 0)
                self.assertEqual(run.data.metrics["completed_folds"], 5)
                self.assertIn("pooled.false_repair_alerts", run.data.metrics)
                self.assertIn("control.repair_alerts", run.data.metrics)
                def report(name):
                    return json.loads(Path(client.download_artifacts(run.info.run_id, name)).read_text())
                matrices = []
                for i in range(1, 6):
                    record = report(f"audit/fold_{i}.json")
                    matrices.append(record["counts"])
                    self.assertNotIn("id", record)
                    self.assertEqual(record["decoding_mismatches"], 0)
                    self.assertEqual(record["categorical_mismatches"], 0)
                    self.assertEqual(sum(record["train_support"])+sum(record["validation_support"]), 120)
                    if params["matched_control"] == geo:
                        self.assertEqual(record["unknowns"]["region"]["unseen"], sum(record["validation_support"]))
                np.testing.assert_array_equal(np.sum(matrices, axis=0), report("confusion_matrix.json")["counts"])
                alerts = sum(m[0][1] + m[2][1] for m in matrices)
                self.assertEqual(alerts, run.data.metrics["pooled.false_repair_alerts"])
                self.assertEqual(len(client.get_metric_history(run.info.run_id, "fold.delta_accuracy_pp")), 5)

    def test_reject_inconsistent_archives(self):
        labels = pd.Series(list(LABELS) * 10)
        folds = development_folds(labels)
        history = pd.DataFrame([scores(labels.iloc[v], labels.iloc[v]) for _, v in folds])
        archived = {"actual_rows": list(LABELS), "predicted_columns": list(LABELS),
                    "counts": np.diag([10, 10, 10]).tolist()}
        with patch("src.pump_it_up.repair.read_dict", return_value=archived):
            with self.assertRaisesRegex(ValueError, "assignments"):
                verify_folds(None, "fixture", history, labels, folds, {"folds": []})
            with self.assertRaisesRegex(ValueError, "support"):
                verify_folds(None, "fixture", history.assign(accuracy=.2), labels, folds, None)
