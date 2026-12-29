import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import confusion_matrix

from src.pump_it_up import baseline as b
from src.pump_it_up.eda import load_development, split_ids
from test_eda import synthetic_database


class BaselineTests(unittest.TestCase):
    def test_partitions_and_paired_folds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.duckdb"
            synthetic_database(path)
            with duckdb.connect(str(path)) as con:
                keys = con.sql("SELECT id, status_group FROM analytics.train").df()
                con.execute("DROP VIEW analytics.stg_test_features")
                development, held = split_ids(keys)
                con.register("reserved_ids", pd.DataFrame({"id": held}))
                con.execute("CREATE TABLE sealed_keys AS SELECT * FROM reserved_ids")
                con.execute("""
                    CREATE OR REPLACE VIEW analytics.train AS
                    SELECT * REPLACE (CASE WHEN id IN (SELECT id FROM sealed_keys)
                        THEN error('sealed predictor') ELSE population END AS population)
                    FROM analytics.synthetic
                """)
            frame = load_development(path, verify_staged=False)
            self.assertEqual(frame.index.tolist(), sorted(development))
            self.assertFalse(set(frame.index).intersection(held))
            labels = frame.status_group
            first = b.development_folds(labels)
            second = b.development_folds(labels)
            seen = []
            for (fit, valid), (fit2, valid2) in zip(first, second, strict=True):
                np.testing.assert_array_equal(fit, fit2)
                np.testing.assert_array_equal(valid, valid2)
                self.assertFalse(set(fit).intersection(valid))
                self.assertEqual(labels.iloc[valid].value_counts().tolist(), [8, 8, 8])
                seen.extend(valid)
            self.assertEqual(sorted(seen), list(range(len(frame))))

    def test_fold_local_preprocessing(self):
        frame = pd.DataFrame({
            "id": ["a", "b", "c", "d"],
            "status_group": [*b.LABELS, b.LABELS[0]],
            "population": [1, np.nan, 3, 1000],
            "name": ["tap", None, "well", "unseen"],
            "permit": pd.Series([True, False, None, True], dtype="boolean"),
            "date_recorded": pd.to_datetime(["2020-01-01", None, "2020-02-01", "2021-01-01"]),
        })
        model = b.build_pipeline(frame, b.candidates()["logistic"])
        model.fit(frame.iloc[:3], frame.status_group.iloc[:3])
        transform = model.named_steps["preprocess"]
        self.assertEqual(transform.transformers_[0][2], ["population"])
        self.assertEqual(transform.transformers_[1][2], ["name", "permit", "date_recorded"])
        self.assertEqual(transform.named_transformers_["numeric"]["impute"].statistics_[0], 2)
        levels = transform.named_transformers_["categorical"]["encode"].categories_[0]
        self.assertIn("__MISSING__", levels)
        self.assertNotIn("unseen", levels)
        self.assertTrue(sparse.issparse(transform.transform(frame.iloc[3:])))
        self.assertEqual(model.predict(frame.iloc[3:]).shape, (1,))
        self.assertEqual(model.predict_proba(frame).shape, (4, 3))
        self.assertEqual(b.predictors(frame).columns.tolist(), frame.columns[2:].tolist())

    def test_metrics_and_pooled_counts(self):
        a, repair, down = b.LABELS
        result = b.scores([a, a, repair, down], [a, a, a, down])
        self.assertEqual(result["accuracy"], .75)
        self.assertAlmostEqual(result["macro_f1"], .6)
        self.assertAlmostEqual(result["balanced_accuracy"], 2 / 3)
        self.assertAlmostEqual(result["precision_functional"], 2 / 3)
        self.assertEqual(result["recall_functional_needs_repair"], 0)
        y = pd.Series([a] * 15 + [repair] * 5 + [down] * 5)
        x = pd.DataFrame({"amount": range(len(y))})
        pipeline = b.build_pipeline(x, b.candidates()["majority"])
        metrics, matrix = b.evaluate(pipeline, x, y, b.development_folds(y))
        np.testing.assert_array_equal(matrix, confusion_matrix(y, [a] * len(y), labels=b.LABELS))
        self.assertTrue(metrics.accuracy.eq(.6).all())
        self.assertFalse(hasattr(pipeline["classifier"], "classes_"))
        with self.assertRaises(ValueError):
            b.evaluate(pipeline, x, y.iloc[::-1], b.development_folds(y))

    def test_isolated_tracking(self):
        from src.pump_it_up import train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "synthetic.duckdb"
            synthetic_database(path)
            store = root / "tracking"
            train.train(path, store)
            client, experiment_id = train.local_client(store)
            runs = client.search_runs([experiment_id])
            self.assertEqual({r.info.run_name for r in runs}, {"majority", "logistic"})
            self.assertEqual(len(runs), 2)
            for run in runs:
                self.assertEqual(run.info.status, "FINISHED")
                self.assertEqual(run.data.params["seed"], "42")
                self.assertTrue(run.info.artifact_uri.startswith(store.resolve().as_uri()))
                artifacts = client.list_artifacts(run.info.run_id)
                self.assertEqual({item.path for item in artifacts}, {"versions.json", "confusion_matrix.json"})
                matrix = client.download_artifacts(run.info.run_id, "confusion_matrix.json", str(root))
                counts = json.loads(Path(matrix).read_text())["counts"]
                self.assertEqual(np.sum(counts), 120)
                history = client.get_metric_history(run.info.run_id, "fold.accuracy")
                self.assertEqual(sorted(m.step for m in history), [1, 2, 3, 4, 5])
                self.assertAlmostEqual(run.data.metrics["mean.accuracy"], np.mean([m.value for m in history]))
                self.assertAlmostEqual(run.data.metrics["std.accuracy"], np.std([m.value for m in history]))
