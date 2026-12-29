"""Small CPU-only comparisons on synthetic inputs and a disposable tracking store."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.pump_it_up import baseline, train
from src.pump_it_up.boosting import BOOSTERS, native_pipeline
from src.pump_it_up.eda import SEED, TARGET
from test_eda import synthetic_database


class BoostingTests(unittest.TestCase):
    def test_native_folds(self):
        names = tuple(BOOSTERS)
        self.assertEqual(names, ("catboost", "lightgbm", "xgboost"))
        frame = pd.DataFrame({
            "id": [str(i) for i in range(61)],
            TARGET: list(baseline.LABELS) * 20 + [baseline.LABELS[0]],
            "amount": pd.Series([None, 1, 2] * 20 + [1000], dtype="Int32"),
            "name": ["tap", "well", None] * 20 + ["unseen"],
            "permit": pd.Series([True, False, None] * 20 + [None], dtype="boolean"),
            "date_recorded": pd.to_datetime(["2020-01-01", None, "2020-03-01"] * 20 + ["2021-01-01"]),
        })
        for name, estimator in train.select_models(names).items():
            with self.subTest(candidate=name):
                params = estimator.get_params()
                self.assertEqual(params.get("random_seed", params.get("random_state")), SEED)
                self.assertEqual(params.get("thread_count", params.get("n_jobs")), 2)
                pipeline = native_pipeline(name, frame, estimator)
                model = clone(pipeline).fit(frame.iloc[:-1], frame[TARGET].iloc[:-1])
                valid = model["preprocess"].transform(frame.iloc[-1:])
                self.assertEqual(list(valid), ["amount", "name", "permit", "date_recorded"])
                self.assertEqual(valid.amount.dtype, np.dtype("float32"))
                if name == "catboost":
                    self.assertEqual(valid.name.iloc[0], "unseen")
                    self.assertEqual(valid.permit.iloc[0], "__MISSING__")
                    self.assertFalse(params["allow_writing_files"])
                else:
                    self.assertNotIn("unseen", valid.name.cat.categories)
                    self.assertTrue(valid.name.isna().all())
                    self.assertTrue(valid.date_recorded.isna().all())
                prediction = np.asarray(model.predict(frame.iloc[-1:])).ravel()
                self.assertIn(prediction.item(), baseline.LABELS)
                repeated = clone(pipeline).fit(frame.iloc[:-1], frame[TARGET].iloc[:-1])
                np.testing.assert_array_equal(prediction, repeated.predict(frame.iloc[-1:]).ravel())

    def test_tracking_and_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "synthetic.duckdb"
            store = root / "tracking"
            synthetic_database(db)
            with duckdb.connect(str(db)) as con:
                con.execute("DROP VIEW analytics.stg_test_features")
            train.train(db, store, models=tuple(BOOSTERS))
            client, experiment = train.local_client(store)
            runs = client.search_runs([experiment])
            self.assertEqual(len(runs), 3)
            self.assertEqual({run.info.run_name for run in runs}, set(BOOSTERS))
            for run in runs:
                self.assertEqual(run.info.status, "FINISHED")
                self.assertIn("native", run.data.params["categorical"])
                worker_key = "thread_count" if run.info.run_name == "catboost" else "n_jobs"
                self.assertEqual(run.data.params[worker_key], "2")
                self.assertEqual(run.data.params["cpu_workers"], "2")
                self.assertEqual(run.data.metrics["completed_folds"], 5)
                self.assertGreaterEqual(run.data.metrics["total.elapsed_seconds"],
                                        run.data.metrics["total.fit_seconds"])
                for key in ["accuracy", "macro_f1", "balanced_accuracy", "fit_seconds", "elapsed_seconds"]:
                    history = client.get_metric_history(run.info.run_id, f"fold.{key}")
                    self.assertEqual(sorted(m.step for m in history), [1, 2, 3, 4, 5])
                self.assertEqual({a.path for a in client.list_artifacts(run.info.run_id)},
                                 {"versions.json", "confusion_matrix.json"})

            def interrupt(*args, on_fold):
                on_fold(1, {"accuracy": .5, "fit_seconds": .01})
                raise KeyboardInterrupt

            with patch.object(train, "evaluate", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
                train.train(db, store, models=("catboost",))
            killed = [r for r in client.search_runs([experiment]) if r.info.status == "KILLED"]
            self.assertEqual(len(killed), 1)
            self.assertEqual(killed[0].data.metrics["completed_folds"], 1)
            self.assertEqual(killed[0].data.metrics["fold.accuracy"], .5)
            self.assertNotIn("mean.accuracy", killed[0].data.metrics)
