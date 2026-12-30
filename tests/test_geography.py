"""Region isolation, unequal-size scoring and a disposable five-pipeline study."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from src.pump_it_up import train
from src.pump_it_up.baseline import LABELS, development_folds, scores
from src.pump_it_up.eda import SEED
from src.pump_it_up.geography import CONFIGURATIONS, pooled_scores, region_folds
from test_eda import synthetic_database
from test_features import example


class RegionTests(unittest.TestCase):
    def test_isolation_and_repeatability(self):
        names = pd.Series(np.repeat([" A ", "a", "B", "C", "D", "E", "F", "G"], [11, 6, 12, 14, 8, 16, 5, 6]))
        labels = pd.Series(list(LABELS) * 26)
        ordinary = development_folds(labels)
        folds, audit = region_folds(labels, names)
        self.assertEqual(len(folds), 5)
        self.assertEqual(audit["region_count"], 7)
        self.assertEqual(region_folds(labels, names)[1], audit)
        self.assertEqual(audit["development"]["counts"], [26] * 3)
        seen = []
        sizes = set()
        for (train_idx, valid), item in zip(folds, audit["folds"], strict=True):
            groups = names.str.strip().str.lower()
            self.assertTrue(set(groups.iloc[train_idx]).isdisjoint(groups.iloc[valid]))
            self.assertEqual(item["overlap"], 0)
            self.assertEqual(item["validation"]["size"], len(valid))
            self.assertEqual(item["train"]["size"], len(train_idx))
            self.assertEqual(item["validation"]["counts"], [sum(labels.iloc[valid] == c) for c in LABELS])
            self.assertAlmostEqual(sum(item["validation"]["shares"]), 1)
            seen.extend(valid)
            sizes.add(len(valid))
        self.assertGreater(len(sizes), 1)
        self.assertEqual(sorted(seen), list(range(len(labels))))
        self.assertEqual(sorted(r for f in audit["folds"] for r in f["validation_regions"]), list(range(7)))
        for first, second in zip(ordinary, development_folds(labels), strict=True):
            np.testing.assert_array_equal(first[1], second[1])

    def test_reject_invalid_groups_and_overlaps(self):
        y = pd.Series(list(LABELS) * 10)
        values = pd.Series([str(i // 3) for i in range(len(y))])
        for bad in [values.iloc[::-1], values.mask(values.index == 2, None),
                    values.mask(values.index == 2, "  "), pd.Series(["x"] * len(y))]:
            with self.assertRaises(ValueError):
                region_folds(y, bad)
        # One region split across both sides must be detected even when rows differ.
        with patch.object(StratifiedGroupKFold, "split", return_value=[
            (np.arange(1, len(y)), np.array([0]))
        ]), self.assertRaisesRegex(ValueError, "region"):
            region_folds(y, values)

    def test_unequal_pooled_scores(self):
        actual = np.array(list(LABELS) * 6)
        predicted = actual.copy()
        predicted[:3] = np.roll(actual[:3], 1)
        matrix = confusion_matrix(actual, predicted, labels=LABELS)
        pooled = pooled_scores(matrix)
        for key, score in scores(actual, predicted).items():
            self.assertAlmostEqual(pooled[key], score)
        self.assertAlmostEqual(pooled["accuracy"], 15 / 18)
        equal_fold_mean = np.mean([scores(actual[v], predicted[v])["accuracy"]
                                   for v in np.split(np.arange(18), [3, 6, 9, 12])])
        self.assertAlmostEqual(equal_fold_mean, .8)
        self.assertNotAlmostEqual(equal_fold_mean, pooled["accuracy"])

    def test_secondary_runs_and_matched_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "regions.duckdb"
            synthetic_database(db)
            rows = pd.concat([example()] * 10, ignore_index=True)
            rows["id"] = rows.index.astype(str)
            rows["region"] = ["private-zone-" + str(i // 16) for i in rows.index]
            rows["longitude"] = 30 + rows.index // 16
            rows["population"] = (rows.index * 7) % 17
            with duckdb.connect(str(db)) as con:
                con.execute("DROP VIEW analytics.stg_test_features")
                con.register("sites", rows)
                con.execute("CREATE TABLE analytics.sites AS SELECT * FROM sites")
                con.execute("CREATE OR REPLACE VIEW analytics.train AS SELECT * FROM analytics.sites")
            store = root / "tracking"
            config = train.metadata(train.DEFAULT_MODELS)
            config["dirty_tree"] = False
            with patch.object(train, "metadata", side_effect=lambda models: config.copy()):
                train.train(db, store, groups=("normalize", "spatial"))
                client, original = train.local_client(store)
                control = client.search_runs([original], order_by=["start_time ASC"])[0].info.run_id
                with self.assertRaisesRegex(ValueError, "matched stratified"):
                    train.train(db, store, geographic=True, reference_run=control)
                for trial in ("pair", "interactions"):
                    train.train(db, store, comparison=trial, reference_run=control)
                train.train(db, store, geographic=True, reference_run=control)
            self.assertEqual(len(client.search_runs([original])), 5)
            experiment = client.get_experiment_by_name(train.EXPERIMENT + "-geographic")
            runs = client.search_runs([experiment.experiment_id], order_by=["start_time ASC"])
            self.assertEqual(len(runs), 5)
            assignments = []
            for run, groups in zip(runs, CONFIGURATIONS, strict=True):
                params = run.data.params
                self.assertEqual(run.info.status, "FINISHED")
                self.assertEqual(params["group_column"], "region")
                self.assertEqual(params["cv"], "StratifiedGroupKFold(5, shuffle=True)")
                self.assertEqual(params["seed"], str(SEED))
                self.assertEqual(params["feature_groups"], ",".join(groups) or "reference")
                previous = client.get_run(params["stratified_run"])
                self.assertEqual(previous.data.params["feature_groups"], params["feature_groups"])
                self.assertEqual(previous.data.params["cv"], "StratifiedKFold(5, shuffle=True)")
                self.assertEqual(params["reference_run"], runs[0].info.run_id)
                self.assertEqual(params["num_leaves"], "31")
                self.assertEqual(params["n_estimators"], "100")
                self.assertGreater(run.data.metrics["total.fit_seconds"], 0)
                self.assertGreater(run.data.metrics["total.elapsed_seconds"], 0)
                path = client.download_artifacts(run.info.run_id, "region_folds.json", str(root))
                assignments.append(Path(path).read_text())
                self.assertNotIn("private-zone-", assignments[-1])
                report = json.loads(assignments[-1])
                matrix = json.loads(Path(client.download_artifacts(
                    run.info.run_id, "confusion_matrix.json", str(root))).read_text())["counts"]
                self.assertEqual(sum(map(sum, matrix)), 128)
                self.assertEqual(report["development"]["size"], 128)
                self.assertTrue(all(f["overlap"] == 0 for f in report["folds"]))
                def steps(metric):
                    return {m.step: m.value for m in client.get_metric_history(run.info.run_id, "fold."+metric)}
                weights = steps("validation_size")
                acc = steps("accuracy")
                self.assertEqual(sum(weights.values()), 128)
                self.assertAlmostEqual(run.data.metrics["mean.accuracy"], np.mean(list(acc.values())))
                self.assertAlmostEqual(run.data.metrics["pooled.accuracy"],
                                       sum(weights[k]*acc[k] for k in acc) / 128)
                self.assertAlmostEqual(run.data.metrics["shift.mean_accuracy_pp"],
                                       100 * (run.data.metrics["mean.accuracy"] - previous.data.metrics["mean.accuracy"]))
                self.assertFalse(any("shift." in k for k in previous.data.metrics))
                if groups:
                    self.assertEqual(len(steps("delta_accuracy_pp")), 5)
                    for step, value in steps("delta_accuracy_pp").items():
                        self.assertAlmostEqual(value, 100 * (acc[step] - reference_steps[step]))
                else:
                    reference_steps = acc
                    self.assertFalse(any("delta_" in k for k in run.data.metrics))
            self.assertEqual(len(set(assignments)), 1)
