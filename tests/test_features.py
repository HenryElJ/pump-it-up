"""Development comparison tests with no project snapshots or persistent stores."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.pump_it_up import train
from src.pump_it_up.baseline import LABELS, predictors
from src.pump_it_up.boosting import lightgbm, native_pipeline
from src.pump_it_up.eda import TARGET
from src.pump_it_up.features import GROUPS, TEXT, WaterPointFeatures
from test_eda import synthetic_database
from test_transform import COLUMNS


def example():
    columns = [
        {"wpt_name": "water_point_name", "waterpoint_type": "water_point_type",
         "waterpoint_type_group": "water_point_type_group"}.get(c, c)
        for c in COLUMNS
    ]
    frame = pd.DataFrame("sample", index=range(16), columns=columns)
    frame["id"] = frame.index.astype(str)
    frame[TARGET] = [*LABELS] * 5 + [LABELS[0]]
    frame["date_recorded"] = "2012-06-01"
    frame["construction_year"] = pd.Series([2000] * 16, dtype="Int32")
    frame["longitude"] = 35.25
    frame["latitude"] = -6.75
    frame["population"] = 100
    frame["gps_height"] = 0
    frame["amount_tsh"] = 0.
    frame["num_private"] = "0"
    frame["permit"] = pd.Series([True, None] * 8, dtype="boolean")
    frame["installer"] = ["team"] * 10 + ["few"] * 4 + [None, "exclusive"]
    return frame


class FeatureTests(unittest.TestCase):
    def test_year_date_and_nulls(self):
        frame = example()
        frame.loc[:6, "construction_year"] = [1900, 0, pd.NA, 2013, 1899, 2010, 2010]
        frame.loc[5:6, "date_recorded"] = ["2012-02-31", None]
        original = frame.copy()
        result = WaterPointFeatures(("construction", "calendar")).fit_transform(frame)
        self.assertEqual(result.age_at_recording.iloc[0], 112)
        self.assertTrue(result.age_at_recording.iloc[1:7].isna().all())
        self.assertTrue(result.construction_missing.iloc[1:3].all())
        self.assertTrue(result.construction_invalid.iloc[3:5].all())
        self.assertTrue(result.recorded_missing.iloc[5:7].all())
        self.assertTrue(result.recorded_year.iloc[5:7].isna().all())
        self.assertNotIn("date_recorded", result)
        pd.testing.assert_frame_equal(frame, original)

    def test_coordinates_zeros_and_schema(self):
        frame = example()
        frame.loc[:3, "longitude"] = [0, 200, np.nan, 35.25]
        frame.loc[3, "latitude"] = 0
        frame.loc[1, "population"] = 0
        frame.loc[2, "population"] = np.nan
        transformer = WaterPointFeatures(("spatial", "zeros")).fit(frame.iloc[:10])
        result = transformer.transform(frame[frame.columns[::-1]])
        self.assertTrue(result.index.equals(frame.index))
        self.assertTrue(result.grid_cell.iloc[:4].isna().all())
        self.assertTrue(result.coordinate_flag.iloc[:4].all())
        self.assertEqual(result.grid_cell.iloc[4], "141/-27")
        self.assertTrue(result.amount_tsh_zero.all())
        self.assertTrue(result.amount_tsh.eq(0).all())
        self.assertTrue(result.population_zero.iloc[1])
        self.assertFalse(result.population_zero.iloc[2])
        self.assertTrue(result.population_missing.iloc[2])
        self.assertNotIn("id", result)
        self.assertNotIn(TARGET, result)
        with self.assertRaisesRegex(ValueError, "schema"):
            transformer.transform(frame.drop(columns="region"))

    def test_fold_vocabularies_and_frequencies(self):
        frame = example()
        frame.loc[0, "funder"] = "  PuMp   Works "
        frame.loc[1, "funder"] = "  "
        transform = WaterPointFeatures(("normalize", "frequency", "rare"))
        train_rows = frame.iloc[:15]
        encoded = transform.fit_transform(train_rows)
        self.assertEqual(encoded.installer.iloc[0], "team")
        self.assertEqual(encoded.installer.iloc[12], "__RARE__")
        self.assertTrue(pd.isna(encoded.installer.iloc[14]))
        self.assertTrue(pd.isna(encoded.installer_frequency.iloc[14]))
        self.assertAlmostEqual(encoded.installer_frequency.iloc[0], 10 / 15)
        self.assertEqual(transform.counts_["funder"]["pump works"], 1)
        self.assertTrue(pd.isna(encoded.funder.iloc[1]))
        validation = pd.concat([frame.iloc[-1:]] * 20, ignore_index=True)
        unseen = transform.transform(validation)
        self.assertTrue(unseen.installer_frequency.eq(0).all())
        self.assertNotIn("exclusive", transform.counts_["installer"])
        self.assertEqual(encoded.columns.tolist(), unseen.columns.tolist())
        self.assertEqual(len(transform.counts_), len(TEXT))
        other = clone(transform).fit(validation)
        self.assertNotIn("team", other.counts_["installer"])
        self.assertNotIn("exclusive", transform.counts_["installer"])

    def test_native_pipeline_parity_and_schema(self):
        raw = example()
        x = predictors(raw)
        y = raw[TARGET]
        for group in [None, (), *((g,) for g in GROUPS), tuple(GROUPS[:-1])]:
            with self.subTest(group=group):
                model = native_pipeline("lightgbm", x, lightgbm(), groups=group)
                transformed = model[:-1].fit_transform(x.iloc[:-1], y.iloc[:-1])
                valid = model[:-1].transform(x.iloc[-1:])
                self.assertEqual(list(transformed), list(valid))
                self.assertTrue(transformed.dtypes.equals(valid.dtypes))
                if group is None:
                    reference = transformed
                if group == ():
                    pd.testing.assert_frame_equal(reference, transformed)
                if group == ("no_quantity",):
                    self.assertTrue({"quantity", "quantity_group", "amount_tsh"}.isdisjoint(valid))
                if group == ("rare",):
                    self.assertEqual(valid.installer.iloc[0], "__RARE__")
                if group == ("frequency",):
                    self.assertEqual(valid.installer_frequency.iloc[0], 0)
                    self.assertTrue(valid.installer.isna().all())

    def test_screen_and_paired_tracking(self):
        outcomes = pd.DataFrame({
            "delta_accuracy_pp": [1, 1, 1, 0, -1],
            "delta_macro_f1_pp": [0.] * 5,
            "delta_recall_functional_needs_repair_pp": [0.] * 5,
        })
        self.assertTrue(train.qualifies(outcomes))
        for key in outcomes:
            self.assertFalse(train.qualifies(outcomes.assign(**{key: -1})))
        self.assertFalse(train.qualifies(outcomes.assign(delta_accuracy_pp=[5, 5, 0, 0, 0])))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "synthetic.duckdb"
            synthetic_database(db)
            with duckdb.connect(str(db)) as con:
                con.execute("DROP VIEW analytics.stg_test_features")
            store = root / "tracking"
            with patch.object(train, "qualifies", return_value=True):
                train.train(db, store, groups=("construction", "calendar", "no_quantity"), combine=True)
            client, experiment = train.local_client(store)
            runs = client.search_runs([experiment], order_by=["start_time ASC"])
            self.assertEqual([r.data.params["feature_groups"] for r in runs],
                             ["reference", "construction", "calendar", "no_quantity", "construction,calendar"])
            first = runs[0]
            for run in runs:
                self.assertEqual(run.info.status, "FINISHED")
                self.assertEqual(run.data.params["reference_run"], first.info.run_id)
                self.assertEqual(run.data.params["num_leaves"], "31")
                self.assertEqual(run.data.params["n_estimators"], "100")
                self.assertEqual(run.data.metrics["completed_folds"], 5)
                self.assertGreater(run.data.metrics["mean.feature_count"], 0)
                self.assertGreater(run.data.metrics["total.fit_seconds"], 0)
                if run is first:
                    continue
                def history(item, key):
                    return {m.step: m.value for m in client.get_metric_history(item.info.run_id, "fold." + key)}

                for key in ("accuracy", "macro_f1", "balanced_accuracy", "recall_functional_needs_repair"):
                    base = history(first, key)
                    trial = history(run, key)
                    delta = history(run, "delta_" + key + "_pp")
                    self.assertEqual(sorted(delta), [1, 2, 3, 4, 5])
                    for step in delta:
                        self.assertAlmostEqual(delta[step], 100 * (trial[step] - base[step]))

    def test_named_comparisons_reuse_the_control(self):
        expected = {
            "pair": ("normalize", "spatial"),
            "interactions": ("normalize", "spatial", "interactions"),
            "construction": ("normalize", "spatial", "construction"),
        }
        self.assertEqual(train.COMPARISONS, expected)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "folds.duckdb"
            synthetic_database(db)
            rows = pd.concat([example()] * 6, ignore_index=True)
            rows["id"] = rows.index.astype(str)
            with duckdb.connect(str(db)) as con:
                con.execute("DROP VIEW analytics.stg_test_features")
                con.register("rows_fixture", rows)
                con.execute("CREATE TABLE analytics.full_fixture AS SELECT * FROM rows_fixture")
                con.execute("CREATE OR REPLACE VIEW analytics.train AS SELECT * FROM analytics.full_fixture")
            store = root / "tracking"
            metadata = train.metadata(train.DEFAULT_MODELS)
            metadata["dirty_tree"] = False  # Simulate a clean checkout in the disposable store.
            with patch.object(train, "metadata", return_value=metadata.copy()):
                train.train(db, store, groups=("construction",))
            client, experiment = train.local_client(store)
            original = client.search_runs([experiment], order_by=["start_time ASC"])
            reference = original[0]
            key = reference.info.run_id
            with self.assertRaisesRegex(ValueError, "reference"):
                train.train(db, store, comparison="pair", reference_run=original[1].info.run_id)
            with patch.object(train, "metadata", return_value={**metadata, "seed": 133}):
                with self.assertRaisesRegex(ValueError, "seed"):
                    train.train(db, store, comparison="pair", reference_run=key)
            with patch.object(train, "metadata", side_effect=lambda models: metadata.copy()):
                for name in expected:
                    train.train(db, store, comparison=name, reference_run=key)
            runs = client.search_runs([experiment], order_by=["start_time ASC"])
            self.assertEqual(len(runs), 5)
            for item, groups in zip(runs[2:], expected.values(), strict=True):
                self.assertEqual(item.info.status, "FINISHED")
                self.assertEqual(item.data.params["feature_groups"], ",".join(groups))
                self.assertEqual(item.data.params["reference_run"], key)
                self.assertEqual(item.data.metrics["completed_folds"], 5)
                for metric in ("accuracy", "macro_f1", "balanced_accuracy", "recall_functional_needs_repair"):
                    def values(run, column):
                        return {v.step: v.value for v in client.get_metric_history(run.info.run_id, "fold." + column)}
                    diffs = values(item, "delta_" + metric + "_pp")
                    trial = values(item, metric)
                    base = values(reference, metric)
                    for step in range(1, 6):
                        self.assertAlmostEqual(diffs[step], 100 * (trial[step] - base[step]))
