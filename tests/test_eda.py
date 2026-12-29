import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from src.pump_it_up import eda


def synthetic_database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE SCHEMA analytics")
        con.execute("""
            CREATE TABLE analytics.synthetic AS
            SELECT i::VARCHAR AS id,
                ['functional', 'functional needs repair', 'non functional'][1+i%3]
                    AS status_group,
                (i%7)::INTEGER AS population, i%10 AS gps_height,
                i%4 AS amount_tsh, 32+i%5 AS longitude, -5-i%3 AS latitude,
                DATE '2012-01-01' + i::INTEGER AS date_recorded,
                (CASE WHEN i%4=0 THEN 0 ELSE 1980+i%20 END)::INTEGER AS construction_year,
                'same' AS source_class, 'a' AS source, 'b' AS region, '01' AS region_code,
                'c' AS extraction_type, 'd' AS extraction_type_group,
                'e' AS water_quality, 'f' AS quality_group,
                'g' AS payment, 'h' AS payment_type, 'tap' AS water_point_type,
                'i' AS quantity, 'j' AS quantity_group
            FROM range(150) t(i)
        """)
        con.execute("CREATE VIEW analytics.train AS SELECT * FROM analytics.synthetic")
        con.execute("""
            CREATE VIEW analytics.stg_train_features AS
            SELECT * EXCLUDE(status_group) FROM analytics.train
        """)
        con.execute("""
            CREATE VIEW analytics.stg_test_features AS
            SELECT '151' AS id, cast('10' AS INTEGER) AS population
        """)


class ExplorationTests(unittest.TestCase):
    def test_split_and_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.duckdb"
            synthetic_database(path)
            with duckdb.connect(str(path), read_only=True) as con:
                keys = con.sql("SELECT id, status_group FROM analytics.train").df()
            development, reserved = eda.split_ids(keys.iloc[::-1])
            self.assertTrue(set(development).isdisjoint(reserved))
            self.assertEqual(set(development) | set(reserved), set(keys.id))
            frame = eda.load_development(path)
            self.assertEqual(frame.index.tolist(), sorted(development))
            self.assertEqual(frame.status_group.value_counts().tolist(), [40, 40, 40])
            with self.assertRaises(ValueError):
                eda.split_ids(pd.concat([keys, keys]))

    def test_lazy_cast_failure(self):
        with duckdb.connect() as con:
            con.execute("CREATE SCHEMA analytics")
            con.execute("CREATE VIEW analytics.stg_train_features AS SELECT 1 AS id")
            con.execute("""
                CREATE VIEW analytics.stg_test_features AS
                SELECT 2 AS id, cast(value AS INTEGER) AS late_column
                FROM (VALUES ('1'), ('bad')) t(value)
            """)
            self.assertEqual(con.sql("SELECT count(*) FROM analytics.stg_test_features").fetchone(), (2,))
            with self.assertRaisesRegex(ValueError, "stg_test_features"):
                eda.check_casts(con)

    def test_diagnostics(self):
        frame = pd.DataFrame({
            "code": [" unknown ", None, "a", "a", "a"],
            "group": ["x", "x", "x", "y", "y"],
            "population": pd.Series([0, 0, 0, 1, 200], dtype="Int32"),
            "latitude": [-5, 0, None, -8, -9],
            "longitude": [35, 36, 34, 0, 33],
            "construction_year": [0, None, 1890, 2021, 1990],
            "date_recorded": pd.to_datetime(["2020-01-01"] * 5),
        })
        audit = eda.profile(frame)
        self.assertEqual(audit.loc["code", "possible_placeholders"], 1)
        self.assertEqual(audit.loc["code", "rare_rows_pct"], 80)
        self.assertEqual(audit.loc["population", "zeros"], 3)
        self.assertEqual(eda.numeric_summary(frame[["population"]]).loc["population", "outside_fences"], 1)
        self.assertEqual(eda.mapping_counts(frame, "code", "group")["left_to_many"], 1)
        self.assertEqual(eda.location_mask(frame).sum(), 2)
        self.assertEqual(eda.year_checks(frame)["built after recording"], 1)
