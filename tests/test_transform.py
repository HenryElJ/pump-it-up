"""Exercise the same Make target as a private build, using an isolated database."""

import csv
import os
import subprocess

import duckdb

from src.pump_it_up.ingest import INPUTS, ingest
from test_ingest import SyntheticInputs

COLUMNS = """id amount_tsh date_recorded funder gps_height installer longitude latitude
wpt_name num_private basin subvillage region region_code district_code lga ward
population public_meeting recorded_by scheme_management scheme_name permit
construction_year extraction_type extraction_type_group extraction_type_class
management management_group payment payment_type water_quality quality_group
quantity quantity_group source source_type source_class waterpoint_type
waterpoint_type_group""".split()


class TransformTests(SyntheticInputs):
    def test_build(self):
        for table, ids in [("train_features", ["1", "2"]), ("test_features", ["3"])]:
            with (self.root / INPUTS[table]).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                for key in ids:
                    writer.writerow(dict(
                        id=key, date_recorded="2020-06-01", waterpoint_type="tap",
                        region_code="01", permit="True", longitude="35.5",
                        population="10" if key == "1" else "",
                    ))
        ingest(self.root, self.db)
        env = dict(os.environ, PUMPS_DB=str(self.db),
                   DBT_TARGET_PATH=str(self.root / "target"),
                   DBT_LOG_PATH=str(self.root / "logs"))
        subprocess.run(["make", "transform"], env=env, check=True)
        with duckdb.connect(str(self.db), read_only=True) as con:
            rows = con.execute(
                "SELECT id, population, region_code, permit, water_point_type, "
                "status_group FROM analytics.train ORDER BY id"
            ).fetchall()
            self.assertEqual(rows, [
                ("1", 10, "01", True, "tap", "non functional"),
                ("2", None, "01", True, "tap", "functional"),
            ])
            result = con.execute("SELECT * FROM analytics.test_features")
            self.assertNotIn("status_group", [col[0] for col in result.description])
            self.assertEqual([row[0] for row in result.fetchall()], ["3"])
