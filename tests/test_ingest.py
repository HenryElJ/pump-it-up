import tempfile
import unittest
from pathlib import Path

import duckdb

from src.pump_it_up.ingest import INPUTS, ingest


class SyntheticInputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "test.duckdb"
        self.write("train_features", "id,pump\n1,A\n2,B\n")
        self.write("train_labels", "id,status_group\n2,functional\n1,non functional\n")
        self.write("test_features", "id,pump\n3,C\n")
        self.write("submission_template", "id,status_group\n3,\n")

    def write(self, table, content):
        (self.root / INPUTS[table]).write_text(content, encoding="utf-8")


class IngestionTests(SyntheticInputs):
    def test_repeatable_refresh_and_rollback(self):
        ingest(self.root, self.db)
        ingest(self.root, self.db)
        self.write("train_features", "id,pump\n1,changed\n2,B\n")
        self.write("train_labels", "id,status_group\n1,unknown\n2,functional\n")
        with self.assertRaisesRegex(ValueError, "label"):
            ingest(self.root, self.db)
        with duckdb.connect(str(self.db), read_only=True) as con:
            rows = con.execute(
                "SELECT pump, status_group FROM raw.train_features "
                "JOIN raw.train_labels USING (id) ORDER BY id"
            ).fetchall()
        self.assertEqual(rows, [("A", "non functional"), ("B", "functional")])

    def test_invalid_inputs(self):
        for table, content in [
            ("train_features", "id,pump\n1,A\n1,B\n"),
            ("train_features", "id,pump\n,A\n2,B\n"),
            ("train_features", "id,status_group\n1,A\n2,B\n"),
            ("train_labels", "id,status_group\n1,functional\n2,\n"),
            ("train_labels", "id,status_group\n1,functional\n4,functional\n"),
            ("test_features", "id,other\n3,C\n"),
            ("submission_template", "id,status_group\n4,\n"),
        ]:
            with self.subTest(table=table, content=content):
                path = self.root / INPUTS[table]
                original = path.read_bytes()
                self.write(table, content)
                with self.assertRaises(ValueError):
                    ingest(self.root, self.db)
                path.write_bytes(original)
