"""Atomically refresh private DuckDB tables from official CSV files."""

import argparse
import csv
from pathlib import Path

import duckdb

INPUTS = {
    "train_features": "train_features.csv",
    "train_labels": "train_labels.csv",
    "test_features": "test_features.csv",
    "submission_template": "submission_format.csv",
}


def load_table(con, table, path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream), [])
    names = {name.lower() for name in columns}
    if "id" not in columns or len(names) != len(columns) or "" in names:
        raise ValueError(f"{table} requires distinct named columns including id")
    if table in ("train_labels", "submission_template"):
        if columns != ["id", "status_group"]:
            raise ValueError(f"Unexpected {table} schema")
    elif "status_group" in names or len(columns) < 2:
        raise ValueError(f"Invalid predictors in {table}")

    # Only internal table constants enter SQL. Bind file paths as values.
    con.execute(
        f"CREATE OR REPLACE TABLE raw.{table} AS "
        "SELECT * FROM read_csv(?, header=true, all_varchar=true, "
        "delim=',', strict_mode=true)",
        [str(path)],
    )
    count, distinct_ids, invalid = con.execute(
        f"SELECT count(*), count(DISTINCT id), "
        f"count(*) FILTER (WHERE NOT regexp_full_match(id, '[0-9]+')) "
        f"FROM raw.{table}"
    ).fetchone()
    if not count or count != distinct_ids or invalid:
        raise ValueError(f"{table} requires nonempty, unique numeric IDs")
    return set(columns)


def ingest(directory: Path, database: Path):
    database.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(database)) as con:
        con.execute("BEGIN")
        con.execute("CREATE SCHEMA IF NOT EXISTS raw")
        schemas = {
            table: load_table(con, table, directory / filename)
            for table, filename in INPUTS.items()
        }
        if schemas["train_features"] != schemas["test_features"]:
            raise ValueError("Train and test feature columns differ")
        for left, right in [
            ("train_features", "train_labels"),
            ("test_features", "submission_template"),
        ]:
            if con.execute(
                f"SELECT 1 FROM raw.{left} a FULL JOIN raw.{right} b USING (id) "
                "WHERE a.id IS NULL OR b.id IS NULL LIMIT 1"
            ).fetchone():
                raise ValueError(f"ID mismatch between {left} and {right}")
        if con.execute(
            "SELECT 1 FROM raw.train_features JOIN raw.test_features USING (id) LIMIT 1"
        ).fetchone():
            raise ValueError("Train and test IDs overlap")
        if con.execute(
            "SELECT 1 FROM raw.train_labels WHERE status_group IS NULL OR "
            "status_group NOT IN ('functional', 'functional needs repair', 'non functional')"
        ).fetchone():
            raise ValueError("Missing or unknown training label")
        con.execute("COMMIT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    ingest(args.input_dir, Path("data/derived/pumps.duckdb"))
