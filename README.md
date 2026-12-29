# Pump it Up

Predict the operating condition of Tanzanian water points for DrivenData’s
[Pump it Up competition](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/).
Each prediction assigns one `status_group` label to a water point.

- `functional`
- `functional needs repair`
- `non functional`

The competition scores classification accuracy, the fraction of correct
predictions. Track per-class recall and a confusion matrix alongside accuracy
to see which conditions the model misses.

## Getting started

The first increment implements CSV validation and local analytical storage.
For local development with Python 3.13 on macOS or Linux, run these commands
from the repository root.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

The pins cover direct dependencies. Record the resolved environment with each
experiment so that indirect dependency versions can also be reproduced.

Keep the official training features, labels, test features and submission
template in the local `data/` directory. Use only competition files and keep
the originals private and unchanged.

## Local ingestion

Run `make test` to exercise the loader with synthetic CSVs in temporary
directories. For a private run, use these local filenames under `data/`.
Copy the originals if necessary to preserve their original names.

| File | DuckDB table |
| --- | --- |
| train_features.csv | raw.train_features |
| train_labels.csv | raw.train_labels |
| test_features.csv | raw.test_features |
| submission_format.csv | raw.submission_template |

`make ingest` rebuilds all four tables in `data/derived/pumps.duckdb`.
It checks unique numeric IDs, matching feature schemas, exact ID coverage
for each pair, disjoint train and test keys and valid training classes.
The template supplies ordering and placeholder values only. A failed
refresh rolls back all table changes. DuckDB provides local SQL access
without a server. Reading fields as strings defers type decisions to
explicit SQL casts and preserves codes with leading zeros.

## Architecture and delivery plan

1. **Storage and validation (implemented).** Python checks the input contract
   before publishing a local snapshot. Make provides one command per stage
   so notebooks and automation can use the same entry points.
2. **SQL transformations (next).** Use dbt Core and dbt-duckdb against the
   same file. Build typed staging views and deterministic row-level features.
   Run `dbt build` through a planned `make transform` target to check key
   uniqueness, nulls, relationships and label values after transformation.
   Preserve template order with an explicit row index before any joins.
   Keep labels separate. Fit imputation, scaling, category vocabularies,
   frequency features and feature selection inside each training fold.
3. **Local tracking (with baseline).** A future `make train` target will
   record each experiment in MLflow using local SQLite and artifact storage
   under `data/derived/`. Compare fold metrics with the Git revision,
   environment, seed and hyperparameters that produced them. Keep fitted
   models private and write predictions only to `submissions/`.

For CI, start with a GitHub Actions pull request job on Python 3.13.
Run Ruff lint and format checks through a planned `make lint` target and
run `make test`. Extend the job with dbt checks on synthetic tables when
SQL models exist. Temporary fixtures let contributors verify the pipeline
without competition access. Keep databases, run logs and predictions out
of Git and CI artifacts.

## Modeling roadmap

1. **Split labeled rows.** Reserve a stratified 20% holdout
   with seed 42 for a final check before exploring the development set.
2. **Explore the development set.** Use `notebooks/` to examine class balance,
   missing values, categorical cardinality and possible duplicate records.
   Keep related records together across splits if duplicates could leak.
3. **Establish a baseline.** Compare a majority-class predictor with logistic
   regression on the same five stratified folds shuffled with seed 42.
   Fit numeric median imputation and scaling plus categorical missing-value
   handling and one-hot encoding inside each fold. Ignore unseen categories
   during transformation so validation can handle new values.
4. **Improve and evaluate.** Compare tree ensembles and feature changes using
   mean accuracy and fold variation. Check geographic generalization by
   holding out regions. Evaluate the selected pipeline once on the holdout.
5. **Prepare predictions.** Refit the selected pipeline on all labeled rows.
   Match predictions by ID to the official template, verify its order and
   schema, and save the result locally in `submissions/`.
