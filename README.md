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

The pipeline validates CSVs, stores a local DuckDB snapshot and builds tested SQL views.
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

Run `make test` to exercise ingestion and dbt with synthetic CSVs in temporary
directories. For a private run, use these local filenames under `data/`.
Copy the originals if necessary to preserve their original names.

| File | DuckDB table |
| --- | --- |
| train_features.csv | raw.train_features |
| train_labels.csv | raw.train_labels |
| test_features.csv | raw.test_features |
| SubmissionFormat.csv | raw.submission_template |

`make ingest` rebuilds all four tables in `data/derived/pumps.duckdb`.
It checks unique numeric IDs, matching feature schemas, exact ID coverage
for each pair, disjoint train and test keys and valid training classes.
The template supplies ordering and placeholder values only. A failed
refresh rolls back all table changes. DuckDB provides local SQL access
without a server. Reading fields as strings defers type decisions to
explicit SQL casts and preserves codes with leading zeros.

## Transformations and quality checks

Run these commands from the repository root with the Python environment above.
Make uses the dbt Core executable alongside the selected Python interpreter
because a separate dbt Fusion executable may appear first on PATH.

| Command | Purpose |
| --- | --- |
| `make test` | Run Python tests and a full dbt build on isolated synthetic CSVs and a temporary DuckDB file. |
| `make ingest` | Load the four private inputs when authorized. |
| `make transform` | Run `dbt build` on the existing snapshot, creating views and running tests. |
| `make test-dbt` | Rerun data tests on existing views after a build. |

The project profile uses `data/derived/pumps.duckdb` by default. The synthetic
test overrides `PUMPS_DB` with an absolute temporary path. Keep the ingestion
and transformation steps sequential so DuckDB can release the writer lock.
The profile contains only local configuration. Git ignores dbt logs and compiled
output, database files and predictions.

### From raw tables to analytics views

- `analytics.stg_train_features` and `analytics.stg_test_features` share one
  SQL projection. It casts dates, coordinates, amounts, counts, years and
  booleans, and expands names such as `wpt_name` to `water_point_name`.
  IDs and administrative codes stay strings to preserve leading zeros.
  Strict casts surface malformed values. Missing values and zeroes remain
  available for later evaluation.
- `analytics.stg_train_labels` projects only the key and target.
  `analytics.train` joins it to training features by ID, so label file order
  has no effect. `analytics.test_features` exposes the unlabeled split.
  The submission template stays outside the feature pipeline. Restore its
  original order from the template when exporting predictions.
- dbt checks unique and non-null IDs, non-null accepted labels and matching
  training keys in both directions. SQL tests compare column names and types
  before and after staging, and match each view's count to its raw input.
  Views avoid duplicating data. Strict casts run when rows are queried.
- Exclude `id` and `status_group` from predictors. Fit imputation, scaling,
  encoding, frequency calculations and feature selection inside each
  cross-validation training fold to keep validation statistics out of fitting.

### Verification

On Intel macOS 14.8.9 with Python 3.13.3, DuckDB 1.5.5, dbt Core 1.12.3
and dbt-duckdb 1.11.0, `make test` passed six Python tests. The embedded
build created five views and passed all 16 dbt tests. Synthetic assertions
cover shuffled labels, missing population, a leading-zero code, boolean
conversion and target isolation. The private ingestion also succeeded.
The subsequent real-data dbt build created all five views and passed all 16 checks.

## Exploratory analysis

Open [the development notebook](notebooks/01_development_eda.ipynb) in
JupyterLab from the repository root with the approved project environment.

```sh
source .venv/bin/activate
make test
python -m jupyter lab notebooks/01_development_eda.ipynb
```

With private access approved, choose **Restart Kernel and Run All Cells**.
The notebook uses the existing snapshot at `data/derived/pumps.duckdb`
read-only. Close any writer first. It needs no ingestion refresh or external
downloads. Keep figures local, clear all outputs before saving for review,
and stage only the clean notebook. No derived dataset is written.

1. Force every staged train and test expression to evaluate with
   `count(COLUMNS(*))`. Row counts alone can skip strict casts. This is
   an integrity check only. Test values never enter the development frame.
2. Read only IDs and labels from `analytics.train`. Sort by string ID, then
   use scikit-learn stratification with seed 42 and a 20% holdout. Reuse
   `split_ids` in [eda.py](src/pump_it_up/eda.py) with the same snapshot
   and versions for the baseline. A changed ID set or labels can change
   membership. Only development keys join back to retrieve predictors.
3. Inspect aggregate distributions, candidate placeholders, rare levels,
   numeric tails, redundancy, class relationships, coarse geographic bins
   and date consistency. Thresholds highlight questions for validation.
   They do not change the stored inputs or fit a transformation.
4. Compare future candidates on identical development folds. Check whether
   repeated sites, survey dates or regional patterns inflate random-fold
   scores. Confirm predictors are available at prediction time. Keep learned
   processing inside folds and reserve the holdout for final evaluation.

The notebook ran from fresh kernels on a synthetic fixture and the authorized
private snapshot. Both staged cast checks passed. To reproduce the synthetic
checks alone, run `make test`. The EDA tests use temporary DuckDB views and
cover split stability, deferred invalid casts and summary functions.

## Next increments

Add local MLflow tracking with the baseline. A future `make train` target
will record fold metrics, Git revision, environment, seed and hyperparameters
in a local SQLite store under `data/derived/`. Keep fitted artifacts private
and write predictions only to `submissions/`.

For CI, start with a GitHub Actions pull request job on Python 3.13.
Run Ruff lint and format checks through a planned `make lint` target and
run `make test`. The synthetic build runs as part of the test suite. Temporary fixtures let contributors verify the pipeline
without competition access. Keep databases, run logs and predictions out
of Git and CI artifacts.

## Modeling roadmap

1. **Reuse the split.** Keep the stratified 20% holdout sealed for final evaluation.
2. **Design validation.** Check repeated records and spatial clusters within
   development before choosing grouping rules for cross-validation.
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
