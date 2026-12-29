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

## Comparing baselines

After package and private training approval, activate the project environment
and run from the root against the same snapshot used for EDA.

```sh
source .venv/bin/activate
make test
make train
make mlflow-ui
```

Open [the local dashboard](http://127.0.0.1:5050) and select
`water-point-baselines`. By default `make train` runs `majority` and `logistic`.
To run only the three additional candidates after approval, use

```sh
make train MODELS="logistic_balanced forest forest_balanced"
```

The same selection works with `python -m src.pump_it_up.train --models`
followed by space-separated candidate names. Supply each name once.
Each selected model gets its own run. The client writes directly to SQLite at `data/derived/mlflow/tracking.db`
and a local `artifacts/` directory beside it. Training runs independently of
the dashboard. Use the same checkout path because MLflow stores absolute
artifact URIs. The UI binds to loopback and serves local experiments only.

### What gets compared

[Training](src/pump_it_up/train.py) reuses the EDA ID split with seed 42, reads
only the training keys and labels for stratification, and filters by development
ID before retrieving predictors. It skips the separate EDA scan of test casts.
Each model sees the same five shuffled, stratified development folds, also
seeded with 42. Every fold gets a fresh clone of the entire pipeline.
The holdout remains reserved for one evaluation after model selection.

[All pipelines](src/pump_it_up/baseline.py) exclude the ID and label. The
majority classifier establishes the accuracy available from class frequencies
alone. Multinomial logistic regression uses L2 regularization, LBFGS, C=1
and a 1,000-iteration cap. The three-class objective follows from the solver
and the label count. The comparison uses the same preprocessing for every model,
so majority fit times include transformation costs.

- Fit numeric medians and standardization on the training fold. Keep observed
  zeroes and placeholder strings because their meaning varies by field.
- Treat text, nullable booleans and the full ISO recording date as categories.
  Use an explicit missing level and sparse one-hot encoding. An unseen level
  produces zeros in that field's block. Exact dates may capture survey
  campaigns. They cannot extrapolate a time trend. Construction year stays
  numeric, including its zero marker. These choices give a starting point for
  later controlled comparisons.

### Controlled comparisons

`logistic_balanced` clones the original logistic estimator and changes only
`class_weight`. The two forests use 100 trees, a square-root feature sample
per split, seed 42 and one worker. `forest_balanced` changes the same single
parameter relative to `forest`. In each balanced fit scikit-learn computes
inverse-frequency weights from that fold's training labels. Validation metrics
remain unweighted. No rows are resampled to rebalance labels.

Each candidate uses the shared sparse pipeline. One worker bounds parallel
tree construction on the Intel Mac. Folds run sequentially and release their
fitted trees after scoring. Fully grown trees can still consume substantial
memory on high-cardinality data. `total.fit_seconds` includes preprocessing
and excludes prediction and tracking overhead. `total.fit_warnings` counts
captured fit warnings, including convergence warnings.

Compare only finished clean runs on the same snapshot with matching sort,
partition, CV settings, seed and preprocessing. Align `fold.accuracy` by
MLflow step 1–5. Subtract the corresponding clean logistic accuracy from
each candidate accuracy and multiply by 100 for percentage points. Check
repair precision alongside recall to quantify false repair alerts.
Keep geographic splits in a separate comparison.

### Reading a run

Start with `mean.accuracy` and inspect the paired `fold.accuracy` histories.
Means give each fold equal weight. Standard deviations use all five folds
(ddof 0) and describe their spread. Also compare macro F1, balanced accuracy,
precision and recall by class. Undefined precision is scored as zero.
The confusion matrix sums validation counts across folds with true labels
in rows and predicted labels in columns. A majority rule can score well on
accuracy while missing every repair case. Check repair recall to see whether
a candidate fixes that failure. Review fit seconds and convergence warnings
before interpreting optimization results.

Each run records the command, Git revision and working tree state, Python,
package versions, estimator settings, preprocessing, split and seed. Explicit
logging limits the two artifacts to package versions and the aggregate matrix.
No fitted pipeline, inputs, individual predictions or holdout summaries are saved.

### Development results

The approved run used 47,520 development rows and 39 predictors. The figures
below show mean ± population standard deviation across five validation folds.
All scores are fractions. Fit time includes preprocessing.

| Candidate | Accuracy | Macro F1 | Balanced accuracy | Fit seconds per fold |
| --- | --- | --- | --- | --- |
| Most frequent | 0.54308 ± 0.00005 | 0.23463 ± 0.00001 | 0.33333 ± 0.00000 | 2.29 ± 0.47 |
| Logistic | 0.78512 ± 0.00422 | 0.66005 ± 0.00693 | 0.63649 ± 0.00636 | 37.68 ± 6.57 |

| Class | Majority precision / recall | Logistic precision / recall |
| --- | --- | --- |
| Functional | 0.543 / 1.000 | 0.786 / 0.877 |
| Functional needs repair | 0.000 / 0.000 | 0.551 / 0.282 |
| Non functional | 0.000 / 0.000 | 0.809 / 0.750 |

Logistic regression gained 24.20 percentage points of accuracy. It correctly
identified 975 of 3,454 repair cases and classified 1,858 as functional.
Neither run issued a convergence warning. Class imbalance and site clustering
limit what random-fold accuracy tells us about maintenance triage.
The holdout remains sealed. These runs used the staged implementation on
parent revision `2945184`, recorded as a dirty tree in MLflow.

Use `make mlflow-ui MLFLOW_PORT=5051` if port 5050 is busy.

## Next experiments

Compare future candidates on the same development folds. Separately test
generalization to unseen regions with geographic groups kept together. Compare
models within that grouped protocol because it changes the prediction task.
Consider fold-local rare-level handling if sparse one-hot encoding is expensive.

For CI, start with a GitHub Actions pull request job on Python 3.13.
Run Ruff lint and format checks through a planned `make lint` target and
run `make test`. The synthetic build runs as part of the test suite. Temporary fixtures let contributors verify the pipeline
without competition access. Keep databases, run logs and predictions out
of Git and CI artifacts.

## Final evaluation

Evaluate the selected pipeline once on the sealed holdout. After approval,
refit on the full labeled set and validate the submission against the template
before exporting predictions under `submissions/`.
