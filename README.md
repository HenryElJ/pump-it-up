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
and the label count. The original five candidates share the following
preprocessing, so majority fit times include transformation costs.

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

### Controlled development results

The four finished runs below used clean revisions `9de2ce1` (original baselines)
and `0d10e65` (new candidates). They share the same 47,520 development rows,
39 predictors, preprocessing, seed 42 and five shuffled stratified folds.
The 20% holdout and competition test features remained sealed.

Scores are means across folds, expressed as percentages. Fit time sums the
five pipeline fits, including preprocessing, and excludes prediction and logging.
Class abbreviations are F (functional), R (functional needs repair) and
N (non functional).

| Candidate | Accuracy | Macro F1 | Balanced accuracy | F recall | R recall | N recall | R precision | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | 54.31 | 23.46 | 33.33 | 100.00 | 0.00 | 0.00 | 0.00 | 10.6 |
| Logistic | 78.51 | 66.01 | 63.65 | 87.75 | 28.23 | 74.97 | 55.08 | 135.1 |
| Balanced logistic | 75.97 | 67.00 | 69.45 | 79.18 | 53.47 | 75.71 | 35.88 | 113.9 |
| Random forest | 80.58 | 68.82 | 66.39 | 89.24 | 32.48 | 77.44 | 57.31 | 2,288.3 |

Paired accuracy differences in percentage points relative to the clean
logistic run, ordered by MLflow step, are shown below. These are descriptive
comparisons because the folds share training observations.

| Candidate | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | −23.66 | −24.95 | −24.04 | −24.27 | −24.10 | −24.20 |
| Balanced logistic | −2.27 | −2.86 | −2.21 | −2.62 | −2.73 | −2.54 |
| Random forest | +2.26 | +1.66 | +2.07 | +2.15 | +2.20 | +2.07 |

Each cell below gives pooled validation prediction counts in **F / R / N**
order for the true class in the column heading. Every development point
contributes once per candidate.

| Candidate | True F | True R | True N |
| --- | --- | --- | --- |
| Majority | 25807 / 0 / 0 | 3454 / 0 / 0 | 18259 / 0 / 0 |
| Logistic | 22645 / 540 / 2622 | 1858 / 975 / 621 | 4315 / 255 / 13689 |
| Balanced logistic | 20433 / 2369 / 3005 | 1137 / 1847 / 470 | 3505 / 931 / 13823 |
| Random forest | 23030 / 582 / 2195 | 1806 / 1122 / 526 | 3863 / 256 / 14140 |

**Use the unweighted forest as the accuracy benchmark.** It won all five
folds against logistic regression and led macro F1. It caught 147 more repair
cases, yet still classified 1,806 repair cases as functional. The majority
rule missed every repair case and every non-functional point.

**Retain balanced logistic regression for the repair-recall comparison.**
Weighting caught 872 additional repair cases relative to logistic regression,
but false repair alerts rose from 795 to 3,300. It led balanced accuracy
while losing competition accuracy on every fold.

### Computational limits

The unweighted forest took 38.1 minutes of fitting, about 17 times the
clean logistic baseline. Its fold fits ranged from roughly 6 to 11 minutes.
All completed runs logged zero convergence warnings. Times are local
measurements and can vary with CPU load and memory pressure.

On the 8 GB Intel Mac, fitting 100 full trees on the wide sparse input was
costly even with one worker. The balanced forest was stopped by request
after more than an hour. MLflow marks it `KILLED`. That run predates incremental
logging, so it has no partial scores or reliable total fit time. Exclude it
from rankings and draw no conclusion about weighting forests.

### Gradient boosting on the 8 GB Intel Mac

The project pins CatBoost 1.2.10, LightGBM 4.7.0 and XGBoost 3.5.0. Wheel
resolution, imports and synthetic fits were checked on Intel macOS 14.8.9
and Python 3.13.3. LightGBM and XGBoost use the existing Intel OpenMP
runtime (`libomp`). Candidates and folds run sequentially. Each booster uses two CPU workers,
100 boosting rounds, learning rate 0.1 and seed 42. Run CatBoost first.
Use these commands only after private training approval.

```sh
source .venv/bin/activate
make train MODELS=catboost
make train MODELS=lightgbm
make train MODELS=xgboost
```

[Native pipelines](src/pump_it_up/boosting.py) keep the original predictor
set, development partition, shuffled stratified folds and scoring functions.
All three retain numeric missing values and use unscaled float32 numbers.
Booleans, text and dates remain categorical. Marker strings and zeros stay
as observed. Each fold fits a fresh pipeline without validation-based stopping.

| Candidate | Initial limits | How categories are handled |
| --- | --- | --- |
| CatBoost | Depth 6, single-field categorical statistics, file writing disabled | Missing entries become `__MISSING__`. Native string categories and unseen values go directly to the fitted classifier. |
| LightGBM | 31 leaves, 127 numeric bins, deterministic column-wise construction | Unordered pandas categories use levels learned from the training fold. Unknowns become missing. |
| XGBoost | Histogram trees, depth 5, 128 bins | Native pandas categories use the same fold-local vocabulary rule. The fold's class labels are mapped to consecutive integers and restored before scoring. |

These limits reduce parallel memory use and avoid a large one-hot matrix.
High-cardinality features still have a cost. Compare each complete pipeline
against the four finished benchmarks above. Both the estimator and categorical
representation change, so score differences cannot isolate the effect of
the tree algorithm alone.

### Monitoring and interruptions

The terminal shows the run ID, fold number, accuracy, pipeline fit time and
elapsed time. MLflow saves each completed fold's metrics immediately, then
updates `completed_folds`. `fold.fit_seconds` measures fitting including
preprocessing. `fold.elapsed_seconds` is cumulative wall time through scoring
and metric writes. `total.fit_seconds` remains comparable to the prior runs.
`total.elapsed_seconds` covers the candidate through the last fold log,
excluding final summary logging and the shared data load.

A handled Ctrl-C or SIGTERM marks the active run `KILLED` and preserves
completed steps. A hard kill can leave a stale active run. Compare only
`FINISHED` runs with five complete steps. Check `dirty_tree=False`, revision,
versions and the paired validation steps before interpreting differences.
Keep grouped validation in its own report.

Use `make mlflow-ui MLFLOW_PORT=5051` if port 5050 is busy.

### Gradient boosting results

All three candidates finished from clean commit `7c7ae2f`, the two-worker
update to `5a4467d`. Each ran alone with five sequential folds. MLflow
recorded `cpu_workers=2`, the corresponding native worker setting, five
completed steps and zero captured fit warnings per booster. No run reached
the 30-minute process limit. The holdout and competition test features
remained sealed.

The comparison uses the same 47,520 development rows and shuffled stratified
folds as the clean earlier runs. Scores and class recalls are fold means in
percent. F, R and N denote functional, functional needs repair and non
functional. Fit seconds sum the five pipeline fits, including transformations.

| Candidate | Accuracy | Macro F1 | Balanced accuracy | F recall | R recall | N recall | R precision | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | 54.31 | 23.46 | 33.33 | 100.00 | 0.00 | 0.00 | 0.00 | 10.6 |
| Logistic | 78.51 | 66.01 | 63.65 | 87.75 | 28.23 | 74.97 | 55.08 | 135.1 |
| Balanced logistic | 75.97 | 67.00 | 69.45 | 79.18 | 53.47 | 75.71 | 35.88 | 113.9 |
| Random forest | 80.58 | 68.82 | 66.39 | 89.24 | 32.48 | 77.44 | 57.31 | 2,288.3 |
| CatBoost | 77.59 | 61.77 | 59.44 | 90.85 | 17.17 | 70.29 | 62.42 | 322.4 |
| LightGBM | 79.48 | 67.77 | 65.77 | 87.58 | 32.86 | 76.87 | 52.03 | 58.1 |
| XGBoost | 75.58 | 58.70 | 56.31 | 94.95 | 14.16 | 59.82 | 71.53 | 133.8 |

The following pairs show **validation accuracy (%) / cumulative seconds**
at each completed fold. Process time also includes interpreter startup,
data loading and final reporting. The 30-minute limit applied separately to
each process.

| Candidate | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Process time |
| --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 77.86 / 47.7 | 78.00 / 180.6 | 77.61 / 239.5 | 77.74 / 280.0 | 76.77 / 330.1 | 5m 46s |
| LightGBM | 79.35 / 12.9 | 79.99 / 24.7 | 79.55 / 36.1 | 79.44 / 47.7 | 79.10 / 65.5 | 1m 24s |
| XGBoost | 75.66 / 27.5 | 75.98 / 58.3 | 75.52 / 78.0 | 75.39 / 112.1 | 75.36 / 140.1 | 2m 44s |

**Keep the forest as the accuracy benchmark and LightGBM as the fast
benchmark.** LightGBM gained 0.97 percentage points over logistic regression
and reduced fit time by 57%. It beat logistic on each paired fold by 0.70
to 1.37 points. It trailed the forest on every fold by 0.87 to 1.49 points,
averaging a 1.10-point gap, while using about one thirty-ninth of the fit
time. These are observed costs on this machine. Worker counts, preprocessing
and system load differ across runs. No single factor explains the timing
differences.

| Candidate | True F → F / R / N | True R → F / R / N | True N → F / R / N |
| --- | --- | --- | --- |
| CatBoost | 23446 / 246 / 2115 | 2251 / 593 / 610 | 5313 / 112 / 12834 |
| LightGBM | 22601 / 727 / 2479 | 1768 / 1135 / 551 | 3903 / 321 / 14035 |
| XGBoost | 24504 / 111 / 1192 | 2569 / 489 / 396 | 7252 / 84 / 10923 |

LightGBM found 13 more repair cases than the forest while generating 210
more false repair alerts. Balanced logistic regression still led repair
recall and balanced accuracy. XGBoost had the highest repair precision among
the boosters but detected only 489 of 3,454 repair cases. It classified
7,252 non-functional points as functional. CatBoost missed 2,861 repair cases
and took over five times as long to fit as LightGBM.

These fixed, untuned configurations compare full pipelines. Random folds can
share local infrastructure and survey practices, and their training sets
overlap. The paired differences describe this snapshot. Geographic robustness
needs a separate validation protocol.

## Feature engineering with paired LightGBM folds

The clean LightGBM benchmark at `7c7ae2f` reached **79.48% accuracy** in
**58.1 seconds** of summed fitting. Each feature study first reruns the
unchanged 39-predictor reference to get paired scores on the current snapshot.
Verify all five steps against the original before interpreting differences.
See the [completed single-group results](#single-group-results) for the
approved development comparison. Further private fits require approval.

Keep prediction time explicit. The [DrivenData data dictionary](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/page/25/)
lists quantity and its grouping as competition inputs. The documentation
does not establish that the water assessment precedes the condition label.
The earlier development analysis found that 96.9% of points marked dry were
non-functional. That association might depend on a concurrent inspection.
Use the competition inputs as supplied for the reference. For pre-visit
triage, confirm collection timestamps with the provider before relying on
inspection fields. The withdrawal check below addresses one specific risk.
Water quality, survey dates and other contemporaneous observations still
need their own availability evidence.

### Reproduce a development comparison

From an activated project environment, after private approval, run one of
these alternatives. Every invocation includes a fresh reference, fits folds
sequentially and retains only aggregate statistics and run configuration.

```sh
make features GROUPS="construction calendar"   # reference + two separate trials
make features                                  # reference + all ten single groups
make features COMBINE=1                        # same screen, then at most one joint trial
```

All fits use the existing two-worker LightGBM implementation, fixed 100 rounds,
31 leaves, learning rate 0.1, 127 bins and seed 42. There is no parameter
search. The sorted-ID 80/20 split and five shuffled stratified development
folds are computed once and reused. The sealed 20% and competition test
features do not enter these comparisons.

### What changes in each single run

[WaterPointFeatures](src/pump_it_up/features.py) runs before the existing
native categorical conversion in each cloned scikit-learn pipeline. It
keeps row keys aligned, excludes ID and label, and validates predictor names
against the training schema. The following rules implement hypotheses raised
by the [EDA](notebooks/01_development_eda.ipynb). The screening thresholds
are fixed for this comparison. Rows are never discarded.

| Group | Changes and rationale |
| --- | --- |
| `construction` | Keep whole years from 1900 through the recording year. Mask unverifiable years and add estimated age at recording. Distinguish missing or zero years from other invalid or unverifiable values. Future dates cannot yield negative ages. |
| `calendar` | Replace the exact entry date with year, month, weekday and a missing/invalid flag. Test whether broader campaign timing generalizes across dates. Entry day is a proxy for survey timing. |
| `spatial` | Reuse the EDA window of 29–41° E and 12–0.5° S. Flag failed or incomplete pairs, mask both coordinates there and add a quarter-degree cell for valid pairs. Floor both axes, including negative latitudes. The box is a screen, not an administrative boundary. |
| `zeros` | Retain population, amount_tsh, gps_height and num_private unchanged. Add separate zero and null flags per field. A free service, low elevation or zero count can be genuine. |
| `normalize` | Case-fold, trim, collapse whitespace and map empty text to null in the five text fields below. Retain marker words because their meaning varies. |
| `rare` | Pool non-null levels occurring fewer than ten times in the training fold into `__RARE__`. This tests whether names with little support add noise. |
| `frequency` | Append one relative training-fold count per text field while retaining its original category. Assign zero for unseen values and preserve nulls for missing inputs. |
| `redundancy` | Drop recorded_by, quantity_group, payment_type, quality_group, source_class, extraction_type_group and region_code. Keep the more specific descriptors. This tests redundancy as a group without assuming mappings are bijections. |
| `interactions` | Add source_type × water_point_type and management × payment as joint categories. The hardware can depend on the water source and the collection arrangement on the operator. Missing components leave the pair missing. |
| `no_quantity` | Remove quantity, quantity_group and amount_tsh together to check dependence on recorded water availability, including static head. Keep this sensitivity run separate from the accuracy screen. |

The five text fields are funder, installer, water_point_name, scheme_name
and subvillage. Only rarity, relative counts and native category dictionaries
learn from other rows. Each uses training-fold features exclusively. Counts
exclude missing values and frequencies divide by all training rows. An
unseen category maps to missing in the native vocabulary unless the training
fold learned a pooled rare level. Combining groups normalizes first, computes
frequencies before pooling and then applies native categoricals. The remaining
rules use fixed within-row calculations. The date parser treats invalid
calendar dates as missing in the transformer. DuckDB's upstream strict casts
can reject malformed raw values before they reach Python.

### Reading paired results

Filter the local MLflow experiment by `reference_run`. The reference points
to itself. Compare `fold.delta_accuracy_pp` at steps 1–5 with the corresponding
reference. Positive means the candidate gained percentage points. The same
paired differences are recorded for macro F1, balanced accuracy and class
precision and recall. Review `mean.feature_count` (input columns after the
feature step), `total.fit_seconds`, `total.elapsed_seconds`, warnings and
the pooled confusion matrix. Keep the 58.1-second historical time for context.
Use the new reference for cost comparisons because machine load varies.

By default, results stop at single groups. With `COMBINE=1`, evaluate a
single combined pipeline only after all requested single trials finish and
at least two groups improve mean accuracy, win at least three folds each,
and maintain or improve both mean macro F1 and mean repair recall. Exclude
`no_quantity` from combinations. Interactions between winners can erase
individual gains. The repeated development comparisons are a selection
screen, with overlapping training sets and no claim of statistical
significance. Keep regional robustness separate and the holdout sealed.

### Single-group results

**Text normalization produced the largest accuracy gain.** It won four of
five folds and yielded 73 more correct classifications across 47,520
development points. Spatial cells also won four folds. The domain interactions
cleared the predeclared screen with smaller, less consistent gains. No group
won every fold. These are development results from single transformations.
The [paired follow-up](#paired-combination-results) below examines three
specific configurations separately from this original screen.

#### Reference verification and scope

The initial clean reference (`6cf3e9e3`) finished before the checkpoint
process exited. The sequential runner then repeated it to keep paired scores
in memory. Both reference fits matched the historical accuracy of **79.4844%**.
Each of the five accuracy, macro F1 and balanced accuracy values matched the
original within an absolute tolerance of 1e-8 on the 0–1 scale. The pooled
confusion matrices agreed exactly. The ten trials use **only** the second
reference (`9403937b` prefix) for pairing. The two references are repeats of
the same folds and supply no extra validation observations.

All trials ran at clean revision `49c0d61` with the same estimator settings,
seed, development keys, labels and fold indices. The reference ran in
69.5 fit seconds, compared with 76.5 for the initial verification and 58.1
historically. Compare costs descriptively. Machine load and transformation
overhead affect timing. No trial reported a fit warning. The local tracking
store contains all five completed steps per run and the pooled matrices.
No holdout scoring, competition test feature checks or submissions took place.

#### Scores and costs

Scores are unweighted means of five validation folds, in percent. F means
functional, R means functional needs repair and N means non-functional.
Columns count model inputs after each feature step. Fit time sums the five
pipeline fits. Elapsed time also includes validation transformations, scoring
and incremental logging through fold five. It excludes the shared data load
and pauses for review between runs.

| Group | Accuracy | Macro F1 | Balanced accuracy | F recall | R recall | N recall | Columns | Fit s | Elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 79.484 | 67.768 | 65.768 | 87.577 | 32.860 | 76.866 | 39 | 69.5 | 84.7 |
| construction | 79.548 | 67.818 | 65.772 | 87.720 | 32.744 | 76.850 | 42 | 96.1 | 116.5 |
| calendar | 79.421 | 67.741 | 65.583 | 87.782 | 32.484 | 76.483 | 42 | 56.0 | 70.0 |
| spatial | 79.592 | 67.841 | 65.858 | 87.658 | 32.889 | 77.025 | 41 | 53.8 | 67.1 |
| zeros | 79.442 | 67.716 | 65.696 | 87.550 | 32.715 | 76.822 | 47 | 60.8 | 75.5 |
| normalize | 79.638 | 67.981 | 65.964 | 87.856 | 33.237 | 76.801 | 39 | 83.9 | 116.3 |
| rare | 79.501 | 67.809 | 65.753 | 87.620 | 32.773 | 76.866 | 39 | 86.1 | 105.5 |
| frequency | 79.537 | 67.798 | 65.749 | 87.705 | 32.686 | 76.855 | 44 | 118.1 | 142.4 |
| redundancy | 79.489 | 67.769 | 65.770 | 87.585 | 32.860 | 76.866 | 32 | 57.5 | 71.3 |
| interactions | 79.541 | 67.867 | 65.800 | 87.755 | 32.889 | 76.757 | 41 | 55.2 | 77.3 |
| no_quantity | 76.237 | 65.125 | 63.089 | 85.155 | 32.136 | 71.976 | 36 | 42.8 | 61.1 |

#### Paired accuracy changes

Each entry is the candidate minus the reference on the same validation
rows in percentage points. W/T/L counts wins, ties and losses using the
unrounded values. The median helps distinguish consistent gains from a
single favorable fold. The screen uses unrounded means.

| Group | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | Median | W/T/L | Screen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| construction | -0.305 | -0.011 | +0.021 | +0.147 | +0.463 | +0.063 | +0.021 | 3/0/2 | misses |
| calendar | -0.084 | -0.189 | +0.053 | -0.179 | +0.084 | -0.063 | -0.084 | 2/0/3 | misses |
| spatial | +0.021 | -0.021 | +0.063 | +0.147 | +0.326 | +0.107 | +0.063 | 4/0/1 | passes |
| zeros | -0.179 | 0.000 | 0.000 | -0.032 | 0.000 | -0.042 | +0.000 | 0/3/2 | misses |
| normalize | +0.032 | -0.011 | +0.158 | +0.200 | +0.389 | +0.154 | +0.158 | 4/0/1 | passes |
| rare | -0.368 | -0.116 | +0.084 | +0.095 | +0.389 | +0.017 | +0.084 | 3/0/2 | misses |
| frequency | -0.210 | +0.105 | -0.011 | +0.158 | +0.221 | +0.053 | +0.105 | 3/0/2 | misses |
| redundancy | -0.179 | +0.053 | +0.042 | -0.021 | +0.126 | +0.004 | +0.042 | 3/0/2 | misses |
| interactions | -0.095 | +0.126 | +0.147 | -0.032 | +0.137 | +0.057 | +0.126 | 3/0/2 | passes |
| no_quantity | -3.556 | -3.020 | -3.525 | -3.251 | -2.883 | -3.247 | -3.251 | 0/0/5 | sensitivity |

#### Class trade-offs

Changes below are percentage points relative to the paired reference.
The fit ratio divides candidate fit time by reference fit time. A ratio
below one means faster fitting.

| Group | Macro F1 | Balanced accuracy | F recall | R recall | N recall | Fit ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| construction | +0.0497 | +0.0036 | +0.1434 | -0.1160 | -0.0164 | 1.38× |
| calendar | -0.0276 | -0.1848 | +0.2054 | -0.3764 | -0.3834 | 0.81× |
| spatial | +0.0727 | +0.0897 | +0.0814 | +0.0289 | +0.1588 | 0.77× |
| zeros | -0.0524 | -0.0719 | -0.0271 | -0.1448 | -0.0438 | 0.88× |
| normalize | +0.2130 | +0.1965 | +0.2790 | +0.3763 | -0.0657 | 1.21× |
| rare | +0.0408 | -0.0148 | +0.0426 | -0.0871 | 0.0000 | 1.24× |
| frequency | +0.0292 | -0.0190 | +0.1279 | -0.1739 | -0.0110 | 1.70× |
| redundancy | +0.0011 | +0.0026 | +0.0077 | -0.0001 | 0.0000 | 0.83× |
| interactions | +0.0990 | +0.0325 | +0.1783 | +0.0288 | -0.1095 | 0.79× |
| no_quantity | -2.6437 | -2.6788 | -2.4218 | -0.7239 | -4.8907 | 0.62× |

- **Normalization** improved repair recall in four folds. Its mean accuracy
  gain of 0.154 points came with a 0.376-point gain in repair recall and
  a 0.066-point drop in non-functional recall. It kept the same input width
  and added about 14 seconds of fitting. It is the strongest individual
  candidate, though it remains below the 80.58% forest benchmark.
- **Spatial screening and grid cells** gained 0.107 points of accuracy
  and reduced observed fitting time. Repair recall improved in just two
  folds and its average gain was only 0.029 points. Shared sites or regions
  can make spatial signals look stronger in random folds.
- **Interactions** gained 0.057 points of accuracy and 0.099 points of
  macro F1. The advantage was small, with three accuracy wins, two repair
  recall wins and slightly lower non-functional recall.

#### Unsuccessful groups and availability check

- Construction checks gained 0.063 accuracy points, but the paired median
  was only +0.021. Repair recall fell and fit time rose. Calendar fields
  lost accuracy in three folds and reduced both macro F1 and repair recall.
- The eight zero and null indicators produced three ties and two losses.
  This result gives little reason to reinterpret zeros as missing en masse.
- Rare pooling ranged from −0.368 to +0.389 accuracy points, with almost
  no average benefit. Frequency encoding lost repair recall while using
  1.70 times the reference fit time. Both also lost balanced accuracy.
- Redundancy removal saved seven columns for only two additional correct
  classifications. Its unrounded repair recall change was −0.000084 points.
  That technically missed the fixed rule, although the difference is
  negligible in practice. Retain the result as a compact comparison.
- Withdrawing quantity, quantity_group and amount_tsh cost **3.247 points**
  of accuracy and lost on all five folds. Non-functional recall fell by
  4.891 points. This measures joint dependence on those fields. It cannot
  identify an individual cause, prove label leakage or establish deployment
  availability. A pre-inspection system still needs collection-time evidence.

The single-group screen reused validation folds for selection. The following
paired experiments check which gains survive when features are used together.

### Paired combination results

**The pair plus domain interactions had the highest accuracy at 79.680%.**
It gained 0.196 percentage points against the unchanged LightGBM control.
Text normalization alone remained slightly ahead on macro F1, balanced
accuracy and repair recall. Construction did not justify adding a fourth
configuration.

#### Design and reproduction

Pair means normalization plus spatial screening and grid cells. Adding
interactions tests the two joint categories described above. Adding construction
instead tests year validity, missingness and age at recording. Construction
was an explicit exception to the single-group screen. Its modest accuracy
gain and the engineering relevance of equipment age justified testing its
increment, despite its earlier repair-recall decline.

The three runs used clean implementation `7d9f7de`, the original fixed LightGBM
settings and the same sorted development split, five shuffled stratified folds
and seed 42. Each run reused the original paired control (`9403937b` prefix)
and its five stored validation steps. No baseline or individual experiment
was refitted. The runner checks the control's completion status, clean tree,
estimator parameters, partition settings, package versions and score histories.
The prior study retained only aggregate validation outputs. Pairing relies on
the same input snapshot and deterministic partition code. All confusion
matrices had matching class support and covered 47,520 development rows.

With private training approval, set `REFERENCE` to the full paired control ID
from local MLflow and choose one named trial per command. The new target
does not run the single-group screen, search combinations or change tree settings.

```sh
make paired-features TRIAL=pair REFERENCE="$REFERENCE"
make paired-features TRIAL=interactions REFERENCE="$REFERENCE"
make paired-features TRIAL=construction REFERENCE="$REFERENCE"
```

All three runs finished five folds without fit warnings. The local run
prefixes are `977b8038`, `3525e3c1` and `608361c3`, respectively. The
first five rows below are the original paired control and individual groups
from the preceding study. Scores are five-fold means in percent. F, R and N
denote functional, functional needs repair and non-functional. Columns count
predictors after transformation. Fit time sums the five pipeline fits.
Elapsed time includes scoring and incremental tracking through the last fold.

| Pipeline | Accuracy | Macro F1 | Balanced accuracy | F recall | R recall | N recall | R precision | Columns | Fit s | Elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 79.484 | 67.768 | 65.768 | 87.577 | 32.860 | 76.866 | 52.032 | 39 | 69.5 | 84.7 |
| Text | 79.638 | 67.981 | 65.964 | 87.856 | 33.237 | 76.801 | 52.307 | 39 | 83.9 | 116.3 |
| Spatial | 79.592 | 67.841 | 65.858 | 87.658 | 32.889 | 77.025 | 51.750 | 41 | 53.8 | 67.1 |
| Interactions | 79.541 | 67.867 | 65.800 | 87.755 | 32.889 | 76.757 | 52.893 | 41 | 55.2 | 77.3 |
| Construction | 79.548 | 67.818 | 65.772 | 87.720 | 32.744 | 76.850 | 52.514 | 42 | 96.1 | 116.5 |
| Pair | 79.630 | 67.810 | 65.824 | 87.740 | 32.686 | 77.047 | 51.582 | 41 | 77.9 | 88.6 |
| Pair + interactions | 79.680 | 67.977 | 65.949 | 87.891 | 33.063 | 76.894 | 52.220 | 43 | 66.0 | 73.4 |
| Pair + construction | 79.560 | 67.701 | 65.738 | 87.759 | 32.600 | 76.855 | 51.172 | 44 | 64.5 | 73.2 |

#### Accuracy differences on matching folds

Each cell is candidate accuracy minus comparator accuracy in percentage
points. W/T/L uses the unrounded fold scores. Compare each addition to
the pair to isolate its incremental contribution. The final row directly
compares the two alternative additions.

| Candidate vs comparator | 1 | 2 | 3 | 4 | 5 | Mean | Median | W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pair vs Control | +0.084 | -0.063 | +0.147 | +0.179 | +0.379 | +0.145 | +0.147 | 4/0/1 |
| Pair + interactions vs Control | 0.000 | +0.210 | +0.074 | +0.189 | +0.505 | +0.196 | +0.189 | 4/1/0 |
| Pair + construction vs Control | +0.200 | -0.189 | +0.095 | 0.000 | +0.274 | +0.076 | +0.095 | 3/1/1 |
| Pair vs Text | +0.053 | -0.053 | -0.011 | -0.021 | -0.011 | -0.008 | -0.011 | 1/0/4 |
| Pair vs Spatial | +0.063 | -0.042 | +0.084 | +0.032 | +0.053 | +0.038 | +0.053 | 4/0/1 |
| Pair + interactions vs Text | -0.032 | +0.221 | -0.084 | -0.011 | +0.116 | +0.042 | -0.011 | 2/0/3 |
| Pair + interactions vs Spatial | -0.021 | +0.231 | +0.011 | +0.042 | +0.179 | +0.088 | +0.042 | 4/0/1 |
| Pair + interactions vs Interactions | +0.095 | +0.084 | -0.074 | +0.221 | +0.368 | +0.139 | +0.095 | 4/0/1 |
| Pair + construction vs Text | +0.168 | -0.179 | -0.063 | -0.200 | -0.116 | -0.078 | -0.116 | 1/0/4 |
| Pair + construction vs Spatial | +0.179 | -0.168 | +0.032 | -0.147 | -0.053 | -0.032 | -0.053 | 2/0/3 |
| Pair + construction vs Construction | +0.505 | -0.179 | +0.074 | -0.147 | -0.189 | +0.013 | -0.147 | 2/0/3 |
| Pair + interactions vs Pair | -0.084 | +0.274 | -0.074 | +0.011 | +0.126 | +0.051 | +0.011 | 3/0/2 |
| Pair + construction vs Pair | +0.116 | -0.126 | -0.053 | -0.179 | -0.105 | -0.069 | -0.105 | 1/0/4 |
| Pair + interactions vs Pair + construction | -0.200 | +0.400 | -0.021 | +0.189 | +0.231 | +0.120 | +0.189 | 3/0/2 |

#### How much does each addition contribute?

Before fitting, the follow-up review required an accuracy gain of at least
0.05 percentage points over the pair, three or more fold wins, and no
decline in mean macro F1, balanced accuracy or repair recall. This rule
evaluates practical value within this exercise. A 0.05-point gain corresponds
to about 24 predictions across the pooled validation rows.

- **Pair:** Adding spatial features to normalized text lost four folds to
  text alone. The accuracy difference was only −0.008 points, but repair
  recall fell 0.550 points. The pair improved over spatial alone in four
  folds. The individual gains did not add together.
- **Interactions:** Adding the joint categories gained 0.0505 accuracy
  points over the pair, just above the cutoff. The median gain was only
  0.011 points. The pooled matrix shows 39 more correct functional
  classifications and 13 more correct repair classifications, offset by
  28 fewer correct non-functional classifications. The net was 24. Mean
  macro F1 rose 0.167 points and balanced accuracy rose 0.125. Repair
  recall gained 0.377 points, with two wins, two losses and one tie.
  The first fold alone gained 2.03 repair recall points.
- **Construction:** Adding construction to the pair lost four folds,
  averaging −0.069 accuracy points with a median of −0.105. Macro F1,
  balanced accuracy and repair recall fell by 0.109, 0.086 and 0.087 points.
  Against construction alone the three-group run gained only 0.013 points
  on average and lost three folds. Estimated age may overlap with the year
  and survey information already available.
- **Head to head:** The interaction pipeline gained 0.120 accuracy points,
  0.276 macro F1 points and 0.211 balanced accuracy points over the
  construction pipeline. Repair recall was 0.463 points higher. It used
  one fewer predictor and took 1.5 more fit seconds.

**Stop at three configurations.** Only interactions cleared the incremental
rule. The highest-accuracy configuration beat normalized text alone by just
0.042 points and lost that comparison on three folds. Its mean repair
recall was 0.173 points lower. Retain normalization alone as the simpler
comparison alongside the interaction pipeline. Fit times varied with machine
load, and earlier and later trials ran at different times. Fewer seconds in
one run cannot establish a lasting speed advantage.

The training sets overlap, the transformations were selected on the same
development folds, and nearby sites can share conditions. These results
do not establish statistical significance or performance in unseen regions.
The holdout and competition test features remain sealed. No four-group
pipeline, geographic validation or tuning was run.

## Geographic validation

**Competition-oriented stratified validation stays primary.** The secondary
question is how well the same pipelines classify water points in regions
absent from training. The [development results](#unseen-region-results) below use the approved
five configurations. Further fitting requires separate approval.

### Fixed protocol

- Reuse the same sorted development keys and sealed 20% holdout. Compute
  one set of five `StratifiedGroupKFold` splits with `shuffle=True` and seed
  42. Every candidate reuses those positions. The original stratified
  splitter and feature-study targets continue to use their existing protocol.
- Use `region` as the grouping key. Trim outer whitespace, collapse repeated
  whitespace and case-fold only the grouping key. Reject incomplete names,
  fewer than five regions, key mismatches, lost training classes or
  incomplete partitions. Before fitting, assert zero train/validation region
  overlap and one validation appearance per development row and region.
- Keep region as a predictor to preserve the original input contract. A new
  region category becomes missing under the training fold's native category
  vocabulary. Other geographic predictors may still identify local patterns.
  A regional boundary supplies no minimum distance between sites.
- Fit the same LightGBM pipeline on each training fold with 100 rounds,
  31 leaves, learning rate 0.1, 127 bins and two CPU workers. Run sequentially
  in this order: control, text, spatial, text + spatial, then text + spatial
  + interactions. No construction group, parameter search or final fit.

### Reproduce and inspect

After private approval, use the full original feature-control run ID
(`9403937b` prefix) from the local tracking store. The runner resolves exactly
one finished stratified match per configuration, checks settings, packages,
class support and score histories, and reads aggregate confusion matrices.
A missing or ambiguous control stops the study before geographic fits.

```sh
source .venv/bin/activate
make geographic REFERENCE="$REFERENCE"
```

Open the experiment named by appending `-geographic` to the baseline experiment.
Each run links to its own `stratified_run` and to the geographic reference
via `reference_run`. Inspect `region_folds.json` for sorted region aliases
assigned to validation, training and validation sizes, class counts and
fractions in label order, and overlap counts. Integer aliases are local to
the development snapshot. The artifact contains no row identifiers,
individual predictions or original region strings. Review `fold.fit_seconds`,
`total.fit_seconds`, `total.elapsed_seconds`, feature counts, warnings and
the pooled confusion matrix alongside the scores.

### Interpreting the comparison

- **Mean fold accuracy** (`mean.accuracy`) gives each held-out fold one fifth
  of the weight. Large regions can make folds uneven, since a whole region
  stays together even when class proportions become less balanced.
- **Pooled out-of-fold accuracy** (`pooled.accuracy`) divides the diagonal
  sum of the pooled matrix by the number of development rows. Equivalently,
  weight each fold's accuracy by its validation size. Recompute pooled macro
  F1, balanced accuracy and per-class precision and recall from counts.
  Averaging the fold-level F1 scores with size weights can give a different
  answer. Neither accuracy is an equal-region average.
- Compare each geographic score with the same model's archived stratified
  counterpart. MLflow `shift.mean_accuracy_pp` and `shift.pooled_accuracy_pp`
  are geographic minus stratified, in percentage points. Cross-protocol
  step numbers have different validation rows. Never pair those steps or
  combine the protocols in one ranking.
- Within geographic folds, compare spatial versus control and the pair versus
  text alone. Compare interactions versus the pair. Look for agreement
  across regions, pooled scores, minority repair recall and computational
  cost. A protocol-wide decline could reflect changing class mix, regional
  differences or smaller training sets. Validation in new regions is distinct
  from forecasting future surveys. The original runs have only aggregate
  evidence of snapshot identity, so matching support cannot prove key equality.

### Unseen-region results

**The largest observed change was the loss of repair detection.** Every
pipeline lost over nine percentage points of pooled accuracy when entire
regions were withheld. The strongest geographic accuracy was 70.41%, yet that
pipeline identified just **one of 3,454** points needing repair. Spatial
features gave a small, fairly consistent gain. Interactions helped mainly
in the first two folds. Keep the primary stratified study for competition
comparisons and track this result as a separate transfer risk.

#### Scope and isolation

Five clean LightGBM runs at `3c1edb5` completed all 25 fits with the same
parameters, 39 starting predictors, development keys, label order and seed.
The treatment names below are Control (original), Text (normalization),
Spatial (coordinate screening plus grid cell), Pair (Text + Spatial), and
Interactions (Pair + the two domain interactions). The final treatment
contains all three groups. No parameter tuning, holdout scoring, competition
test feature access or final training occurred.

Each of the 21 regions was assigned to validation exactly once. Every split
had **zero training/validation region overlap**, all three labels in training
and validation, and disjoint row sets covering the development partition.
The five runs shared identical assignment reports. The validation sizes sum
to 47,520. Stratification is approximate because region membership takes
priority. Repair prevalence ranged from 5.6% to 9.1% across validation folds.

F = functional, R = functional needs repair, N = non functional. Each class
entry gives its count and share within that partition. The validation set in
each row contains all points from the listed regions. The training set
contains the remaining regions. Rounded shares can sum to slightly above
or below 100%.

| Fold | Validation regions | Train n | Valid n | F | R | N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Dodoma, Lindi, Manyara, Mbeya | 39570 | 7950 | 3,820 (48.1%) | 721 (9.1%) | 3,409 (42.9%) |
| 2 | Kagera, Kigoma, Mara, Singida, Tanga | 37330 | 10190 | 5,113 (50.2%) | 921 (9.0%) | 4,156 (40.8%) |
| 3 | Arusha, Kilimanjaro, Morogoro, Tabora | 36597 | 10923 | 6,310 (57.8%) | 680 (6.2%) | 3,933 (36.0%) |
| 4 | Dar es Salaam, Mtwara, Mwanza, Ruvuma | 40917 | 6603 | 3,153 (47.8%) | 372 (5.6%) | 3,078 (46.6%) |
| 5 | Iringa, Pwani, Rukwa, Shinyanga | 35666 | 11854 | 7,411 (62.5%) | 760 (6.4%) | 3,683 (31.1%) |
| All | 21 regions | — | 47520 | 25,807 (54.3%) | 3,454 (7.3%) | 18,259 (38.4%) |

| Fold | Training F | Training R | Training N |
| --- | ---: | ---: | ---: |
| 1 | 21,987 (55.6%) | 2,733 (6.9%) | 14,850 (37.5%) |
| 2 | 20,694 (55.4%) | 2,533 (6.8%) | 14,103 (37.8%) |
| 3 | 19,497 (53.3%) | 2,774 (7.6%) | 14,326 (39.1%) |
| 4 | 22,654 (55.4%) | 3,082 (7.5%) | 15,181 (37.1%) |
| 5 | 18,396 (51.6%) | 2,694 (7.6%) | 14,576 (40.9%) |

#### Matched performance

All scores are percentages. Read each arrow as **original stratified →
geographic**. The final column is the accuracy change in percentage points.
The original runs used the same development partition, fixed LightGBM settings
and class supports. The validation rows differ across the two protocols at
each step. Shifts here are descriptive comparisons between validation methods.

**Mean of the five folds** gives each fold equal weight. Per-class metrics
use the project's zero-division rule, so a fold with no predicted repairs
contributes zero repair precision.

| Pipeline | Accuracy | Macro F1 | Balanced accuracy | F recall | R recall | N recall | R precision | Δ acc (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 79.48 → 69.75 | 67.77 → 47.22 | 65.77 → 48.68 | 87.58 → 83.10 | 32.86 → 0.05 | 76.87 → 62.89 | 52.03 → 5.00 | -9.73 |
| Text | 79.64 → 70.01 | 67.98 → 47.37 | 65.96 → 48.84 | 87.86 → 83.86 | 33.24 → 0.00 | 76.80 → 62.66 | 52.31 → 0.00 | -9.63 |
| Spatial | 79.59 → 70.14 | 67.84 → 47.51 | 65.86 → 49.02 | 87.66 → 83.75 | 32.89 → 0.05 | 77.03 → 63.25 | 51.75 → 6.67 | -9.45 |
| Pair | 79.63 → 70.20 | 67.81 → 47.50 | 65.82 → 48.98 | 87.74 → 84.27 | 32.69 → 0.05 | 77.05 → 62.60 | 51.58 → 10.00 | -9.43 |
| Interactions | 79.68 → 70.43 | 67.98 → 47.70 | 65.95 → 49.19 | 87.89 → 85.00 | 33.06 → 0.05 | 76.89 → 62.51 | 52.22 → 10.00 | -9.25 |

**Pooled out-of-fold scores** give each development point one prediction.
All pooled scores, including macro F1 and recalls, come from summed confusion
counts. Accuracy weights folds by their validation sizes. The equal-size
stratified folds yield identical mean and pooled accuracy. Their macro F1
and precision can still differ after pooling.

| Pipeline | Accuracy | Macro F1 | Balanced accuracy | F recall | R recall | N recall | R precision | Δ acc (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 79.48 → 69.91 | 67.77 → 47.49 | 65.77 → 48.96 | 87.58 → 84.88 | 32.86 → 0.03 | 76.87 → 61.97 | 51.99 → 9.09 | -9.57 |
| Text | 79.64 → 70.10 | 67.99 → 47.58 | 65.96 → 49.05 | 87.86 → 85.37 | 33.24 → 0.00 | 76.80 → 61.77 | 52.25 → 0.00 | -9.54 |
| Spatial | 79.59 → 70.23 | 67.85 → 47.73 | 65.86 → 49.19 | 87.66 → 85.22 | 32.89 → 0.03 | 77.03 → 62.33 | 51.73 → 14.29 | -9.36 |
| Pair | 79.63 → 70.28 | 67.81 → 47.71 | 65.82 → 49.15 | 87.74 → 85.79 | 32.69 → 0.03 | 77.05 → 61.64 | 51.58 → 20.00 | -9.35 |
| Interactions | 79.68 → 70.41 | 67.98 → 47.82 | 65.95 → 49.24 | 87.89 → 86.02 | 33.06 → 0.03 | 76.89 → 61.66 | 52.19 → 16.67 | -9.27 |

The reference dropped from 32.86% stratified repair recall to 0.03% pooled
geographic recall. It predicted repair only 11 times. Of 3,454 true repair
cases, it assigned 2,536 to functional, 917 to non functional and one to
repair. Text alone detected none. The other four pipelines each detected
one, in fold 4. Fewer than a dozen repair predictions per candidate make
precision very sensitive to a single correct classification. A higher
overall accuracy offers little reassurance for repair triage.

#### Fold variability and costs

Accuracy by held-out fold (%). For instance, fold 4 contributes 20% to
the unweighted mean but only 13.9% to pooled accuracy. Fold 5 contributes
24.9% to pooled accuracy. The reference's best and worst scores differ by
10.42 points, much larger than the gaps between candidate means.

| Pipeline | 1 | 2 | 3 | 4 | 5 | Mean | Pooled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 64.91 | 65.35 | 69.90 | 73.27 | 75.33 | 69.75 | 69.91 |
| Text | 65.41 | 65.00 | 69.60 | 74.25 | 75.77 | 70.01 | 70.10 |
| Spatial | 66.11 | 65.64 | 69.92 | 73.78 | 75.26 | 70.14 | 70.23 |
| Pair | 65.72 | 65.32 | 70.27 | 74.39 | 75.31 | 70.20 | 70.28 |
| Interactions | 67.75 | 65.86 | 69.61 | 74.19 | 74.75 | 70.43 | 70.41 |

Fit seconds sum five pipeline fits including preprocessing. Geographic
elapsed time includes prediction, the regional audit and incremental
metric logging. It excludes shared loading, split creation and control lookup.
SD is the population standard deviation of five geographic accuracies in
percentage points. There were no captured fit warnings.

| Pipeline | Predictors | Stratified fit s | Geographic fit s | Geographic elapsed s | SD (pp) | Min–max accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 39 | 69.5 | 72.3 | 86.9 | 4.16 | 64.91–75.33 |
| Text | 39 | 83.9 | 307.1 | 329.5 | 4.42 | 65.00–75.77 |
| Spatial | 41 | 53.8 | 134.6 | 150.7 | 3.90 | 65.64–75.26 |
| Pair | 41 | 77.9 | 95.7 | 111.5 | 4.18 | 65.32–75.31 |
| Interactions | 43 | 66.0 | 99.1 | 114.1 | 3.51 | 65.86–74.75 |

Fit time varied with system load. In particular, Text's second fit took
148.4 seconds, nearly half its summed fit time. Treat these as observed costs
on the Intel Mac. A single timing cannot isolate a transformation's overhead.

#### Do location and interaction features travel?

Paired validation accuracy changes below compare candidates on identical
**geographic** folds, in percentage points. Positive values favor the
first pipeline. Wins, ties and losses (W/T/L) use unrounded counts.

| Comparison | 1 | 2 | 3 | 4 | 5 | Mean | Pooled | Folds W/T/L | Regions W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text vs Control | +0.50 | -0.35 | -0.30 | +0.98 | +0.44 | +0.25 | +0.19 | 3/0/2 | 11/1/9 |
| Spatial vs Control | +1.21 | +0.29 | +0.02 | +0.51 | -0.08 | +0.39 | +0.32 | 4/0/1 | 15/1/5 |
| Pair vs Text | +0.31 | +0.32 | +0.68 | +0.14 | -0.46 | +0.20 | +0.18 | 4/0/1 | 15/0/6 |
| Pair vs Spatial | -0.39 | -0.32 | +0.36 | +0.61 | +0.05 | +0.06 | +0.04 | 3/0/2 | 11/0/10 |
| Interactions vs Pair | +2.03 | +0.54 | -0.67 | -0.20 | -0.56 | +0.23 | +0.13 | 2/0/3 | 10/0/11 |
| Interactions vs Control | +2.84 | +0.51 | -0.29 | +0.92 | -0.58 | +0.68 | +0.50 | 3/0/2 | 14/1/6 |

- **Spatial helped modestly under both comparisons.** Adding spatial
  screening and cells to the control gained 153 correct classifications,
  improving pooled accuracy by 0.32 points and pooled macro F1 by 0.24.
  Adding the same features to Text gained 86 correct cases, or 0.18 points.
  Both contrasts won four folds and 15 regions. Both lost in fold 5.
  Spatial alone had the highest pooled non-functional recall at 62.33%.
  Nearby sites can straddle borders and a held-out category can map to
  missing, so this is evidence for modest transfer under one partition.
- **Interactions were less consistent.** The extra joint categories
  gained 64 correct classifications over Pair. The first two folds gained
  161 and 55 cases, while the other three lost 73, 13 and 66. Fold 1
  accounted for more than the total net improvement. The pooled gain of
  0.13 points included 60 more correctly identified functional points and
  four more non-functional ones. Repair detections were unchanged. In
  Kilimanjaro the joint categories lost 76 correct classifications relative
  to Pair; in Mbeya they gained 97. Keep this contrast under review.
- The combined interaction pipeline had the highest mean and pooled
  accuracy, with the smallest fold SD. It still lost to Pair in three folds
  and eleven regions. The 0.50-point pooled advantage over Control is small
  beside the 9.27-point shift versus its own stratified run.

#### Which regions were difficult?

This table gives aggregate accuracy (%) for each named validation region.
Largest class is its most frequent true label's share. Its size describes
how much class mix alone might affect accuracy. It uses validation labels
only for interpretation. Each region in a fold shares that fold's fitted
model with the other validation regions.

| Region | Fold | n | Largest class % | Repair share % | Control | Text | Spatial | Pair | Interactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kigoma | 2 | 2238 | 48.17 | 21.22 | 54.29 | 54.38 | 54.65 | 53.71 | 54.69 |
| Mbeya | 1 | 3739 | 50.04 | 10.70 | 59.64 | 60.63 | 61.27 | 60.36 | 62.96 |
| Dodoma | 1 | 1754 | 45.72 | 9.81 | 62.09 | 63.17 | 63.91 | 64.20 | 68.13 |
| Mara | 2 | 1591 | 52.67 | 2.70 | 62.16 | 61.79 | 62.29 | 61.53 | 62.92 |
| Mwanza | 4 | 2493 | 48.50 | 5.58 | 65.46 | 68.83 | 66.23 | 68.31 | 67.11 |
| Rukwa | 5 | 1460 | 53.22 | 7.26 | 66.23 | 67.05 | 67.33 | 67.47 | 66.58 |
| Kagera | 2 | 2652 | 51.89 | 9.31 | 66.29 | 65.35 | 66.21 | 66.40 | 66.44 |
| Shinyanga | 5 | 4001 | 56.09 | 12.92 | 67.88 | 68.48 | 68.43 | 68.03 | 67.53 |
| Kilimanjaro | 3 | 3519 | 59.85 | 7.64 | 68.49 | 68.66 | 68.74 | 69.14 | 66.98 |
| Arusha | 3 | 2660 | 68.65 | 5.15 | 68.61 | 67.78 | 68.76 | 69.14 | 68.12 |
| Tanga | 2 | 2064 | 56.59 | 2.57 | 69.33 | 69.38 | 69.48 | 69.77 | 69.53 |
| Morogoro | 3 | 3167 | 53.93 | 7.55 | 71.27 | 70.70 | 70.70 | 71.27 | 71.83 |
| Pwani | 5 | 2097 | 59.32 | 1.53 | 72.29 | 71.58 | 72.29 | 71.86 | 71.24 |
| Tabora | 3 | 1577 | 55.29 | 2.22 | 72.48 | 72.54 | 72.92 | 72.73 | 73.49 |
| Mtwara | 4 | 1359 | 61.74 | 7.14 | 73.44 | 73.14 | 74.61 | 73.73 | 73.58 |
| Lindi | 1 | 1197 | 63.41 | 6.43 | 74.77 | 74.77 | 76.27 | 75.61 | 74.85 |
| Manyara | 1 | 1260 | 62.38 | 5.71 | 75.08 | 73.81 | 73.89 | 74.37 | 74.68 |
| Singida | 2 | 1645 | 47.48 | 6.26 | 76.96 | 76.47 | 78.12 | 77.45 | 78.36 |
| Ruvuma | 4 | 2089 | 55.19 | 6.37 | 79.66 | 78.89 | 79.56 | 79.46 | 80.52 |
| Dar es Salaam | 4 | 662 | 55.59 | 0.45 | 82.18 | 82.33 | 82.33 | 82.63 | 82.18 |
| Iringa | 5 | 4296 | 77.89 | 2.44 | 86.85 | 87.57 | 85.75 | 86.43 | 85.96 |

**Kigoma** was hardest under all five pipelines (about 54–55%). Repair
cases accounted for 475 of 2,238 points (21.22%), almost triple the overall
share. The control missed all 475 and assigned 426 of 685 non-functional
points to functional. **Mbeya** was second hardest and **Mara** also stayed
below 63%. Mara's repair share was only 2.70%, so class imbalance alone
cannot account for every difficult region. The control called 443 of its
838 non-functional points functional. **Dodoma** went from 62.09% to
68.13% with the three-group pipeline. **Iringa** had the highest scores,
with a functional share of 77.89%. These regional differences can reflect
class mix, survey coverage and the other regions omitted with each one.

#### Audit trail and limitations

Local run prefixes link geographic results to stratified controls:

| Pipeline | Geographic | Stratified |
| --- | --- | --- |
| Control | `1541bc80` | `9403937b` |
| Text | `1158d078` | `eae81e40` |
| Spatial | `8b48a511` | `d91d63be` |
| Pair | `fbe5df90` | `977b8038` |
| Interactions | `34eaa747` | `3525e3c1` |

The standard runner logs region aliases and aggregate fold distributions.
For this approved assessment, an external read-only Python monitoring hook
observed the shared scorer immediately before confusion-matrix accumulation.
It grouped current validation counts by normalized region and retained only
local aggregate matrices. It did not change the fitted pipelines or expose
per-site predictions. The 25 region collections reproduced all 25 logged
fold accuracies, class supports and five pooled matrices. A standard rerun
supplies the fold report; the supplementary named-region table requires
equivalent aggregate observation during scoring.

One seed and five overlapping training sets do not establish a stable regional
ranking. The protocol simultaneously changes location coverage, category
availability, class proportions and training size. It cannot attribute the
drop to coordinates alone. The comparison also reuses candidates previously
screened on development labels. It provides a secondary check of robustness,
not a new basis for selecting the competition model or discarding predictors.

## Repair recall investigation

**The original geographic reference almost never issued a repair alert.**
This is visible in the predicted class counts before calculating any recall
ratio. The primary metric remains stratified accuracy. The region-disjoint
results address robustness to unseen regions.

### Diagnostic checks on the archived controls

Use the original LightGBM input schema and tree settings. Run prefixes
`9403937b` (stratified) and `1541bc80` (geographic) both covered 47,520
development rows in total, with true counts of 25,807 functional (F),
3,454 functional needs repair (R) and 18,259 non functional (N).
The columns below are predictions in F / R / N order. The rows correspond
to true labels. The pooled matrices were read from the finished local runs.

| Control | Actual F → F / R / N | Actual R → F / R / N | Actual N → F / R / N | Predicted F / R / N |
| --- | --- | --- | --- | --- |
| Stratified | 22601 / 727 / 2479 | 1768 / 1135 / 551 | 3903 / 321 / 14035 | 28272 / 2183 / 17065 |
| Region-grouped | 21906 / 3 / 3898 | 2536 / 1 / 917 | 6937 / 7 / 11315 | 31379 / 11 / 16130 |

The geographic matrices below sum across the saved regional counts in
each validation fold. They exactly reproduce pooled counts, archived fold
accuracy and class recalls. Each forecast is counted once. R train support
is the number available to fit that fold.

| Fold | R train support | Actual F / R / N | Predicted F / R / N | R hits | False R alerts |
| --- | ---: | --- | --- | ---: | ---: |
| 1 | 2,733 | 3820 / 721 / 3409 | 4386 / 0 / 3564 | 0 | 0 |
| 2 | 2,533 | 5113 / 921 / 4156 | 6929 / 2 / 3259 | 0 | 2 |
| 3 | 2,774 | 6310 / 680 / 3933 | 7884 / 4 / 3035 | 0 | 4 |
| 4 | 3,082 | 3153 / 372 / 3078 | 3350 / 4 / 3249 | 1 | 3 |
| 5 | 2,694 | 7411 / 760 / 3683 | 8830 / 1 / 3023 | 0 | 1 |

The validation repair share varies from 5.63% to 9.07% across folds
and from 0.45% in Dar es Salaam to 21.22% in Kigoma. All geographic training
folds have thousands of repair labels. Stratified repair recall ranges from
31.11% to 34.59%. Only geographic fold 4 detected any repair case. Its
1/372 recall accounts for the 0.054% equal-fold average. Pooled recall is
1/3,454 (0.029%). The reference made 1,048 false repair alerts under
stratification and 10 under grouping. The latter reflects a near absence of
alerts. It does not show that repairs can be ruled out reliably.

### Scoring and category audit

The original pipeline sends class names directly to LightGBM. The integer
target encoder is exclusive to XGBoost. Synthetic checks present the three
classes in a different order from the report, compare native probability
argmax decoded through the fitted class vocabulary with the pipeline's output,
and verify all three predictions. An asymmetric example verifies the alert
column, missed repairs, class metrics and zero-prediction rule independently.

The training vocabulary determines categorical codes in every fold. A
held-out level and an actual null both receive the missing code −1. A
synthetic probe verifies identical probabilities when an unseen level is
replaced by missing, under both weighting choices. It also checks that known
levels keep their codes. A region never observed in training therefore loses
its direct regional category. Other local identifiers can also lose support.

The archived matrices rule out a simple reporting-axis error. The same
class path successfully detected 1,135 repair cases under stratification.
These observations favor a transfer problem involving local category support,
prevalence and the minority decision boundary. They do not prove a specific
cause. Historical controls did not persist fitted trees or probabilities.
Synthetic checks cannot retrospectively inspect a historical tree.

### Fixed class-weight comparison

Only with explicit training approval, set `GEOGRAPHIC` to the full ID of the
finished unweighted geographic reference from the tracking store. The runner
follows its link to the original stratified reference. It checks both clean
runs, original predictors, partition and CV parameters, model settings,
package versions, database modification time, class and fold supports,
precision/recall histories and pooled counts before fitting either candidate.
The geographic assignment report must match exactly. Historical row IDs were
not logged. Deterministic reconstruction and agreement of all available
aggregates are evidence of matching folds, without a historical key digest.

```sh
source .venv/bin/activate
make repair-check GEOGRAPHIC="$GEOGRAPHIC"
```

This command schedules exactly two development CV runs, primary stratified
first and secondary geographic second. Keep the existing 39 predictors,
native fold-local preprocessing, seed, tree parameters and prediction rule.
The sole estimator change is `class_weight="balanced"`. Each training fold
assigns weight n / (3 × class count) using its own labels. Validation points
each contribute once without weights. Interpret these scores under the
original class distribution. Weighted model outputs are not calibrated
estimates of maintenance demand.

The local `-repair-check` experiment links each run to its matched control.
Check aggregate fold diagnostics in `audit/fold_1.json` through
`audit/fold_5.json`, including training weights, vocabulary order, missing
and unseen counts, class support, and confusion counts. Native label decoding
and categorical handling must agree before the fold is logged. Review
`pooled.*`, `control.*`, `change.*`, fold score differences in percentage
points, fit seconds and elapsed time. False alerts are F → R plus N → R.
Their rate divides by all actual F and N cases. Scores use the known class
order and zero precision when a class receives no alerts. Logged matrices
and aggregate diagnostics contain no site IDs or individual predictions.

### Matched development results

**Keep the unweighted model as the primary competition baseline.** Class
weighting improved repair recall under stratification but reduced accuracy
in every fold. Across unseen regions it recovered just 13 additional repair
cases and produced 155 additional false repair alerts. The two comparisons
answer different questions. Pair corresponding folds only within a protocol.

Both controls passed compatibility checks before fitting at clean revision
`caefd41`. The stratified comparison used `9403937b` and the geographic
comparison used `1541bc80` (local run prefixes). The geographic control
points to that same stratified control. The original source for development
loading, LightGBM and group assignment was unchanged. Development support,
recorded score histories, configuration, seed and dependency checks agreed.
The reconstructed geographic assignment report matched the original.
The archived controls lack membership fingerprints. Aggregate agreement
cannot independently verify historical membership at row level.

The new runs are `4529a796` and `a743035d`. Both finished all five folds
without captured fit warnings. The earlier interrupted run `78fccd83`
was marked KILLED after process exit with no saved validation scores. It
contributes no evidence. The only changed estimator parameter was
`class_weight`. There was no resampling, threshold adjustment or search.

#### Performance and time

Percentages below are recomputed from pooled validation matrices on the
same 47,520 development points. Fit seconds include fold-local transforms.
Elapsed seconds also include scoring, instrumentation and incremental logging.
The new audits perform a second probability check outside the fit timer.
Timings represent individual local runs under varying machine load.

| Protocol | Weighting | Accuracy | Macro F1 | Balanced accuracy | Fit s | Elapsed s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stratified | None | 79.484% | 67.773% | 65.768% | 69.5 | 84.7 |
| Stratified | Balanced | 76.004% | 66.949% | 70.080% | 81.9 | 103.7 |
| Geographic | None | 69.912% | 47.492% | 48.961% | 72.3 | 86.9 |
| Geographic | Balanced | 69.000% | 47.390% | 48.80% | 69.8 | 89.8 |

Pooled precision / recall in percent, in the same class order as above.

| Protocol | Weighting | F | R | N |
| --- | --- | ---: | ---: | ---: |
| Stratified | None | 79.94 / 87.58 | 51.99 / 32.86 | 82.24 / 76.87 |
| Stratified | Balanced | 82.66 / 77.87 | 33.76 / 55.04 | 80.34 / 77.33 |
| Geographic | None | 69.81 / 84.88 | 9.09 / 0.029 | 70.15 / 61.97 |
| Geographic | Balanced | 70.56 / 81.06 | 7.82 / 0.405 | 67.01 / 64.93 |

The two weighted confusion matrices use the same true-row convention as the
archived controls. The final column gives pooled prediction counts. Actual
class totals stayed fixed at 25,807 / 3,454 / 18,259 (54.31 / 7.27 / 38.42%).

| Balanced run | True F → F / R / N | True R → F / R / N | True N → F / R / N | Predicted F / R / N |
| --- | --- | --- | --- | --- |
| Stratified | 20096 / 2725 / 2986 | 1083 / 1901 / 470 | 3134 / 1005 / 14120 | 24313 / 5631 / 17576 |
| Geographic | 20920 / 111 / 4776 | 2380 / 14 / 1060 | 6350 / 54 / 11855 | 29650 / 179 / 17691 |

#### Operating cost of repair alerts

| Protocol | Weights | Alerts | Correct repairs | Missed repairs | False alerts | False-positive rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stratified | None | 2,183 | 1,135 | 2,319 | 1,048 | 2.378% |
| Stratified | Balanced | 5,631 | 1,901 | 1,553 | 3,730 | 8.465% |
| Geographic | None | 11 | 1 | 3,453 | 10 | 0.023% |
| Geographic | Balanced | 179 | 14 | 3,440 | 165 | 0.374% |

- **Primary CV:** Repair recall rose 22.18 percentage points. The net 766
  additional hits came with 2,682 additional false alerts. Functional recall
  fell 9.71 points. Balanced accuracy improved 4.31 points while macro F1
  declined 0.82 and accuracy fell 3.48. About two thirds of alerts were false.
- **Unseen regions:** Repair recall increased from 0.029% to 0.405%, a gain
  of 0.376 points. The model still missed 99.59% of repair cases. It correctly
  classified 986 fewer functional points and 540 more non-functional points.
  Including the 13 extra repair hits gives a net loss of 433 correct decisions,
  or 0.91 accuracy points. Both pooled macro F1 and balanced accuracy declined.
  The marginal exchange was about 12 additional false alerts per additional
  correct repair classification. These are aggregate differences, not counts
  of specific points changing categories.

#### Fold consistency and implementation audit

Each cell shows unweighted → weighted repair detections against true support.
Geographic weighted alerts include hits and false alarms. Accuracy differences
are weighted minus control in percentage points on each corresponding fold.

| Step | Stratified repairs | Stratified Δ accuracy | Geographic repairs | Geographic alerts | Geographic Δ accuracy |
| --- | --- | ---: | --- | ---: | ---: |
| 1 | 223 → 370 / 690 | −3.914 | 0 → 4 / 721 | 21 | −1.698 |
| 2 | 225 → 381 / 691 | −3.683 | 0 → 4 / 921 | 40 | −0.599 |
| 3 | 239 → 380 / 691 | −3.451 | 0 → 1 / 680 | 33 | −0.952 |
| 4 | 233 → 387 / 691 | −3.167 | 1 → 2 / 372 | 32 | −1.833 |
| 5 | 215 → 383 / 691 | −3.188 | 0 → 3 / 760 | 53 | −0.101 |

The geographic folds have unequal sizes. Equal-fold mean accuracy moved from
69.75% to 68.71%, while pooled accuracy moved from 69.91% to 69.00%.
Mean repair recall rose from 0.054% to 0.414%. Every fold gained some repair
hits and lost accuracy under both protocols. The stratified task still dominates
model comparisons.

The ten weighted folds had zero decoding or categorical mismatches. Native
probability argmax agreed with the class names returned by the pipeline.
The recorded repair weights ranged from 4.58 to 4.59 under stratification
and 4.40 to 4.91 under geographic isolation. The following validation counts
are unseen non-null levels relative to each training vocabulary, summed over
folds. The same field can lose support because of location or collection practice.

| Categorical field | Stratified unseen | Geographic unseen |
| --- | ---: | ---: |
| region | 0 | 47,520 |
| region_code | 1 | 36,057 |
| lga | 1 | 47,520 |
| ward | 68 | 43,936 |
| installer | 1,087 | 13,940 |
| funder | 957 | 14,397 |

The mean repair score among actual repair cases ranged from 0.488 to 0.508
by stratified fold and 0.043 to 0.059 by geographic fold. The latter low
scores persisted despite increased training weight. Missing geographic context
and regional differences remain plausible contributors. These observations
cannot isolate their effects or establish calibration. The archived unweighted
models have no saved category vocabularies or score distributions to inspect.

### Fold fingerprints for future comparison

A local Python 3.13 monitoring callback observed the split arrays as the
committed evaluator was entered, after both reference checks and before
fitting. This kept the implementation revision clean. Each new MLflow run
contains `fold_fingerprints.json` with the development digest, step numbers,
sizes and SHA-256 values for training and validation membership and order.
The observer also logged its source digest. The roles partitioned the same
development population and validation covered each key exactly once.

To recompute a digest, convert keys to strings, sort lexicographically for
membership or preserve splitter order for an ordered check. Serialize the
array via `json.dumps(items, ensure_ascii=False, separators=(',', ':'))`,
encode UTF-8 and take SHA-256. No key list or individual prediction was
written. The observer was external to the training commit. The Make target
alone does not emit this extra artifact. These digests check future split
identity, without certifying unchanged feature content or proving historical
row-level equality.

## Next experiments

Stop for review. Keep stratified accuracy primary and geographic performance
secondary. The holdout and competition test features remain sealed. No tuning
or submission is authorized by this comparison.

## Next experiments

Wait for the repair comparison review before any further modeling.

For CI, start with a GitHub Actions pull request job on Python 3.13.
Run Ruff lint and format checks through a planned `make lint` target and
run `make test`. The synthetic build runs as part of the test suite. Temporary fixtures let contributors verify the pipeline
without competition access. Keep databases, run logs and predictions out
of Git and CI artifacts.

## Final evaluation

Evaluate the selected pipeline once on the sealed holdout. After approval,
refit on the full labeled set and validate the submission against the template
before exporting predictions under `submissions/`.
