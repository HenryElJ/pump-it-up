# Development guide

Target Python 3.13 on macOS 14 x86_64. Verify binary wheels and dependency
constraints before adding pins. Run commands from the repository root. Keep reusable
loading, preprocessing and modeling code in `src/`. Keep notebooks focused
on exploration and interpretation. Run them from a clean kernel before sharing.

## Data boundaries

- Use only files supplied by DrivenData for this competition. Treat `data/`
  as private, read-only input. Never overwrite or reformat the originals.
- Keep derived tables under `data/derived/`, fitted artifacts under `models/`
  and predictions under `submissions/`. Clear notebook outputs and remove
  embedded records before staging. Check the staged diff for private data.
- Align training features and labels by `id`. Require unique keys, identical
  ID sets and complete labels. Exclude both `id` and `status_group` from predictors.

## Pipeline boundaries

- Use `make test` with temporary synthetic inputs. Run `make ingest` only
  when private data access is authorized. Refresh all four DuckDB raw tables
  in one transaction so failed validation preserves the last good snapshot.
- Next, use dbt Core with dbt-duckdb for deterministic row-level SQL,
  explicit types and key, relationship and domain tests. Keep labels separate
  from predictors. Never compute population statistics or encodings in SQL.
- Add local MLflow tracking alongside baseline training. Put its SQLite store
  and artifacts under `data/derived/`. Log parameters, versions and metrics
  without input examples, individual predictions or raw records.
- Add Make targets as stages become runnable. Plan GitHub Actions on pull
  requests with Python 3.13, Ruff lint and format checks, synthetic ingestion
  and later dbt tests against a temporary database. Keep CI independent of
  competition downloads, private credentials and persistent tracking stores.

## Experiments

- Use seed `42` for splits, sampling and stochastic estimators. Define it
  once in shared code when implementing the baseline. Pass it explicitly to
  each random operation and reuse the same folds for comparisons.
- Split before data-driven exploration or feature selection. Fit all learned
  transforms inside a scikit-learn pipeline on each training fold only.
  Keep test features out of fitting and model selection.
- Record the command, Python and package versions, seed, split strategy,
  parameters and fold scores. Explain changes using validation results.
- Check submission columns, ID order, row count and allowed classes against
  the official template and training label vocabulary.

## Verification

Use synthetic fixtures in `tests/` for alignment, unseen categories, missing
values and submission ordering. Run `python -m unittest discover -s tests`
after code changes. Report checks run and any gaps. Ask before installing
packages, training, submitting predictions or publishing changes.

## Git workflow

- Create a descriptive feature branch for each task.
- Run all relevant tests before committing.
- Review staged changes for private data and credentials.
- Stage only files relevant to the task.
- Generate descriptive commit messages.
- Commit verified changes locally. Ask for explicit approval before pushing
  the feature branch.
- Never force-push or merge into main without approval.
- Do not commit raw data, model artifacts or submissions.
- If verification fails, stop and report the issue.
