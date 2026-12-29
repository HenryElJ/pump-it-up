"""Log selected paired runs to a private, local MLflow experiment."""

import argparse
import os
import platform
import subprocess
from importlib.metadata import distributions
from pathlib import Path

from .baseline import (
    DEFAULT_MODELS, LABELS, build_pipeline, candidates, development_folds, evaluate, predictors,
)
from .eda import load_development, SEED, TARGET

EXPERIMENT = "water-point-baselines"
STORE = Path("data/derived/mlflow")


def local_client(directory):
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    from mlflow import MlflowClient

    directory = directory.resolve()
    artifacts = directory / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{directory / 'tracking.db'}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        experiment_id = client.create_experiment(EXPERIMENT, artifact_location=artifacts.as_uri())
    else:
        if experiment.artifact_location != artifacts.as_uri():
            raise ValueError("Unexpected baseline artifact location")
        experiment_id = experiment.experiment_id
    return client, experiment_id


def metadata(models):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    return {
        "command": "make train MODELS='" + " ".join(models) + "'",
        "git_revision": revision,
        "dirty_tree": dirty,
        "python": platform.python_version(),
        "platform": platform.system() + "-" + platform.machine(),
        "seed": SEED,
        "partition": "string id sorted, stratified 80/20, development only",
        "cv": "StratifiedKFold(5, shuffle=True)",
        "numeric": "median, retain empty columns, StandardScaler",
        "categorical": "string, __MISSING__, sparse one-hot, ignore unknown",
        "date_recorded": "ISO day as category",
        "booleans": "categorical",
        "placeholders": "retain observed markers and zeros",
        "zero_division": 0,
    }


def select_models(names):
    available = candidates()
    if not names or len(set(names)) != len(names):
        raise ValueError("Select each candidate at most once and supply at least one")
    unknown = set(names) - available.keys()
    if unknown:
        raise ValueError(f"Unknown candidates: {sorted(unknown)}")
    return {name: available[name] for name in names}


def train(database, directory=STORE, models=DEFAULT_MODELS):
    selected = select_models(models)
    frame = load_development(database, verify_staged=False)
    features = predictors(frame)
    target = frame[TARGET]
    folds = development_folds(target)
    client, experiment_id = local_client(directory)
    params = metadata(models)
    packages = {dist.name: dist.version for dist in distributions()}
    for name, estimator in selected.items():
        run = client.create_run(experiment_id, run_name=name)
        run_id = run.info.run_id
        try:
            configuration = {**params, "model": type(estimator).__name__, **estimator.get_params()}
            for key, value in configuration.items():
                client.log_param(run_id, key, str(value))
            client.log_dict(run_id, packages, "versions.json")
            pipeline = build_pipeline(features, estimator)
            results, matrix = evaluate(pipeline, features, target, folds)
            for fold, row in enumerate(results.to_dict("records"), start=1):
                for key, value in row.items():
                    client.log_metric(run_id, f"fold.{key}", value, step=fold)
            summary = results.mean().to_frame("mean")
            summary["std"] = results.std(ddof=0)
            for key, row in summary.iterrows():
                client.log_metric(run_id, f"mean.{key}", row["mean"])
                client.log_metric(run_id, f"std.{key}", row["std"])
            for key in ("fit_seconds", "fit_warnings", "convergence_warnings"):
                client.log_metric(run_id, f"total.{key}", float(results[key].sum()))
            client.log_dict(run_id, {
                "actual_rows": list(LABELS),
                "predicted_columns": list(LABELS),
                "counts": matrix.tolist(),
            }, "confusion_matrix.json")
            print(name, run_id, summary.to_string(), matrix, sep="\n", flush=True)
        except BaseException:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(candidates()), default=DEFAULT_MODELS)
    args = parser.parse_args()
    train(Path(os.environ.get("PUMPS_DB", "data/derived/pumps.duckdb")), models=args.models)
