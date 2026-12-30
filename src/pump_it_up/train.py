"""Log selected paired runs to a private, local MLflow experiment."""

import argparse
import json
import os
import platform
import signal
import subprocess
from importlib.metadata import distributions
from pathlib import Path
from time import perf_counter

import pandas as pd

from .baseline import (
    DEFAULT_MODELS, LABELS, build_pipeline, candidates, development_folds, evaluate, predictors,
)
from .boosting import BOOSTERS, CPU_WORKERS, native_pipeline
from .eda import load_development, SEED, TARGET
from .features import GROUPS, RARE_MIN, TEXT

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
    unknown = set(names) - available.keys() - BOOSTERS.keys()
    if unknown:
        raise ValueError(f"Unknown candidates: {sorted(unknown)}")
    return {name: BOOSTERS[name]() if name in BOOSTERS else available[name] for name in names}


def preprocessing(name):
    if name not in BOOSTERS:
        return {}
    return {
        "cpu_workers": CPU_WORKERS,
        "numeric": "float32, native missing, unscaled",
        "categorical": (
            "native string with __MISSING__, unseen strings retained"
            if name == "catboost" else "native unordered fold categories, unseen to missing"
        ),
        "target_encoding": "fold-local label index" if name == "xgboost" else "class names",
    }


def qualifies(results):
    """Fixed development-only screen; a measured gain is not a significance test."""
    return (
        results["delta_accuracy_pp"].mean() > 0
        and results["delta_accuracy_pp"].gt(0).sum() >= 3
        and results["delta_macro_f1_pp"].mean() >= 0
        and results["delta_recall_functional_needs_repair_pp"].mean() >= 0
    )


# Predeclared follow-up contrasts. Construction is a domain-motivated exception.
PAIR = ("normalize", "spatial")
COMPARISONS = {
    "pair": PAIR,
    "interactions": (*PAIR, "interactions"),
    "construction": (*PAIR, "construction"),
}


def reference_scores(client, experiment_id, run_id, expected, versions):
    """Reuse only aggregate validation scores from a compatible, clean LightGBM control."""
    run = client.get_run(run_id)
    params = run.data.params
    if (run.info.experiment_id != experiment_id or run.info.status != "FINISHED"
            or params.get("reference_run") != run_id or params.get("feature_groups") != "reference"
            or params.get("dirty_tree") != "False" or run.data.metrics.get("completed_folds") != 5):
        raise ValueError("Expected a complete clean feature reference from this experiment")
    for key, value in expected.items():
        if key not in {"command", "git_revision"} and params.get(key) != str(value):
            raise ValueError(f"Reference configuration differs at {key}")
    historical = json.loads(Path(client.download_artifacts(run_id, "versions.json")).read_text())
    for key in ("lightgbm", "scikit-learn", "numpy", "pandas", "duckdb"):
        if historical[key] != versions[key]:
            raise ValueError(f"Reference version differs for {key}")
    columns = {}
    scores = ["accuracy", "macro_f1", "balanced_accuracy"]
    for label in LABELS:
        scores.extend([f"{measure}_{label.replace(' ', '_')}" for measure in ("precision", "recall")])
    for key in scores:
        history = sorted(client.get_metric_history(run_id, "fold." + key), key=lambda m: m.step)
        if [m.step for m in history] != list(range(1, 6)):
            raise ValueError(f"Incomplete or duplicate reference steps for {key}")
        columns[key] = [m.value for m in history]
    return pd.DataFrame(columns)


def train(database, directory=STORE, models=DEFAULT_MODELS, *, groups=None, combine=False,
          comparison=None, reference_run=None):
    if comparison is not None:
        if (comparison not in COMPARISONS or not reference_run or models != DEFAULT_MODELS
                or groups is not None or combine):
            raise ValueError("Choose one named comparison and its paired reference only")
        models = ("lightgbm",)
    elif reference_run is not None:
        raise ValueError("A reference run requires a named comparison")
    if groups is not None:
        if models != DEFAULT_MODELS or not groups or set(groups) - set(GROUPS):
            raise ValueError("Select known feature groups for the fixed LightGBM comparison")
        if len(set(groups)) != len(groups):
            raise ValueError("Select each feature group once")
        models = ("lightgbm",)
    elif combine:
        raise ValueError("Combining requires individual feature trials")
    selected = select_models(models)
    frame = load_development(database, verify_staged=False)
    features = predictors(frame)
    target = frame[TARGET]
    folds = development_folds(target)
    client, experiment_id = local_client(directory)
    params = metadata(models)
    packages = {dist.name: dist.version for dist in distributions()}
    reference = None
    reference_id = None
    if groups is not None:
        params["command"] = "make features GROUPS='" + " ".join(groups) + "'" + (" COMBINE=1" if combine else "")

    if comparison is not None:
        params["command"] = f"make paired-features TRIAL={comparison} REFERENCE={reference_run}"
        estimator = selected["lightgbm"]
        reference_id = reference_run
        reference = reference_scores(client, experiment_id, reference_id, {
            **params, **preprocessing("lightgbm"), "model": type(estimator).__name__,
            **estimator.get_params(),
        }, packages)

    def run_candidate(name, estimator, changes=None):
        title = name if changes is None else "lightgbm_" + ("+".join(changes) or "reference")
        run = client.create_run(experiment_id, run_name=title)
        run_id = run.info.run_id
        try:
            start = perf_counter()
            print(f"{title} {run_id} starting {len(folds)} folds", flush=True)
            pipeline = (native_pipeline(name, features, estimator, groups=changes) if name in BOOSTERS
                        else build_pipeline(features, estimator))
            configuration = {
                **params, **preprocessing(name), "model": type(estimator).__name__,
                **estimator.get_params(),
            }
            if changes is not None:
                configuration["feature_groups"] = ",".join(changes) or "reference"
                configuration["reference_run"] = reference_id or run_id
                if "calendar" in changes:
                    configuration["date_recorded"] = "calendar year, month, weekday, invalid flag"
                if "normalize" in changes:
                    configuration["placeholders"] = "normalize spacing and case, blank to missing"
                if "rare" in changes:
                    configuration["minimum_level_count"] = RARE_MIN
                if {"rare", "normalize", "frequency"}.intersection(changes):
                    configuration["text_columns"] = ",".join(TEXT)
            for key, value in configuration.items():
                client.log_param(run_id, key, str(value))
            client.log_dict(run_id, packages, "versions.json")

            def record_fold(step, metrics):
                if reference is not None:
                    # Append paired scores to this fold's summary before aggregation.
                    for key, value in reference.iloc[step - 1].items():
                        metrics[f"delta_{key}_pp"] = 100 * (metrics[key] - value)
                for key, value in metrics.items():
                    client.log_metric(run_id, f"fold.{key}", value, step=step)
                client.log_metric(run_id, "fold.elapsed_seconds", perf_counter() - start, step=step)
                client.log_metric(run_id, "completed_folds", step, step=step)
                print(
                    f"{title} fold {step}/{len(folds)} accuracy={metrics['accuracy']:.4f} "
                    f"fit={metrics['fit_seconds']:.2f}s elapsed={perf_counter() - start:.2f}s",
                    flush=True,
                )

            results, matrix = evaluate(pipeline, features, target, folds, on_fold=record_fold)
            client.log_metric(run_id, "total.elapsed_seconds", perf_counter() - start)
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
            print(title, run_id, summary.to_string(), matrix, sep="\n", flush=True)
        except (KeyboardInterrupt, SystemExit):
            client.set_terminated(run_id, status="KILLED")
            raise
        except BaseException:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id)
        return run_id, results

    if comparison is not None:
        run_candidate("lightgbm", selected["lightgbm"], COMPARISONS[comparison])
        return

    if groups is None:
        for name, estimator in selected.items():
            run_candidate(name, estimator)
        return

    estimator = selected["lightgbm"]
    reference_id, reference = run_candidate("lightgbm", estimator, ())
    reference = reference.filter(regex="^(accuracy|balanced_accuracy|macro_f1|precision_.+|recall_.+)$")
    winners = []
    for group in groups:
        _, results = run_candidate("lightgbm", estimator, (group,))
        if group != "no_quantity" and qualifies(results):
            winners.append(group)
    if combine and len(winners) >= 2:
        run_candidate("lightgbm", estimator, tuple(winners))


def interrupt_training(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt_training)
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--models", nargs="+", choices=[*candidates(), *BOOSTERS], default=DEFAULT_MODELS)
    choice.add_argument("--features", nargs="*", choices=GROUPS, help="LightGBM reference then single groups")
    choice.add_argument("--comparison", choices=COMPARISONS)
    parser.add_argument("--reference-run", help="Finished LightGBM feature reference ID")
    parser.add_argument("--combine", action="store_true", help="Also test jointly qualifying feature groups")
    args = parser.parse_args()
    groups = GROUPS if args.features == [] else args.features
    if args.combine and groups is None:
        parser.error("--combine requires --features")
    train(Path(os.environ.get("PUMPS_DB", "data/derived/pumps.duckdb")), models=args.models,
          groups=groups, combine=args.combine, comparison=args.comparison, reference_run=args.reference_run)
