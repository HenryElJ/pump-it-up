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
from .geography import CONFIGURATIONS, pooled_scores, region_folds
from .repair import audit_fold, repair_counts, verify_folds

EXPERIMENT = "water-point-baselines"
STORE = Path("data/derived/mlflow")


def local_client(directory, experiment_name=EXPERIMENT):
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    from mlflow import MlflowClient

    directory = directory.resolve()
    artifacts = directory / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{directory / 'tracking.db'}")
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(experiment_name, artifact_location=artifacts.as_uri())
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


def reference_scores(client, experiment_id, run_id, expected, versions, *, control=None, features="reference"):
    """Reuse only aggregate validation scores from a compatible, clean LightGBM control."""
    run = client.get_run(run_id)
    params = run.data.params
    if (run.info.experiment_id != experiment_id or run.info.status != "FINISHED"
            or params.get("reference_run") != (control or run_id) or params.get("feature_groups") != features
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


def stratified_controls(client, experiment_id, reference_id, expected, versions, support):
    """Match the five original runs before fitting anything. Split strategies are unpaired."""
    # get_run validates the ID before it is used in the experiment filter.
    reference_scores(client, experiment_id, reference_id, expected, versions)
    runs = client.search_runs([experiment_id], filter_string=(
        f"params.reference_run = '{reference_id}' AND attributes.status = 'FINISHED'"
    ))
    controls = {}
    for groups in CONFIGURATIONS:
        key = ",".join(groups) or "reference"
        matches = [r for r in runs if r.data.params.get("feature_groups") == key
                   and r.data.params["cv"] == expected["cv"]]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one matched stratified run for {key}")
        uid = matches[0].info.run_id
        config = expected.copy()
        if "normalize" in groups:
            config["placeholders"] = "normalize spacing and case, blank to missing"
            config["text_columns"] = ",".join(TEXT)
        history = reference_scores(client, experiment_id, uid, config, versions,
                                   control=reference_id, features=key)
        path = client.download_artifacts(uid, "confusion_matrix.json")
        matrix = json.loads(Path(path).read_text())
        if (matrix["actual_rows"] != list(LABELS) or matrix["predicted_columns"] != list(LABELS)
                or list(map(sum, matrix["counts"])) != support):
            raise ValueError("Class order or development support changed")
        controls[groups] = (uid, history.mean().to_dict(), pooled_scores(matrix["counts"]))
    return controls


def train(database, directory=STORE, models=DEFAULT_MODELS, *, groups=None, combine=False,
          comparison=None, reference_run=None, geographic=False, repair_check=False):
    if repair_check:
        if models != DEFAULT_MODELS or not reference_run or comparison or groups is not None or combine or geographic:
            raise ValueError("Supply only the completed geographic LightGBM control ID")
        models = ("lightgbm",)
    elif geographic:
        if models != DEFAULT_MODELS or not reference_run or comparison is not None or groups is not None or combine:
            raise ValueError("Geographic validation requires only the original feature reference ID")
        models = ("lightgbm",)
    elif comparison is not None:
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
    assignment = None
    if geographic:
        folds, assignment = region_folds(target, features["region"])
    else:
        folds = development_folds(target)
    client, experiment_id = local_client(directory)
    params = metadata(models)
    packages = {dist.name: dist.version for dist in distributions()}
    reference = None
    reference_id = None
    if groups is not None:
        params["command"] = "make features GROUPS='" + " ".join(groups) + "'" + (" COMBINE=1" if combine else "")

    if repair_check:
        # Validate both archived controls before fitting either weighted pipeline.
        geo_client, geo_experiment = local_client(directory, EXPERIMENT + "-geographic")
        old_geo = geo_client.get_run(reference_run)
        original = old_geo.data.params["stratified_run"]
        estimator = selected["lightgbm"]
        expected = {
            **params, **preprocessing("lightgbm"), "model": type(estimator).__name__,
            **estimator.get_params(),
        }
        geo_params = {
            "cv": "StratifiedGroupKFold(5, shuffle=True)", "group_column": "region",
            "validation_role": "secondary geographic robustness",
            "stratified_reference": original, "stratified_run": original,
        }
        grouped, assignment = region_folds(target, features["region"])
        controls = []
        for exp, uid, split, spec, report in (
            (experiment_id, original, folds, {}, None),
            (geo_experiment, reference_run, grouped, geo_params, assignment),
        ):
            if Path(database).stat().st_mtime * 1000 > client.get_run(uid).info.start_time:
                raise ValueError("Development database changed since control fit")
            history = reference_scores(client, exp, uid, {**expected, **spec}, packages)
            aggregate = verify_folds(client, uid, history, target, split, report)
            controls.append((uid, history, aggregate))
        params.update({
            "command": f"make repair-check GEOGRAPHIC={reference_run}",
            "weight_rule": "training-fold n / (3 * class count)",
            "unweighted_stratified": original,
            "unweighted_geographic": reference_run,
        })
        estimator.set_params(class_weight="balanced")
        client, experiment_id = local_client(directory, EXPERIMENT + "-repair-check")

    if geographic:
        estimator = selected["lightgbm"]
        controls = stratified_controls(client, experiment_id, reference_run, {
            **params, **preprocessing("lightgbm"), "model": type(estimator).__name__,
            **estimator.get_params(),
        }, packages, assignment["development"]["counts"])
        client, experiment_id = local_client(directory, EXPERIMENT + "-geographic")
        params.update({
            "command": f"make geographic REFERENCE={reference_run}",
            "cv": "StratifiedGroupKFold(5, shuffle=True)",
            "group_column": "region", "validation_role": "secondary geographic robustness",
            "stratified_reference": reference_run,
        })

    if comparison is not None:
        params["command"] = f"make paired-features TRIAL={comparison} REFERENCE={reference_run}"
        estimator = selected["lightgbm"]
        reference_id = reference_run
        reference = reference_scores(client, experiment_id, reference_id, {
            **params, **preprocessing("lightgbm"), "model": type(estimator).__name__,
            **estimator.get_params(),
        }, packages)

    def run_candidate(name, estimator, changes=None, *, matched=None):
        title = name if changes is None else "lightgbm_" + ("+".join(changes) or "reference")
        if repair_check:
            title = "lightgbm_balanced_" + ("geographic" if geographic else "stratified")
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
            if repair_check:
                old_pooled = matched
                configuration["matched_control"] = reference_id
            elif geographic:
                historical, old_mean, old_pooled = controls[changes]
                configuration["stratified_run"] = historical
            if geographic:
                client.log_dict(run_id, assignment, "region_folds.json")
                client.log_metric(run_id, "region_count", assignment["region_count"])
            for key, value in configuration.items():
                client.log_param(run_id, key, str(value))
            client.log_dict(run_id, packages, "versions.json")

            def record_fold(step, metrics):
                if geographic:
                    record = assignment["folds"][step - 1]
                    metrics["train_size"] = record["train"]["size"]
                    metrics["validation_size"] = record["validation"]["size"]
                    metrics["region_overlap"] = record["overlap"]
                    metrics["validation_regions"] = len(record["validation_regions"])
                    for label, share in zip(LABELS, record["validation"]["shares"], strict=True):
                        metrics["share_" + label.replace(" ", "_")] = share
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

            def diagnose(step, model, validation, training_labels, actual, predicted):
                report = audit_fold(model, validation, training_labels, actual, predicted)
                client.log_dict(run_id, report, f"audit/fold_{step}.json")
                for key, value in repair_counts(report["counts"]).items():
                    client.log_metric(run_id, "fold." + key, value, step=step)

            hooks = {"audit": diagnose} if repair_check else {}
            results, matrix = evaluate(pipeline, features, target, folds, on_fold=record_fold, **hooks)
            client.log_metric(run_id, "total.elapsed_seconds", perf_counter() - start)
            summary = results.mean().to_frame("mean")
            summary["std"] = results.std(ddof=0)
            for key, row in summary.iterrows():
                client.log_metric(run_id, f"mean.{key}", row["mean"])
                client.log_metric(run_id, f"std.{key}", row["std"])
            for key in ("fit_seconds", "fit_warnings", "convergence_warnings"):
                client.log_metric(run_id, f"total.{key}", float(results[key].sum()))
            if geographic and matrix.sum(axis=1).tolist() != assignment["development"]["counts"]:
                raise ValueError("Pooled validation counts do not match development support")
            if geographic or repair_check:
                pooled = pooled_scores(matrix)
                if repair_check:
                    pooled.update(repair_counts(matrix))
                for key, value in pooled.items():
                    client.log_metric(run_id, "pooled." + key, float(value))
                    if repair_check:
                        client.log_metric(run_id, "control." + key, float(old_pooled[key]))
                        client.log_metric(run_id, "change." + key, float(value - old_pooled[key]))
                    else:
                        client.log_metric(run_id, "shift.pooled_" + key + "_pp",
                                          100 * (value - old_pooled[key]))
                        client.log_metric(run_id, "shift.mean_" + key + "_pp",
                                          100 * (summary.loc[key, "mean"] - old_mean[key]))
                print(f"{title} mean accuracy={results.accuracy.mean():.5f} "
                      f"pooled accuracy={pooled['accuracy']:.5f}", flush=True)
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

    if repair_check:
        reference_id, reference, matched = controls[0]
        run_candidate("lightgbm", estimator, (), matched=matched)
        geographic = True
        params.update(geo_params)
        folds = grouped
        reference_id, reference, matched = controls[1]
        run_candidate("lightgbm", estimator, (), matched=matched)
        return

    if geographic:
        # Only candidates within this protocol share paired validation folds.
        for change in CONFIGURATIONS:
            uid, results = run_candidate("lightgbm", selected["lightgbm"], change)
            if not change:
                reference_id = uid
                reference = results.filter(regex="^(accuracy|balanced_accuracy|macro_f1|precision_.+|recall_.+)$")
        return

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
    choice.add_argument("--repair-check", action="store_true", help="Only the two fixed balanced fits")
    choice.add_argument("--geographic", action="store_true", help="Secondary region-disjoint validation")
    choice.add_argument("--comparison", choices=COMPARISONS)
    parser.add_argument("--reference-run", help="Original stratified LightGBM feature control ID")
    parser.add_argument("--combine", action="store_true", help="Also test jointly qualifying feature groups")
    args = parser.parse_args()
    groups = GROUPS if args.features == [] else args.features
    if args.combine and groups is None:
        parser.error("--combine requires --features")
    train(Path(os.environ.get("PUMPS_DB", "data/derived/pumps.duckdb")), models=args.models,
          groups=groups, combine=args.combine, comparison=args.comparison, reference_run=args.reference_run,
          geographic=args.geographic, repair_check=args.repair_check)
