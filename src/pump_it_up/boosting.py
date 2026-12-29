"""Small CPU-only multiclass baselines with native categorical predictors."""

import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from .baseline import predictors
from .eda import SEED

CPU_WORKERS = 2


def catboost():
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        loss_function="MultiClass", iterations=100, depth=6, learning_rate=0.1,
        random_seed=SEED, thread_count=CPU_WORKERS, task_type="CPU", max_ctr_complexity=1,
        allow_writing_files=False, verbose=False,
    )


def lightgbm():
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        objective="multiclass", n_estimators=100, num_leaves=31, learning_rate=0.1,
        random_state=SEED, n_jobs=CPU_WORKERS, max_bin=127, deterministic=True,
        force_col_wise=True, verbosity=-1,
    )


def xgboost():
    from xgboost import XGBClassifier

    return XGBClassifier(
        objective="multi:softprob", n_estimators=100, max_depth=5, learning_rate=0.1,
        random_state=SEED, n_jobs=CPU_WORKERS, tree_method="hist", max_bin=128,
        enable_categorical=True, device="cpu",
    )


BOOSTERS = {"catboost": catboost, "lightgbm": lightgbm, "xgboost": xgboost}


class NativeFrame(TransformerMixin, BaseEstimator):
    """CatBoost accepts strings. The histogram boosters need fold-local category codes."""

    def __init__(self, *, strings=False):
        self.strings = strings

    def fit(self, X, y=None):
        # Infer types from the transformed training fold, including any added columns.
        columns = predictors(X)
        self.n_features_in_ = columns.shape[1]
        numeric = columns.select_dtypes(include="number").columns
        self.categorical_ = [col for col in columns if col not in numeric]
        self.levels_ = {}
        if not self.strings:
            for column in self.categorical_:
                self.levels_[column] = pd.CategoricalDtype(X[column].astype("string").dropna().unique())
        return self

    def transform(self, X):
        frame = predictors(X)
        for column in frame:
            if column not in self.categorical_:
                frame[column] = X[column].astype("float32")
            elif self.strings:
                frame[column] = X[column].astype("string").fillna("__MISSING__").astype(object)
            else:
                frame[column] = X[column].astype("string").astype(self.levels_[column])
        return frame


class NativeClassifier(ClassifierMixin, BaseEstimator):
    """Adapt native fit and prediction conventions to the shared multiclass scorer."""

    def __init__(self, estimator, name):
        self.estimator = estimator
        self.name = name

    def fit(self, X, y):
        self.model_ = clone(self.estimator)
        options = {}
        if self.name == "catboost":
            # Keep list-valued cat_features out of CatBoost's sklearn clone parameters.
            options["cat_features"] = X.select_dtypes(include="object").columns.tolist()
        if self.name == "xgboost":
            self.encoder_ = LabelEncoder().fit(y)
            y = self.encoder_.transform(y)
        self.model_.fit(X, y, **options)
        self.classes_ = self.encoder_.classes_ if self.name == "xgboost" else self.model_.classes_
        return self

    def predict(self, X):
        # CatBoost prediction defaults to all CPU cores independently of fitting.
        options = {"thread_count": CPU_WORKERS} if self.name == "catboost" else {}
        labels = self.model_.predict(X, **options).reshape(-1)
        if self.name == "xgboost":
            return self.encoder_.inverse_transform(labels.astype(int))
        return labels


def native_pipeline(name, features, estimator, *, groups=None):
    steps = []
    if groups is not None:
        from .features import WaterPointFeatures

        steps.append(("features", WaterPointFeatures(groups)))
    return Pipeline(steps + [
        ("preprocess", NativeFrame(strings=name == "catboost")),
        ("classifier", NativeClassifier(estimator, name)),
    ])
