"""Controlled LightGBM ablations. Only per-fold counts depend on other water points."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .baseline import predictors
from .eda import location_mask

TEXT = ("funder", "installer", "water_point_name", "scheme_name", "subvillage")
RARE_MIN = 10
GROUPS = (
    "construction", "calendar", "spatial", "zeros", "normalize", "rare",
    "frequency", "redundancy", "interactions", "no_quantity",
)


def recorded_date(frame):
    # The recorder supplies ISO calendar days. Ignore malformed values and time zones.
    return pd.to_datetime(frame["date_recorded"], format="%Y-%m-%d", errors="coerce")


def row_features(frame, groups):
    """Apply fixed rules without dropping rows or estimating any population statistics."""
    out = predictors(frame).copy()
    if "construction" in groups or "calendar" in groups:
        date = recorded_date(out)
    if "construction" in groups:
        year = pd.to_numeric(out["construction_year"], errors="coerce")
        valid = year.ge(1900) & year.le(date.dt.year) & year.mod(1).eq(0)
        out["construction_missing"] = year.isna() | year.eq(0)
        out["construction_invalid"] = year.notna() & year.ne(0) & ~valid.fillna(False)
        out["construction_year"] = year.where(valid)
        out["age_at_recording"] = date.dt.year - out["construction_year"]
    if "calendar" in groups:
        out = out.drop(columns="date_recorded")
        out["recorded_year"] = date.dt.year
        out["recorded_month"] = date.dt.month
        out["recorded_weekday"] = date.dt.dayofweek
        out["recorded_missing"] = date.isna()
    if "spatial" in groups:
        inside = location_mask(out)
        out["coordinate_flag"] = ~inside
        out["longitude"] = out.longitude.where(inside)
        out["latitude"] = out.latitude.where(inside)
        lon = (out.longitude * 4).floordiv(1).astype("Int64")
        lat = (out.latitude * 4).floordiv(1).astype("Int64")
        out["grid_cell"] = lon.astype("string").str.cat(lat.astype("string"), sep="/")
    if "zeros" in groups:
        for column in ("population", "amount_tsh", "gps_height", "num_private"):
            values = pd.to_numeric(out[column], errors="coerce")
            out[column + "_zero"] = values.eq(0).fillna(False)
            out[column + "_missing"] = values.isna()
    if "normalize" in groups:
        for column in TEXT:
            out[column] = (out[column].astype("string").str.casefold()
                           .str.strip().str.replace(r"\s+", " ", regex=True).replace("", pd.NA))
    if "redundancy" in groups:
        out = out.drop(columns=[
            "recorded_by", "quantity_group", "payment_type", "quality_group",
            "source_class", "extraction_type_group", "region_code",
        ])
    if "interactions" in groups:
        for left, right in [("source_type", "water_point_type"), ("management", "payment")]:
            out[left + "_by_" + right] = out[left].astype("string").str.cat(
                out[right].astype("string"), sep=" | "
            )
    if "no_quantity" in groups:
        out = out.drop(columns=["quantity", "quantity_group", "amount_tsh"])
    return out


class WaterPointFeatures(TransformerMixin, BaseEstimator):
    """Fit vocabularies and relative counts strictly on the current fold's training rows."""

    def __init__(self, groups=()):
        self.groups = groups

    def fit(self, X, y=None):
        self.columns_ = predictors(X).columns
        self.counts_ = {}
        self.n_rows_ = len(X)
        if {"rare", "frequency"}.intersection(self.groups):
            training = row_features(X, self.groups)
            for column in TEXT:
                self.counts_[column] = training[column].astype("string").value_counts()
        return self

    def transform(self, X):
        check_is_fitted(self, "columns_")
        inputs = predictors(X)
        if set(inputs.columns) != set(self.columns_):
            raise ValueError("Predictor schema differs from the training fold")
        out = row_features(inputs.loc[:, self.columns_], self.groups)
        for column, counts in self.counts_.items():
            values = out[column].astype("string")
            count = values.map(counts).fillna(0)
            if "frequency" in self.groups:
                out[column + "_frequency"] = (count / self.n_rows_).where(values.notna())
            if "rare" in self.groups:
                out[column] = values.mask(values.notna() & count.lt(RARE_MIN), "__RARE__")
        return out
