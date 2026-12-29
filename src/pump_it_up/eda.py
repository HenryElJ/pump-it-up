"""Read-only integrity checks and development-only water point summaries."""

import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TARGET = "status_group"


def check_casts(con):
    """Force projection of every expression, including casts skipped by count(*)."""
    for view in ("stg_train_features", "stg_test_features"):
        try:
            con.execute(f"SELECT count(COLUMNS(*)) FROM analytics.{view}").fetchone()
        except duckdb.ConversionException:
            # DuckDB conversion messages can include the offending private input.
            raise ValueError(f"Invalid staged value in {view}") from None


def split_ids(keys):
    """Return stable ID partitions independent of view scan order."""
    if keys.id.isna().any() or not keys.id.is_unique or keys[TARGET].isna().any():
        raise ValueError("Expected distinct non-null IDs and complete labels")
    ordered = keys.sort_values("id")
    return train_test_split(
        ordered.id.to_numpy(), test_size=0.2, random_state=SEED, stratify=ordered[TARGET]
    )


def load_development(database, *, verify_staged=True):
    """Reuse the EDA partition. Training skips the cross-split integrity scan."""
    with duckdb.connect(str(database), read_only=True) as con:
        if verify_staged:
            check_casts(con)
        keys = con.sql("SELECT id, status_group FROM analytics.train").df()
        development, _ = split_ids(keys)
        # A join can evaluate lazy casts before discarding reserved keys.
        # Push a key-only predicate through the view before projecting features.
        allowed = set(development)
        con.create_function("in_development", allowed.__contains__, ["VARCHAR"], "BOOLEAN")
        rows = con.sql(
            "SELECT * FROM analytics.train WHERE in_development(id) ORDER BY id"
        ).df()
        if set(rows.id) != allowed:
            raise ValueError("Incomplete development ID coverage")
    return rows.set_index("id", verify_integrity=True)


def profile(features):
    """Count candidate sentinels independently of actual nulls."""
    summary = pd.DataFrame({
        "type": features.dtypes.astype(str),
        "missing_pct": features.isna().mean() * 100,
        "distinct_present": features.nunique(),
    })
    for name, values in features.items():
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            summary.loc[name, "zeros"] = values.eq(0).sum()
        elif pd.api.types.is_string_dtype(values.dtype):
            counts = values.value_counts()
            summary.loc[name, "levels_under_10"] = counts.lt(10).sum()
            summary.loc[name, "rare_rows_pct"] = counts[counts < 10].sum() * 100 / len(values)
            summary.loc[name, "possible_placeholders"] = (
                values.str.strip().str.lower().isin(["", "0", "unknown", "none", "n/a", "-"]).sum()
            )
    return summary.sort_values("missing_pct", ascending=False)


def numeric_summary(numbers):
    stats = numbers.describe(percentiles=[.01, .25, .5, .75, .99]).T
    width = stats["75%"] - stats["25%"]
    flags = numbers.lt(stats["25%"] - 1.5 * width) | numbers.gt(stats["75%"] + 1.5 * width)
    stats["outside_fences"] = flags.sum()
    return stats


def mapping_counts(frame, left, right):
    """Count categories mapping to several alternatives in each direction."""
    pairs = frame[[left, right]].dropna().drop_duplicates()
    return {
        "pair": f"{left} / {right}",
        "left_to_many": int(pairs.groupby(left).size().gt(1).sum()),
        "right_to_many": int(pairs.groupby(right).size().gt(1).sum()),
        "complete_rows": int(frame[[left, right]].notna().all(axis=1).sum()),
    }


def location_mask(frame):
    # A regional screening window, not a national boundary or a removal rule.
    return (frame.longitude.between(29, 41) & frame.latitude.between(-12, -0.5)).fillna(False)


def year_checks(frame):
    year = frame.construction_year
    recorded = frame.date_recorded.dt.year
    return pd.Series({
        "missing recording date": recorded.isna().sum(),
        "missing construction year": year.isna().sum(),
        "zero construction year": year.eq(0).sum(),
        "positive year before 1900": year.between(1, 1899).sum(),
        "negative year": year.lt(0).sum(),
        "built after recording": year.gt(recorded).sum(),
    })
