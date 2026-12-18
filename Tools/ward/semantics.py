"""Small Stata behaviors that materially affect Ward's constructed sample."""

import numpy as np
import pandas as pd


def birth_cohort(year, age):
    # Stata rounds positive half-integers up; numpy/pandas use ties-to-even.
    birth_year = year - np.asarray(age, dtype=float)
    return np.floor(birth_year / 10 + 0.5) * 10


def missing(series):
    return series.isna() | series.eq("").fillna(False)


def ward_merge(master, using, key, *, outer=False, update=False):
    """Stata merge, with master precedence and update keep(1 3 4) conflicts.

    The using key must be unique. Merge conflicts are counted so that a port
    cannot silently substitute pandas' normal suffix/coalesce behavior.
    """
    keys = [key] if isinstance(key, str) else list(key)
    if using.duplicated(keys).any():
        raise ValueError(f"Using dataset has duplicate merge keys: {keys}")
    shared = [c for c in master if c in using and c not in keys]
    merged = master.merge(using, on=keys, how="outer" if outer else "left",
                          suffixes=("", "__using"), indicator="__merge", validate="m:1", sort=False)
    right_only = merged.__merge.eq("right_only")
    matched = merged.__merge.eq("both")
    conflicts = pd.Series(False, index=merged.index)
    for column in shared:
        left = merged[column]
        right = merged[column + "__using"]
        fill = right_only | (matched & missing(left)) if update else right_only
        if update:
            conflicts |= matched & ~missing(left) & ~missing(right) & left.ne(right).fillna(False)
        merged.loc[fill, column] = right.loc[fill]
        merged = merged.drop(columns=column + "__using")
    conflict_count = int(conflicts.sum())
    if update:
        merged = merged.loc[~conflicts].copy()
    return merged.drop(columns="__merge"), conflict_count


def valid_occupation(series):
    """Ward's literal cutoff, including zero but excluding Stata missing values."""
    return series.notna() & series.le(970)
