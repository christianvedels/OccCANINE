"""Observation-selection rules transcribed from clean_1_census.do.

The input is Ward's combined wide linked-person table, before occupation
exclusions. Keeping this table is essential: a final estimation file cannot
restore the families whose occupations were never classified.
"""

import numpy as np
import pandas as pd

from .semantics import birth_cohort, valid_occupation


CHILD_YEARS = (1850, 1860, 1870, 1880, 1900, 1910, 1920)
ADULT_YEARS = (1870, 1880, 1900, 1910, 1920, 1930, 1940)
FIELDS = ("statefip", "race", "age", "serial", "pernum", "urban", "bpl", "relate", "occ1950")


def select_observations(wide, *, allow_unclassified_paternal=False, apply_demographic_filters=True):
    """Select Ward's primary son, primary father and next father observation.

    The opt-in recovery pass changes only paternal eligibility (979 allowed).
    It does NOT establish that a model prediction is valid or make the recovery
    pass an estimation sample. Existing baseline families must be preserved
    separately when constructing an expanded sample.
    """
    f = wide.copy().reset_index(drop=True)
    out = pd.DataFrame(index=f.index)
    absent = {}
    for year in set(CHILD_YEARS) | set(ADULT_YEARS):
        for role in ("s", "f"):
            for field in FIELDS:
                column = f"{field}{year}{role}"
                if column not in f:
                    absent[column] = np.nan
        if f"age_son{year}f" not in f:
            absent[f"age_son{year}f"] = np.nan
    if absent:
        f = pd.concat([f, pd.DataFrame(absent, index=f.index)], axis=1)
    child_cohort = pd.Series(np.nan, index=f.index)
    father_cohort = child_cohort.copy()
    for year in CHILD_YEARS:
        child_cohort = child_cohort.fillna(pd.Series(birth_cohort(year, f[f"age_son{year}f"]), index=f.index))
        father_cohort = father_cohort.fillna(pd.Series(birth_cohort(year, f[f"age{year}f"]), index=f.index))
    out["cohort_son1"] = child_cohort.replace({1920: 1910})
    out["cohort_pop1"] = father_cohort
    out["cohort_pop2"] = father_cohort
    out["cohort_pop3"] = father_cohort
    for role in ("son1", "pop1", "pop2", "pop3"):
        for field in (*FIELDS, "year"):
            out[f"{field}_{role}"] = np.nan
        out[f"histid_{role}"] = pd.Series("", index=f.index, dtype="string")

    def eligible(year, role):
        occupation = f[f"occ1950{year}{role}"]
        good = valid_occupation(occupation)
        if role == "f" and allow_unclassified_paternal:
            good |= occupation.eq(979)
        return good

    def assign(mask, year, source_role, target_role):
        for field in FIELDS:
            out.loc[mask, f"{field}_{target_role}"] = f.loc[mask, f"{field}{year}{source_role}"]
        out.loc[mask, f"year_{target_role}"] = year
        identifier = f"histid_{year}{source_role}"
        if identifier in f:
            out.loc[mask, f"histid_{target_role}"] = f.loc[mask, identifier].astype("string")

    # Ward searches the three closest DISTINCT distances, regardless of whether
    # an occupation at that distance is usable. A fourth distance is not tried.
    distances = pd.DataFrame({year: (f[f"age{year}s"] - 40).abs() for year in ADULT_YEARS})
    for _ in range(3):
        nearest = distances.min(axis=1)
        for year in ADULT_YEARS:
            choose = nearest.notna() & distances[year].eq(nearest) & out.occ1950_son1.isna() & eligible(year, "s")
            assign(choose, year, "s", "son1")
        distances = distances.mask(distances.eq(nearest, axis=0))

    for year in CHILD_YEARS:
        choose = f.prime.eq(year) & out.occ1950_pop1.isna() & eligible(year, "f")
        assign(choose, year, "f", "pop1")
    for role, offsets in (("pop2", (10, -10)), ("pop3", (-10, 20, -20))):
        for offset in offsets:
            for year in sorted(set(CHILD_YEARS) | set(ADULT_YEARS)):
                choose = (out[f"occ1950_{role}"].isna()
                          & (year - out.year_pop1).eq(offset) & eligible(year, "f"))
                if role == "pop3":
                    choose &= out.year_pop2.ne(year)
                assign(choose, year, "f", role)
    out = out.loc[out.occ1950_son1.notna() & out.occ1950_pop1.notna()].copy()
    out = out.drop_duplicates(["serial_son1", "pernum_son1", "serial_pop1", "pernum_pop1"], keep="first")
    if apply_demographic_filters:
        out = out.loc[demographic_eligibility(out)].copy()
    out["numlinks"] = 1
    out.loc[out.occ1950_pop2.notna(), "numlinks"] = 2
    out.loc[out.occ1950_pop3.notna(), "numlinks"] = 3
    out["needs_paternal_recovery"] = out.occ1950_pop1.eq(979) | out.occ1950_pop2.eq(979)
    return out.reset_index(drop=True)


def demographic_eligibility(frame):
    return (frame.age_pop1.between(25, 55) & frame.age_son1.between(25, 55)
            & frame.race_pop1.eq(frame.race_son1) & frame.cohort_son1.gt(1830))


def attach_song_scores(frame, occupation_crosswalk, regions, scores, *, fallback=True, score="rlit_song_adj"):
    """Use Ward's fixed Song tables and role-specific fallback means.

    score is a column of Ward's table: rlit_song_adj (adjusted for race and
    region, the default) or rlit_song (unadjusted). The son's column takes its
    name, the fathers' get Ward's f-prefix and the second father a trailing 2.
    Fallback means must be fitted on the complete original selected sample,
    before filtering the final cohort. Recovery candidates should use direct
    score matches (fallback=False), as required by the focused application plan.
    """
    out = frame.copy()
    if occupation_crosswalk.duplicated("occ1950").any():
        raise ValueError("Occupation-to-microclass lookup must be unique.")
    if regions.duplicated("statefip").any():
        raise ValueError("State-to-region lookup must be unique.")
    keys = ["cohort", "race", "region", "microocc"]
    if scores.duplicated(keys).any():
        raise ValueError("Song score lookup must be unique on its four merge keys.")
    for role, name in (("son1", score), ("pop1", f"f{score}"), ("pop2", f"f{score}2")):
        part = out[[f"occ1950_{role}", f"statefip_{role}", f"race_{role}", f"cohort_{role}"]].copy()
        part.columns = ["occ1950", "statefip", "race", "cohort"]
        part["row"] = np.arange(len(part))
        part = part.merge(occupation_crosswalk[["occ1950", "microocc"]], on="occ1950", how="left", validate="m:1")
        if role in ("pop1", "pop2") and "slave_desc" in out:
            part.loc[out.slave_desc.eq(1).to_numpy(), "microocc"] = -1
        part = part.merge(regions[["statefip", "region"]], on="statefip", how="left", validate="m:1")
        part["region"] = np.floor(part.region / 10)
        part = part.merge(scores[keys + [score]], on=keys, how="left", validate="m:1")
        part["major"] = np.floor(part.occ1950 / 100)
        part["direct_score_match"] = part[score].notna()
        if fallback:
            means = part.groupby(["major", "race", "region"], dropna=False)[score].transform("mean")
            part[score] = part[score].fillna(means)
        part = part.sort_values("row")
        out[name] = part[score].to_numpy()
        out[f"direct_score_{role}"] = part.direct_score_match.to_numpy()
        out[f"region_{role}"] = part.region.to_numpy()
    return out
