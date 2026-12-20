"""Where the gap between Ward's Song score and the HISCO scales comes from.

Ward's Figure 5A code estimates his Song score in two versions. Both rank mean
literacy within a birth cohort: the unadjusted score (rlit_song) ranks
occupations, the adjusted score (rlit_song_adj) ranks occupation, race and
region cells against each other, so race and region enter the score itself.
CCC-HISCO and HISCAM-U2 have one value per HISCO code. On the HISCO common
sample each variant changes one thing:

    ward_adjusted             Ward's adjusted score, as in Figure 5A
    ward_adjusted_by_hisco    its mean per OccCANINE HISCO code, birth cohort, race and region
    ward_unadjusted           Ward's unadjusted score
    ward_unadjusted_by_hisco  its mean per OccCANINE HISCO code and birth cohort
    ccc_hisco, hiscam_u2      the English HISCO scales

The means are over distinct person records (one per Census year and person) of
Ward's 1900 cohort with a usable HISCO code and a direct Song score match,
unweighted like Song's own occupation means.

    python -m Tools.ward.hisco_gap --fathers RUN/harvest --sons RUN/harvest \
        --classification RUN/classification --scores ccc_indices.csv --output RUN/results
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import hisco
from .hisco import ROLES
from .io import config_from, load_lookup, write_json
from .recode_fathers import now
from .selection import attach_song_scores


WARD_SCORES = {"ward_adjusted": "rlit_song_adj", "ward_unadjusted": "rlit_song"}
CELLS = {"ward_adjusted": ("race", "region"), "ward_unadjusted": ()}  # Beyond HISCO code and birth cohort.
VARIANTS = ("ward_adjusted", "ward_adjusted_by_hisco", "ward_unadjusted", "ward_unadjusted_by_hisco",
            "ccc_hisco", "hiscam_u2")


def attach_ward_scores(cohort, crosswalk, regions, table):
    """Both Song scores per role from Ward's table, direct matches only.

    The adjusted score must reproduce the saved one wherever that came from a direct match.
    """
    out = cohort.copy()
    for name, score in WARD_SCORES.items():
        attached = attach_song_scores(cohort, crosswalk, regions, table, fallback=False, score=score)
        for role, column in zip(ROLES, (score, f"f{score}", f"f{score}2")):
            out[f"{name}_{role}"] = attached[column].to_numpy(float)
    check = {}
    for role, saved in hisco.WARD.items():
        direct = cohort[f"direct_score_{role}"].fillna(False).astype(bool).to_numpy()
        difference = np.abs(out[f"ward_adjusted_{role}"].to_numpy()[direct] - cohort[saved].to_numpy(float)[direct])
        if not np.all(difference <= 1e-5):  # A missing score fails as well.
            raise ValueError(f"Reattached adjusted Song scores differ from the saved ones for {role}.")
        check[role] = {"direct_records": int(direct.sum()), "max_abs_difference": float(difference.max(initial=0.0))}
    return out, check


def person_records(cohort):
    """One row per Census year, person and birth cohort with a usable HISCO code and both Song scores.

    Ward's birth cohort, and with it the Song score, is occasionally specific to
    the pair: about 0.04% of the fathers' records have two cohorts. Such a
    record counts once in each cohort's cells.
    """
    parts = []
    for role in ROLES:
        if role == "son1":  # Sons are identified by serial and person number, as in hisco.attach.
            person = (cohort.serial_son1.astype("Int64").astype(str) + "/"
                      + cohort.pernum_son1.astype("Int64").astype(str))
        else:
            person = cohort[f"histid_{role}"].astype(str)
        part = pd.DataFrame({"year": cohort[f"year_{role}"].astype("Int64"), "person": person,
                             **{key: cohort[f"{key}_{role}"].astype("Int64")
                                for key in ("hisco", "cohort", "race", "region")},
                             **{name: cohort[f"{name}_{role}"].astype(float) for name in WARD_SCORES}})
        parts.append(part.loc[cohort[f"hisco_status_{role}"].eq("usable").to_numpy()])
    records = pd.concat(parts, ignore_index=True).dropna(subset=list(WARD_SCORES)).drop_duplicates()
    if records.duplicated(["year", "person", "cohort"]).any():
        raise ValueError("A person record has different codes or scores in different pairs.")
    return records


def hisco_means(records):
    """Each Song score's mean and record count per HISCO code and birth cohort (adjusted: also race and region)."""
    return {name: records.groupby(["hisco", "cohort", *extra])[name].agg(score="mean", records="size").reset_index()
            for name, extra in CELLS.items()}


def attach_hisco_means(cohort, means):
    """Give each usable record the mean of its cell as {name}_by_hisco_{role}, with the cell's record count."""
    out = cohort.copy()
    for name, extra in CELLS.items():
        keys = ["hisco", "cohort", *extra]
        for role in ROLES:
            left = pd.DataFrame({key: cohort[f"{key}_{role}"].astype("Int64") for key in keys})
            joined = left.merge(means[name], on=keys, how="left", validate="m:1")
            usable = cohort[f"hisco_status_{role}"].eq("usable").to_numpy()
            for column, source in ((f"{name}_by_hisco_{role}", "score"), (f"{name}_by_hisco_records_{role}", "records")):
                out[column] = np.where(usable, joined[source].to_numpy(dtype=float, na_value=np.nan), np.nan)
    return out


def check_complete(frame, name):
    pairs = frame.loc[frame.weight2.notna()]
    for role in ROLES:
        if not np.isfinite(pairs[f"{name}_{role}"].to_numpy(float)).all():
            raise ValueError(f"{name} is missing for some {role} records of the regression pairs.")


def within_share(frame, value, keys, weight="weight2"):
    """Share of the weighted variance of value that lies within the groups formed by keys."""
    part = frame[[value, weight, *keys]].dropna()
    v, w = part[value].to_numpy(float), part[weight].to_numpy(float)
    sums = part.assign(_wv=w * v).groupby(keys)[["_wv", weight]].transform("sum")
    deviation = v - (sums._wv / sums[weight]).to_numpy()
    total = v - np.average(v, weights=w)
    return float(np.average(deviation ** 2, weights=w) / np.average(total ** 2, weights=w))


def diagnostics(common, means):
    pairs = common.loc[common.weight2.notna()]
    w = pairs.weight2.to_numpy(float)
    out = {"shared_with_first_father": {key: float(np.average(pairs[f"{key}_son1"].eq(pairs[f"{key}_pop1"]), weights=w))
                                        for key in ("race", "region")},
           "variance_within_occ1950_and_birth_cohort": {}, "variance_within_hisco_and_birth_cohort": {},
           "correlations": {}, "hisco_cells": {}}
    for role in ("son1", "pop1"):
        for name in WARD_SCORES:
            for label, code in (("occ1950", f"occ1950_{role}"), ("hisco", f"hisco_{role}")):
                share = within_share(pairs, f"{name}_{role}", [code, f"cohort_{role}"])
                out[f"variance_within_{label}_and_birth_cohort"].setdefault(name, {})[role] = share
        cov = np.cov(pairs[[f"{v}_{role}" for v in VARIANTS]].to_numpy(float), rowvar=False, aweights=w)
        corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        out["correlations"][role] = {a: {b: float(corr[i, j]) for j, b in enumerate(VARIANTS)}
                                     for i, a in enumerate(VARIANTS)}
    for name in CELLS:
        sizes = np.concatenate([pairs[f"{name}_by_hisco_records_{role}"].to_numpy(float) for role in ROLES])
        sizes = sizes[np.isfinite(sizes)]
        out["hisco_cells"][name] = {"cells": len(means[name]), "person_records": int(means[name].records.sum()),
                                    "pair_records_in_cells_below_10": float(np.mean(sizes < 10)),
                                    "pair_records_in_cells_below_30": float(np.mean(sizes < 30))}
    return out


def analyze(config, fathers_dir, sons_dir, classification, scores_path, output):
    from .face_value import estimates

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": "analyzing", "updated": now()})
    table, table_audit = hisco.score_table(scores_path)
    records = hisco.record_codes(fathers_dir, sons_dir, classification)
    usable_codes = records.loc[records.status.eq("single_code"), "hisco"]
    scores = hisco.code_scores(usable_codes, table, "ccc_hisco").merge(
        hisco.code_scores(usable_codes, table, "hiscam_u2"), on="hisco", how="outer")
    cohort = pd.read_parquet(config["workspace"] / "derived" / f"baseline_cohort_{config['cohort']}.parquet")
    cohort = hisco.attach(cohort, records, pd.read_parquet(sons_dir / "sons.parquet"), scores)
    cohort, reproduction = attach_ward_scores(cohort, load_lookup(config, "occ1950_mc_xwalk_70"),
                                              load_lookup(config, "region"), load_lookup(config, "songscore_recreate"))
    people = person_records(cohort)
    means = hisco_means(people)
    cohort = attach_hisco_means(cohort, means)
    common = cohort.loc[hisco.common_rows(cohort)].copy()
    results = {"cohort": config["cohort"], "status": "occcanine_hisco_codes_unreviewed",
               "score_table": {"path": str(scores_path), **table_audit},
               "regression_pairs": {"baseline": int(cohort.weight2.notna().sum()),
                                    "common": int(common.weight2.notna().sum())},
               "adjusted_score_reproduced": reproduction, "person_records_for_hisco_means": len(people),
               **diagnostics(common, means), "estimates": []}
    for sample, frame, names in (("full", cohort, ("ward_adjusted", "ward_unadjusted")), ("common", common, VARIANTS)):
        for name in names:
            check_complete(frame, name)
            scored = hisco.scored_frame(frame, name)
            results["estimates"] += [{"variant": name, "sample": sample, **row}
                                     for row in hisco.standardized(estimates(scored), scored)]
    write_json(output / "results.json", results)
    estimates_table = pd.DataFrame(results["estimates"])
    estimates_table.to_csv(output / "estimates.csv", index=False)
    for name, part in means.items():  # Cell means of restricted records: they stay on the server.
        part.to_csv(output / f"hisco_means_{name}.csv", index=False)
    write_json(output / "status.json", {"state": "complete", "updated": now()})
    print(estimates_table.pivot_table(index=["sample", "variant"], columns=["method", "group"],
                                      values="standardized").round(3).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="Tools/ward/server.json")
    parser.add_argument("--fathers", type=Path, required=True, help="harvest directory with the fathers' texts")
    parser.add_argument("--sons", type=Path, required=True, help="harvest directory with the sons' texts")
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True, help="CCC Occupational Status Indices CSV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    analyze(config_from(args.config), args.fathers, args.sons, args.classification, args.scores, args.output)


if __name__ == "__main__":
    main()
