"""Preliminary exercise: accept OccCANINE's codes for unclassified fathers as given.

Each candidate pair whose father text received one OCC1950 code with a direct
Ward score enters the 1900 cohort with that code, as if it had been reviewed.
The review decisions are still outstanding, so the results show what the extra
codes would do, not that the codes are right. The linkage weights are refitted
with the added sons against the baseline reference people, and the baseline
is rerun through the same steps to check that only the added pairs differ.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .construction import _census_sql
from .estimators import age_residuals, weighted_regression
from .io import config_from, database, load_lookup, write_json
from .recovery import PAIR_KEY
from .weights import fit_linkage_weights


VARIANTS = {"baseline": None, "face_value": 0.0, "face_value_conf90": 0.9}
GROUPS = {"pooled": None, "white": 1, "black": 2}
OUTCOMES = (("rlit_song_adj", "weight1"), ("frlit_song_adj", "weight1"), ("frlit_song_adj2", "weight2"))
LINK_COLUMNS = ["age", "statefip", "occ1950", "race", "relate", "bpl", "urban"]
SCORES = {"pop1": ("frlit_song_adj", "score_if_pop1_repaired"), "pop2": ("frlit_song_adj2", "score_if_pop2_repaired")}
# Fields of the existing record that an added second father must leave unchanged.
SHARED = ["year_son1", "age_son1", "race_son1", "occ1950_son1", "cohort_son1", "year_pop1", "age_pop1",
          "occ1950_pop1", "rlit_song_adj", "frlit_song_adj"]
KEPT = ["recovery_id", "repair_role", "repair_year", "sequence_confidence", "proposed_occ1950"]


def recovered_pairs(predictions, columns):
    """Fill in the model's code and its direct score for the father that was 979."""
    pairs = predictions.loc[predictions.single_code_with_score].reset_index(drop=True)
    pairs["recovery_id"] = np.arange(1, len(pairs) + 1)
    for role, (score, proposal) in SCORES.items():
        repair = pairs.repair_role.eq(role)
        if not pairs.loc[repair, f"occ1950_{role}"].eq(979).all() or pairs.loc[repair, score].notna().any():
            raise ValueError(f"Expected an unscored 979 for every {role} repair.")
        pairs.loc[repair, f"occ1950_{role}"] = pairs.loc[repair, "proposed_occ1950"].astype(float)
        pairs.loc[repair, score] = pairs.loc[repair, proposal]
        pairs.loc[repair, f"direct_score_{role}"] = True
    if pairs[[score for score, _ in SCORES.values()]].isna().any().any() or pairs.duplicated(PAIR_KEY).any():
        raise ValueError("Every added pair needs both father scores and a unique pair key.")
    pairs["slave_desc"] = 0
    # Occupation text, raw identifiers and model outputs stay in the classification run.
    return pairs[[c for c in columns if c in pairs] + KEPT]


def combine(selected, pairs):
    """Append added pairs; a second father replaces the record that lacked one."""
    selected = selected.reset_index(drop=True)
    match = selected[PAIR_KEY].merge(pairs[PAIR_KEY + ["recovery_id", "repair_role"]], on=PAIR_KEY,
                                     how="left", validate="m:1")
    replaced = match.recovery_id.notna()
    if not match.loc[replaced, "repair_role"].eq("pop2").all() or replaced.sum() != pairs.repair_role.eq("pop2").sum():
        raise ValueError("Each added second father must replace exactly one record, and no first father may.")
    before = selected.loc[replaced].assign(recovery_id=match.loc[replaced, "recovery_id"].to_numpy())
    after = pairs.loc[pairs.repair_role.eq("pop2")]
    compare = before.merge(after, on="recovery_id", suffixes=("", "_added"), validate="1:1")
    for column in SHARED:
        if not np.allclose(compare[column].astype(float), compare[column + "_added"].astype(float), equal_nan=True):
            raise ValueError(f"An added second father changes {column} of the existing record.")
    selected["recovered"] = False
    selected["replaced_by"] = match.recovery_id.to_numpy()
    pairs = pairs.assign(recovered=True, replaced_by=np.nan)
    return pd.concat([selected, pairs], ignore_index=True)


def variant_rows(combined, threshold):
    """The baseline records, with added pairs at or above the confidence threshold."""
    if threshold is None:
        return combined.recovered.eq(False)
    accepted = combined.recovered & combined.sequence_confidence.ge(threshold)
    replaced = combined.replaced_by.isin(combined.loc[accepted, "recovery_id"])
    return (combined.recovered.eq(False) & ~replaced) | accepted


def reference_population(config, year, path):
    with database(config) as db:
        frame = db.execute(
            f"SELECT c.age, c.statefip, c.occ1950, c.race, c.relate, c.bpl, c.urban "
            f"FROM {_census_sql(config, year)} c JOIN read_parquet(?) r USING (histid, source_row)",
            [str(path)]).df()
    if len(frame) != pq.ParquetFile(path).metadata.num_rows:
        raise ValueError(f"Could not find every saved {year} reference person.")
    return frame


def refit_weights(config, combined, masks):
    regions = load_lookup(config, "region")
    audits = []
    for year in (1920, 1930, 1940):
        for number in (1, 2):
            path = config["workspace"] / "derived" / "reference_samples" / f"{year}-{number}.parquet"
            population = reference_population(config, year, path)
            for name, mask in masks.items():
                rows = mask & combined.year_son1.eq(year) & combined.numlinks.ge(number)
                linked = combined.loc[rows, [c + "_son1" for c in LINK_COLUMNS]]
                linked.columns = LINK_COLUMNS
                weights, audit = fit_linkage_weights(linked, population, regions, year, fixed_reference=True)
                combined.loc[weights.index, f"weight{number}_{name}"] = weights
                audits.append({"variant": name, "number_of_links": number,
                               "added_linked_rows": int(combined.loc[rows, "recovered"].sum()), **audit})
                print(json.dumps({"stage": "weights", "variant": name, "year": year, "links": number,
                                  "linked_rows": len(linked)}), flush=True)
            del population
    return audits


def cohort_frame(config, combined, mask, name):
    cohort = combined.loc[mask & combined.cohort_son1.eq(config["cohort"]) & combined.race_son1.le(2)].copy()
    cohort["weight1"] = cohort[f"weight1_{name}"]
    cohort["weight2"] = cohort[f"weight2_{name}"]
    cohort.loc[~cohort.age_pop2.between(20, 60), "weight2"] = np.nan
    for outcome, weight in OUTCOMES:
        # Residuals pool both races within the cohort, as in Ward's clean_merge_in_weights.do.
        cohort[outcome + "_r"] = age_residuals(cohort, outcome, weight).astype("float32")
    return cohort.drop(columns=[c for c in cohort if c.startswith(("weight1_", "weight2_"))])


def estimates(cohort, subset="all"):
    """Ward's Figure 5A regressions: white, Black and pooled sons, father's household clusters."""
    frame = cohort.loc[cohort.weight2.notna()]
    if subset == "added":
        frame = frame.loc[frame.recovered]
    rows = []
    for group, race in GROUPS.items():
        part = frame if race is None else frame.loc[frame.race_son1.eq(race)]
        for method in ("OLS", "IV"):
            instrument = part.frlit_song_adj2_r if method == "IV" else None
            try:
                fit = weighted_regression(part.rlit_song_adj_r, part.frlit_song_adj_r, part.weight2,
                                          part.serial_pop1, instrument=instrument).to_dict()
            except ValueError as error:
                fit = {"method": method, "error": str(error)}
            rows.append({"subset": subset, "group": group, **fit})
    return rows


def describe(cohort):
    frame = cohort.loc[cohort.weight2.notna()]
    added = frame.loc[frame.recovered]
    summary = {
        "cohort_records": len(cohort), "regression_pairs": len(frame), "added_pairs": len(added),
        "added_by_role": {k: int(v) for k, v in added.repair_role.value_counts().items()},
        "added_by_repair_year": {int(k): int(v) for k, v in added.repair_year.value_counts().items()},
        "black_share": {"all": float(frame.race_son1.eq(2).mean()),
                        "added": float(added.race_son1.eq(2).mean()) if len(added) else None},
    }
    for label, part in (("all", frame), ("added", added)):
        means = {}
        for column in ("rlit_song_adj", "frlit_song_adj", "frlit_song_adj2"):
            valid = part[column].notna()
            if valid.any():
                means[column] = float(np.average(part.loc[valid, column], weights=part.loc[valid, "weight2"]))
        summary[f"weighted_means_{label}"] = means
    if len(added):
        codes = np.where(added.repair_role.eq("pop1"), added.occ1950_pop1, added.occ1950_pop2).astype(int)
        summary["added_codes_top20"] = {int(k): int(v) for k, v in pd.Series(codes).value_counts().head(20).items()}
    return summary


def compare_to_baseline(config, cohort, rows):
    saved = pd.read_parquet(config["workspace"] / "derived" / f"baseline_cohort_{config['cohort']}.parquet",
                            columns=PAIR_KEY + ["weight1", "weight2", "rlit_song_adj_r"])
    merged = saved.merge(cohort[PAIR_KEY + ["weight1", "weight2", "rlit_song_adj_r"]], on=PAIR_KEY,
                         how="outer", suffixes=("_saved", "_rerun"), indicator=True, validate="1:1")
    published = json.loads((config["workspace"] / "results" / "baseline.json").read_text())
    rerun = {r["method"]: r["coefficient"] for r in rows if r["group"] == "pooled"}
    differences = {c: float(np.nanmax(np.abs(merged[c + "_saved"] - merged[c + "_rerun"]))) for c in
                   ("weight1", "weight2", "rlit_song_adj_r")}
    return {"unmatched_records": int(merged._merge.ne("both").sum()), "max_abs_difference": differences,
            "coefficient_difference": {m: rerun[m] - published[m]["coefficient"] for m in ("OLS", "IV")}}


def run(config, classification, output):
    def status(state, **fields):
        write_json(output / "status.json", {"state": state, "updated": datetime.now(timezone.utc).isoformat(),
                                            **fields})

    status("combining")
    derived = config["workspace"] / "derived"
    selected = pd.read_parquet(derived / "selected_before_weights.parquet")
    predictions = pd.read_parquet(classification / "candidate_predictions.parquet")
    pairs = recovered_pairs(predictions, selected.columns)
    combined = combine(selected, pairs)
    del selected
    masks = {name: variant_rows(combined, threshold) for name, threshold in VARIANTS.items()}
    excluded = predictions.loc[~predictions.single_code_with_score, "predicted_codes"]
    inputs = {"candidate_pairs_with_text": len(predictions), "single_code_with_score": len(pairs),
              "several_codes": int(excluded.map(len).gt(1).sum()),
              "single_code_without_score": int(excluded.map(len).eq(1).sum()),
              "added_pairs_by_variant": {n: int((m & combined.recovered).sum()) for n, m in masks.items()}}
    del predictions
    status("weighting", inputs=inputs)
    audits = refit_weights(config, combined, masks)
    write_json(output / "weight_audit.json", audits)

    results = {"cohort": config["cohort"], "variants": VARIANTS, "inputs": inputs, "estimates": [],
               "samples": {}, "status": "preliminary_unreviewed_codes"}
    for name, mask in masks.items():
        status("estimating", variant=name)
        cohort = cohort_frame(config, combined, mask, name)
        rows = estimates(cohort) + (estimates(cohort, "added") if name != "baseline" else [])
        results["estimates"] += [{"variant": name, **row} for row in rows]
        results["samples"][name] = describe(cohort)
        if name == "baseline":
            results["baseline_check"] = compare_to_baseline(config, cohort, rows)
        cohort.to_parquet(output / f"cohort-{name}.parquet", index=False, compression="zstd")
        del cohort
    write_json(output / "results.json", results)
    table = pd.DataFrame(results["estimates"])
    table.to_csv(output / "estimates.csv", index=False)
    status("complete", baseline_check=results["baseline_check"])
    print(table.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="Tools/ward/server.json")
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(config_from(args.config), args.classification, args.output)
    except Exception as exc:
        prior = json.loads((args.output / "status.json").read_text()) if (args.output / "status.json").is_file() else {}
        write_json(args.output / "status.json", {**prior, "last_state": prior.get("state"), "state": "failed",
                                                 "error_type": type(exc).__name__, "error": str(exc)[:500]})
        raise


if __name__ == "__main__":
    main()
