"""Baseline driver for the single-cohort application.

The historical linked sample is constructed before restricting the final
regression cohort, because score fallbacks and linkage propensities use the
broader sample. This is required for comparison with Ward's original design.
"""

import json

import numpy as np
import pandas as pd

from .construction import build_wide, _census_sql
from .estimators import age_residuals, estimate_cohort
from .io import database, load_lookup, preflight, prepare_census, prepare_links, source_fingerprint, write_json
from .selection import select_observations, attach_song_scores, demographic_eligibility
from .semantics import birth_cohort
from .weights import fit_linkage_weights


def formerly_enslaved_sample(config):
    """Ward's synthetic older-cohort observations, needed for score fallbacks.

    These do not enter the 1900-cohort regression or its adult-year weight fits.
    The sampling proportions and age rules follow generate_slave_data.do.
    PCG64 is reproducible but differs from Stata's particular random stream.
    """
    rng = np.random.Generator(np.random.PCG64(config["seed"]))
    states = "1,5,10,11,12,13,21,22,24,28,37,40,45,47,48,51,54"
    parts = []
    for year, minimum, maximum, fraction, birth_anchor in [(1880, 25, 45, .02, 1860), (1870, 26, 35, .03, 1850)]:
        with database(config) as db:
            population = db.execute(
                f"SELECT * FROM {_census_sql(config,year)} WHERE race=2 AND sex=1 "
                f"AND age BETWEEN {minimum} AND {maximum} AND bpl IN ({states}) ORDER BY source_row"
            ).df()
        size = int(np.floor(len(population) * fraction + .5))
        p = population.iloc[np.sort(rng.choice(len(population), size=size, replace=False))].copy()
        p = p.rename(columns={c: c + "_son1" for c in p if c not in ("histid", "source_row")})
        p["year_son1"] = year
        p["cohort_son1"] = birth_cohort(year, p.age_son1)
        p["age_pop1"] = np.floor(25 + 30 * rng.random(len(p)) + .5)
        p["age_pop2"] = p.age_pop1 + 10
        for number, census in [(1, 1850), (2, 1860)]:
            role = f"pop{number}"
            p[f"year_{role}"] = census
            p[f"cohort_{role}"] = birth_cohort(birth_anchor, p.age_pop1)
            for c, value in {"statefip": 1, "occ1950": -1, "race": 2, "lit": 1, "relate": 1, "bpl": 1}.items():
                p[f"{c}_{role}"] = value
        p["numlinks"] = 2
        p["slave_desc"] = 1
        p["needs_paternal_recovery"] = False
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def baseline(config):
    """Execute preparation, construction, weighting and the selected baseline.

    A successful numerical run remains an unvalidated reproduction until its
    sample counts and coefficients are checked against the published results.
    Original-code hashes, data vintages and RNG differences accompany outputs.
    """
    inventory = preflight(config)  # Fail before expensive processing on missing inputs.
    for year in sorted(config["census"]):
        prepare_census(config, year)
    from .raw import prepare_raw
    for year in config.get("raw_sources", {}):
        prepare_raw(config, int(year))
    prepare_links(config)
    wide = build_wide(config)
    selected = select_observations(wide, apply_demographic_filters=False)
    del wide
    selected["slave_desc"] = 0
    selected = pd.concat([selected, formerly_enslaved_sample(config)], ignore_index=True)
    selected = attach_song_scores(selected, load_lookup(config, "occ1950_mc_xwalk_70"),
                                  load_lookup(config, "region"), load_lookup(config, "songscore_recreate"))
    # In Ward's source the unweighted fallback means precede these exclusions.
    selected = selected.loc[demographic_eligibility(selected)].reset_index(drop=True)
    derived = config["workspace"] / "derived"
    selected.to_parquet(derived / "selected_before_weights.parquet", index=False, compression="zstd")
    years = sorted(int(y) for y in selected.loc[selected.cohort_son1.eq(config["cohort"]), "year_son1"].unique())
    weight_audits = []
    for year in years:
        if year not in (1920, 1930, 1940):
            raise ValueError(f"Unexpected adult Census year for the focused cohort: {year}")
        for number in (1, 2):
            mask = selected.year_son1.eq(year) & selected.numlinks.ge(number)
            columns = ["age", "statefip", "occ1950", "race", "relate", "bpl", "urban"]
            linked = selected.loc[mask, [c + "_son1" for c in columns]].copy()
            linked.columns = columns
            lo, hi = float(linked.age.min()), float(linked.age.max())
            with database(config) as db:
                enrichment = str(year) in config.get("raw_sources", {})
                extra = ",yrimmig_match" if enrichment else ""
                population = db.execute(
                    f"SELECT histid,source_row,age,statefip,occ1950,race,relate,bpl,urban,sex,yrimmig "
                    f"{extra} FROM {_census_sql(config,year,enrich=True)} "
                    f"WHERE age BETWEEN {lo} AND {hi} AND occ1950<=970 ORDER BY source_row"
                ).df()
            if enrichment:
                unmatched = population.bpl.ge(120) & ~population.yrimmig_match
                if unmatched.any():
                    raise ValueError(f"{int(unmatched.sum())} foreign-born reference records in {year} "
                                     "have no raw-data HISTID match; audit the vintage crosswalk before fitting weights.")
            weights, audit = fit_linkage_weights(linked, population, load_lookup(config, "region"),
                                                 year, seed=config["seed"] + year * 10 + number,
                                                 reference_output=derived / "reference_samples" / f"{year}-{number}.parquet")
            selected.loc[weights.index, f"weight{number}"] = weights
            audit["number_of_links"] = number
            weight_audits.append(audit)
            write_json(config["workspace"] / "results" / "weight_audit.json", weight_audits)
            print(json.dumps({"stage": "weights", "year": year, "links": number,
                              "linked_rows": len(linked), "reference_rows": len(population)}), flush=True)
            del linked, population
    # Preserve Ward's literal exclusion race>2, rather than adding a new filter.
    cohort = selected.loc[selected.cohort_son1.eq(config["cohort"]) & selected.race_son1.le(2)].copy()
    cohort.loc[~cohort.age_pop2.between(20, 60), "weight2"] = np.nan
    for outcome, weight in [("rlit_song_adj", "weight1"), ("frlit_song_adj", "weight1"), ("frlit_song_adj2", "weight2")]:
        # Stata predict without an explicit storage type creates a float.
        cohort[outcome + "_r"] = age_residuals(cohort, outcome, weight).astype("float32")
    cohort.to_parquet(derived / f"baseline_cohort_{config['cohort']}.parquet", index=False, compression="zstd")
    result = estimate_cohort(cohort, config["cohort"])
    result["baseline_validation"] = "not_yet_compared_to_published_estimates"
    result["source_code_sha256"] = source_fingerprint(config)
    result["data_inventory"] = inventory
    result["known_differences"] = ["Different IPUMS extract vintage; inspect preflight metadata.",
                                   "PCG64 sampling instead of Stata's RNG stream.",
                                   "Stable tie ordering where Stata does not specify stable sorting."]
    write_json(config["workspace"] / "results" / "baseline.json", result)
    return result
