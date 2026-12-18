"""Code every father observation in Ward's 1900 cohort with OccCANINE.

The baseline uses the IPUMS OCC1950 codes. This run reads each father's
occupation text from the restricted full-count files, codes it with the
pinned OccCANINE checkpoint, and compares the two codings: agreement per
father observation, and Ward's estimates on the same pairs and weights with
either coding. Sons keep their IPUMS codes.

    harvest    occupation text for every father observation (raw Census files)
    classify   OccCANINE codes for each distinct text (inference environment)
    analyze    agreement with IPUMS and the estimates under each coding
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .io import config_from, write_json


ROLES = ("pop1", "pop2")
RECORD_GROUPS = {"fathers": ROLES, "sons": ("son1",)}
SCORES = {"pop1": "frlit_song_adj", "pop2": "frlit_song_adj2"}
SCAN_YEARS = (1900, 1910, 1940)  # recovery_archives or text_archives: scanned in full
LOOKUP_YEARS = (1920, 1930)      # raw_sources: read from the prepared lookups
CHUNK_SIZE = 2048
BANDS = [(0.0, 0.5, "below 0.5"), (0.5, 0.9, "0.5 to 0.9"), (0.9, 1.01, "0.9 or above")]
# The variants differ only in which father observations use the model's code.
VARIANTS = {"ipums": (), "occcanine": ("pop1", "pop2"), "occcanine_first_father": ("pop1",),
            "occcanine_second_father": ("pop2",)}


def now():
    return datetime.now(timezone.utc).isoformat()


# Harvest ----------------------------------------------------------------------------------

def observations(cohort, roles=ROLES):
    """One row per person record (Census year, HISTID) the cohort uses in these roles, with its IPUMS code."""
    parts = []
    for role in roles:
        rows = cohort.loc[cohort[f"occ1950_{role}"].notna(),
                          [f"year_{role}", f"histid_{role}", f"age_{role}", f"occ1950_{role}"]]
        parts.append(rows.set_axis(["year", "histid", "age", "occ1950"], axis=1))
    records = pd.concat(parts, ignore_index=True).drop_duplicates()
    records["year"] = records.year.astype(int)
    if records.duplicated(["year", "histid"]).any() or records.histid.isna().any() or records.histid.eq("").any():
        raise ValueError("Each person record needs one identifier, age and code.")
    return records.sort_values(["year", "histid"]).reset_index(drop=True)


def son_records(config, cohort):
    """Son records with a HISTID.

    Ward attaches many 1930/1940 son records by household serial and person
    number, so the cohort may leave the son's HISTID empty. It is then read from
    the prepared census file for that year, provided the serial and person
    number are unique there and the age and IPUMS code agree. Sons whose HISTID
    is already known show whether the same lookup returns it.
    """
    from .io import database

    columns = ["year_son1", "histid_son1", "serial_son1", "pernum_son1", "age_son1", "occ1950_son1"]
    sons = cohort.loc[cohort.occ1950_son1.notna(), columns].drop_duplicates()
    sons.columns = ["year", "histid", "serial", "pernum", "age", "occ1950"]
    sons = sons.astype({"year": int, "serial": "int64", "pernum": "int64", "histid": "string"})
    sons["histid"] = sons.histid.fillna("")
    if sons.duplicated(["year", "serial", "pernum"]).any():
        raise ValueError("Each son record needs one identifier, age and code.")
    parts, audit = [], {}
    for year, part in sons.groupby("year"):
        path = config["workspace"] / "derived" / "census" / f"{year}.parquet"
        with database(config) as db:
            db.register("sons", part[["serial", "pernum"]])
            census = db.execute(
                "SELECT serial, pernum, histid AS census_histid, age AS census_age, occ1950 AS census_occ1950 "
                "FROM (SELECT *, count(*) OVER (PARTITION BY serial, pernum) AS n FROM read_parquet(?)) "
                "JOIN sons USING (serial, pernum) WHERE n = 1", [str(path)]).df()
        part = part.merge(census, on=["serial", "pernum"], how="left", validate="1:1")
        found = part.census_histid.fillna("").astype(str).ne("").to_numpy(dtype=bool)
        consistent = found & part.census_age.eq(part.age).to_numpy(dtype=bool) & \
            part.census_occ1950.eq(part.occ1950).to_numpy(dtype=bool)
        had = part.histid.ne("").to_numpy(dtype=bool)
        fill = ~had & consistent
        part["id_source"] = np.where(had, "cohort", np.where(fill, "census_serial_pernum", "unresolved"))
        part.loc[fill, "histid"] = part.loc[fill, "census_histid"].astype(str)
        same = part.census_histid.astype(object).eq(part.histid.astype(object)).to_numpy(dtype=bool)
        audit[int(year)] = {
            "son_records": len(part), "histid_in_cohort": int(had.sum()),
            "census_lookup_returns_cohort_histid": float(same[had].mean()) if had.any() else None,
            "filled_from_census": int(fill.sum()), "unresolved": int((~had & ~fill).sum()),
        }
        parts.append(part.loc[part.id_source.ne("unresolved"), ["year", "histid", "age", "occ1950", "serial",
                                                                "pernum", "id_source"]])
    records = pd.concat(parts, ignore_index=True)
    records["histid"] = records.histid.astype(str)
    if records.duplicated(["year", "histid"]).any():
        raise ValueError("A HISTID is used for two son records.")
    return records.sort_values(["year", "histid"]).reset_index(drop=True), audit


def verify(records, raw):
    """Join raw text by HISTID; unique, same age, male and non-empty text are required."""
    duplicate = raw.histid.duplicated(keep=False)
    merged = records.merge(raw.loc[~duplicate], on="histid", how="left", indicator="raw_match", validate="1:1")
    matched = merged.raw_match.eq("both")
    consistent = matched & merged.raw_age.eq(merged.age) & merged.raw_sex.eq(1)
    text = merged.occstr.fillna("").str.strip().ne("")
    merged["usable_text"] = consistent & text
    merged["raw_match"] = merged.raw_match.astype(str)
    audit = {
        "records": len(records), "matched": int(matched.sum()),
        "duplicate_raw_ids": int(raw.loc[duplicate, "histid"].nunique()),
        "age_or_sex_mismatches": int((matched & ~consistent).sum()),
        "empty_text": int((consistent & ~text).sum()), "usable_text": int(merged.usable_text.sum()),
        "raw_code_equals_extract_code": float(merged.loc[matched, "raw_occ1950"].eq(
            merged.loc[matched, "occ1950"]).mean()) if matched.any() else None,
    }
    return merged, audit


def harvest_year(config, output, year, group="fathers"):
    records = pd.read_parquet(output / f"{group}.parquet")
    records = records.loc[records.year.eq(year)].reset_index(drop=True)
    if year in SCAN_YEARS:
        from .recovery import archive_layout, scan_texts
        path = Path({**config["recovery_archives"], **config.get("text_archives", {})}[str(year)])
        layout, layout_sha256 = archive_layout(path, year)
        wanted = {identifier.encode("ascii") for identifier in records.histid}
        scanned, people = scan_texts(path, year, layout, wanted)
        raw = pd.DataFrame.from_records(scanned, columns=[
            "repair_histid", "occstr", "raw_age", "raw_sex", "raw_occ1950", "source_row", "encoding_fallback",
        ]).rename(columns={"repair_histid": "histid"})
        source = {"archive": str(path), "layout_sha256": layout_sha256, "person_rows_scanned": people}
    elif year in LOOKUP_YEARS:
        from .io import database
        path = config["workspace"] / "derived" / "raw" / f"{year}.parquet"
        with database(config) as db:
            db.register("wanted", records[["histid"]])
            raw = db.execute("SELECT r.histid, r.occstr, r.raw_age, r.raw_sex, r.raw_occ1950, r.source_row "
                             "FROM read_parquet(?) r JOIN wanted USING (histid)", [str(path)]).df()
        raw["encoding_fallback"] = False  # The lookup audit counts non-UTF-8 text for the whole year.
        source = {"lookup": str(path), "lookup_audit": json.loads(path.with_suffix(".json").read_text())["counts"]}
    else:
        raise ValueError(f"No raw source for {year} {group} records.")
    merged, audit = verify(records, raw)
    temporary = output / f"texts-{year}.parquet.part"
    merged.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(output / f"texts-{year}.parquet")
    write_json(output / f"texts-{year}.json", {"year": year, **source, **audit})
    print(json.dumps({"year": year, **audit}), flush=True)


def harvest(config, config_path, output, group="fathers"):
    from .jobs import execute_queue

    roles = RECORD_GROUPS[group]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": f"selecting_{group}", "updated": now()})
    fields = ("year", "histid", "age", "occ1950") + (("serial", "pernum") if group == "sons" else ())
    cohort = pd.read_parquet(config["workspace"] / "derived" / f"baseline_cohort_{config['cohort']}.parquet",
                             columns=[f"{field}_{role}" for role in roles for field in fields])
    if group == "sons":
        records, identifiers = son_records(config, cohort)
    else:
        records, identifiers = observations(cohort, roles), None
    years = sorted(int(year) for year in records.year.unique())
    if set(years) - set(SCAN_YEARS) - set(LOOKUP_YEARS):
        raise ValueError(f"Unexpected {group} years: {years}")
    records.to_parquet(output / f"{group}.parquet", index=False, compression="zstd")
    write_json(output / f"{group}.json", {"cohort": config["cohort"], "roles": list(roles), "records": len(records),
                                          "by_year": {int(k): int(v) for k, v in records.year.value_counts().items()},
                                          "identifiers": identifiers})
    prefix = [sys.executable, "-u", "-m", "Tools.ward.recode_fathers", "--config", str(Path(config_path).resolve()),
              "harvest-year", "--group", group, "--output", str(output), "--year"]
    # The longest scan starts first; the lookups run once a worker is free.
    order = sorted(years, key=lambda year: (year not in SCAN_YEARS, -int((records.year == year).sum())))
    execute_queue([(f"text-{year}", prefix + [str(year)]) for year in order], output / "logs",
                  output / "status.json", workers=2)


# Classification ---------------------------------------------------------------------------

def classify(harvest_dirs, model_manifest, output, model_name="occ1950"):
    """Predict once per distinct model input; finished chunks are kept, so a rerun resumes.

    Several harvests (e.g. fathers and sons) are coded together. A person record
    found in more than one must carry the same text in each.
    """
    from .classify_recovery import load_model, predict_chunk

    output.mkdir(parents=True, exist_ok=True)

    def status(state, **fields):
        write_json(output / "status.json", {"state": state, "updated": now(), **fields})

    status("loading_model")
    model, _ = load_model(output, model_manifest, [str(path) for path in harvest_dirs], model_name)
    write_json(output / "vocabulary.json", {str(code): model.key_desc[index] for index, code in model.key.items()})
    texts = pd.concat([pd.read_parquet(directory / f"texts-{year}.parquet",
                                       columns=["year", "histid", "occstr", "usable_text"])
                       for directory in harvest_dirs for year in (*SCAN_YEARS, *LOOKUP_YEARS)
                       if (directory / f"texts-{year}.json").is_file()], ignore_index=True)
    texts = texts.loc[texts.usable_text].drop(columns="usable_text")
    texts["occstr"] = texts.occstr.str.strip()
    texts = texts.drop_duplicates()
    if texts.duplicated(["year", "histid"]).any():
        raise ValueError("A person record has different texts in two harvests.")
    distinct = texts[["occstr"]].drop_duplicates().reset_index(drop=True)
    distinct["model_input"] = model._prep_str(distinct.occstr.tolist())
    texts = texts.merge(distinct, on="occstr", validate="m:1")
    inputs = (distinct.loc[distinct.model_input.str.strip().ne("")]
              .sort_values(["model_input", "occstr"], kind="stable")
              .drop_duplicates("model_input").reset_index(drop=True))
    inputs["text_id"] = inputs.index + 1
    inputs.to_parquet(output / "unique_inputs.parquet", index=False)

    chunks = output / "chunks"
    chunks.mkdir(exist_ok=True)
    for start in range(0, len(inputs), CHUNK_SIZE):
        part = inputs.iloc[start:start + CHUNK_SIZE]
        path = chunks / f"{start:08}.parquet"
        if path.is_file():
            if pd.read_parquet(path, columns=["text_id"]).text_id.tolist() != part.text_id.tolist():
                raise ValueError(f"Saved chunk {path.name} belongs to different inputs.")
            continue
        temporary = path.with_suffix(".part")
        predict_chunk(model, part).to_parquet(temporary, index=False)
        temporary.replace(path)
        status("predicting", unique_inputs=len(inputs), predicted=start + len(part), records=len(texts))

    predictions = pd.concat([pd.read_parquet(path) for path in sorted(chunks.glob("*.parquet"))], ignore_index=True)
    if not predictions.text_id.equals(inputs.text_id):
        raise ValueError("Predictions do not cover the full list of unique inputs.")
    predictions.to_parquet(output / "predictions.parquet", index=False)
    records = texts.merge(inputs[["model_input", "text_id"]], on="model_input", how="left", validate="m:1")
    records = records.merge(predictions, on="text_id", how="left", validate="m:1")
    records[["year", "histid", "text_id", "predicted_codes", "sequence_confidence"]].to_parquet(
        output / "record_codes.parquet", index=False, compression="zstd")
    status("complete", unique_inputs=len(inputs), records=len(records))


# Analysis ---------------------------------------------------------------------------------

def code_status(codes):
    """One occupational OCC1950 code, or the reason there is none."""
    if codes is None or isinstance(codes, float):  # No model input, so no prediction row.
        return "no_prediction", None
    codes = list(codes)
    if not codes:
        return "no_prediction", None
    if len(codes) > 1:
        return "several_codes", None
    if not str(codes[0]).isdecimal():
        return "no_prediction", None
    code = int(codes[0])
    return ("single_code", code) if code <= 970 else ("non_occupational", None)


def father_codes(harvest_dir, classification):
    """Every father record with its IPUMS code, the model's code and the reason one is missing."""
    texts = pd.concat([pd.read_parquet(path, columns=["year", "histid", "occ1950", "usable_text"])
                       for path in sorted(harvest_dir.glob("texts-*.parquet"))], ignore_index=True)
    path = classification / "record_codes.parquet"
    codes = pd.read_parquet(path if path.is_file() else classification / "father_codes.parquet")
    merged = texts.merge(codes, on=["year", "histid"], how="left", validate="1:1")
    results = merged.predicted_codes.map(code_status)
    merged["status"] = results.map(lambda r: r[0])
    merged["model_code"] = pd.array(results.map(lambda r: r[1]).tolist(), dtype="Int64")
    merged.loc[~merged.usable_text, "status"] = "no_text"
    merged.loc[~merged.usable_text, "model_code"] = pd.NA
    return merged.drop(columns=["predicted_codes"])


def attach_model_codes(cohort, fathers):
    """Add each role's model code, confidence and status, aligned to the cohort rows."""
    out = cohort.copy()
    keys = fathers[["year", "histid", "model_code", "sequence_confidence", "status"]]
    for role in ROLES:
        present = out[f"occ1950_{role}"].notna()
        lookup = pd.DataFrame({"year": out[f"year_{role}"].where(present).astype("Int64"),
                               "histid": out[f"histid_{role}"].where(present)})
        joined = lookup.merge(keys.assign(year=keys.year.astype("Int64")), on=["year", "histid"],
                              how="left", validate="m:1")
        out[f"model_occ1950_{role}"] = joined.model_code.array
        out[f"model_conf_{role}"] = joined.sequence_confidence.to_numpy()
        status = joined.status.fillna("no_text").to_numpy(dtype=object)
        out[f"model_status_{role}"] = np.where(present.to_numpy(), status, "absent")
    return out


def model_scores(cohort, lookups):
    """Direct Ward scores for the model's codes; a code without a direct score is not usable."""
    from .selection import attach_song_scores

    trial = cohort.copy()
    for role in ROLES:
        trial[f"occ1950_{role}"] = trial[f"model_occ1950_{role}"].astype("float")
    scored = attach_song_scores(trial, *lookups, fallback=False)
    out = cohort.copy()
    for role, score in SCORES.items():
        out[f"model_{score}"] = scored[score].to_numpy()
        missing = out[f"model_status_{role}"].eq("single_code") & out[f"model_{score}"].isna()
        out.loc[missing, f"model_status_{role}"] = "no_direct_score"
        out.loc[out[f"model_status_{role}"].eq("single_code"), f"model_status_{role}"] = "usable"
    return out


def common_rows(cohort):
    """Pairs where every father observation that IPUMS coded also has a usable model score."""
    return cohort.model_status_pop1.eq("usable") & cohort.model_status_pop2.isin(["usable", "absent"])


def variant_frame(common, roles):
    from .estimators import age_residuals
    from .face_value import OUTCOMES

    frame = common.copy()
    for role in roles:
        frame[SCORES[role]] = frame[f"model_{SCORES[role]}"]
    for outcome, weight in OUTCOMES:
        frame[outcome + "_r"] = age_residuals(frame, outcome, weight).astype("float32")
    return frame


def agreement(fathers):
    """Exact and major-group agreement of the model's single codes with IPUMS, per father record."""
    coded = fathers.loc[fathers.status.eq("single_code")].copy()
    coded["exact"] = coded.model_code.astype(float).eq(coded.occ1950)
    coded["major"] = np.floor(coded.model_code.astype(float) / 100).eq(np.floor(coded.occ1950 / 100))

    def rates(frame):
        return {"father_records": len(frame), "exact": float(frame.exact.mean()), "major_group": float(frame.major.mean())}

    result = {"status": {k: int(v) for k, v in fathers.status.value_counts().items()},
              "all": rates(coded),
              "by_year": {int(year): rates(part) for year, part in coded.groupby("year")}, "by_confidence": {}}
    for low, high, label in BANDS:
        part = coded.loc[coded.sequence_confidence.ge(low) & coded.sequence_confidence.lt(high)]
        if len(part):
            result["by_confidence"][label] = {**rates(part), "share_of_records": len(part) / len(coded)}
    differ = coded.loc[~coded.exact]
    top = (differ.groupby(["occ1950", "model_code"]).size().sort_values(ascending=False).head(30))
    result["largest_disagreements"] = [{"ipums": int(i), "occcanine": int(m), "father_records": int(n)}
                                       for (i, m), n in top.items()]
    return result


def score_agreement(frame):
    """How closely the two codings' scores agree for the fathers in the regression sample."""
    sample = frame.loc[frame.weight2.notna()]
    result = {}
    for role, score in SCORES.items():
        both = sample[score].notna() & sample[f"model_{score}"].notna()
        ipums, model = sample.loc[both, score].astype(float), sample.loc[both, f"model_{score}"].astype(float)
        result[role] = {"pairs": int(both.sum()), "correlation": float(np.corrcoef(ipums, model)[0, 1]),
                        "identical_score": float(np.isclose(ipums, model, rtol=0, atol=1e-6).mean()),
                        "mean_ipums": float(ipums.mean()), "mean_occcanine": float(model.mean())}
    return result


def analyze(config, harvest_dir, classification, output):
    from .face_value import estimates
    from .io import load_lookup

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": "analyzing", "updated": now()})
    fathers = father_codes(harvest_dir, classification)
    cohort = pd.read_parquet(config["workspace"] / "derived" / f"baseline_cohort_{config['cohort']}.parquet")
    lookups = [load_lookup(config, name) for name in ("occ1950_mc_xwalk_70", "region", "songscore_recreate")]
    cohort = model_scores(attach_model_codes(cohort, fathers), lookups)
    keep = common_rows(cohort)
    common = cohort.loc[keep].copy()
    status = {role: {k: int(v) for k, v in cohort.loc[cohort.weight2.notna(), f"model_status_{role}"]
                     .value_counts().items()} for role in ROLES}
    results = {
        "cohort": config["cohort"], "status": "occcanine_codes_unreviewed",
        "father_records": agreement(fathers), "regression_pairs_by_model_status": status,
        "regression_pairs": {"baseline": int(cohort.weight2.notna().sum()), "common": int(common.weight2.notna().sum())},
        "scores": score_agreement(common), "estimates": [],
    }
    for row in estimates(cohort):  # The saved baseline residuals: Ward's full sample.
        results["estimates"].append({"variant": "ipums_full_sample", **row})
    for name, roles in VARIANTS.items():
        frame = variant_frame(common, roles)
        results["estimates"] += [{"variant": name, **row} for row in estimates(frame)]
    write_json(output / "results.json", results)
    table = pd.DataFrame(results["estimates"])
    table.to_csv(output / "estimates.csv", index=False)
    pd.DataFrame(results["father_records"]["largest_disagreements"]).to_csv(output / "disagreements.csv", index=False)
    write_json(output / "status.json", {"state": "complete", "updated": now()})
    print(table.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="Tools/ward/server.json")
    commands = parser.add_subparsers(dest="command", required=True)
    gather = commands.add_parser("harvest")
    gather.add_argument("--group", choices=sorted(RECORD_GROUPS), default="fathers")
    gather.add_argument("--output", type=Path, required=True)
    year = commands.add_parser("harvest-year")
    year.add_argument("--group", choices=sorted(RECORD_GROUPS), default="fathers")
    year.add_argument("--output", type=Path, required=True)
    year.add_argument("--year", type=int, required=True)
    predict = commands.add_parser("classify")
    predict.add_argument("--harvest", type=Path, nargs="+", required=True)
    predict.add_argument("--model", choices=("occ1950", "hisco"), default="occ1950")
    predict.add_argument("--model-manifest", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("analyze")
    compare.add_argument("--harvest", type=Path, required=True)
    compare.add_argument("--classification", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    config = None if args.command == "classify" else config_from(args.config)
    if args.command == "harvest":
        harvest(config, args.config, args.output.resolve(), args.group)
    elif args.command == "harvest-year":
        harvest_year(config, args.output.resolve(), args.year, args.group)
    elif args.command == "classify":
        classify(args.harvest, json.loads(args.model_manifest.read_text()), args.output, args.model)
    else:
        analyze(config, args.harvest, args.classification, args.output)


if __name__ == "__main__":
    main()
