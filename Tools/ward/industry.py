"""Add Census industry text to a second Ward review round.

The 1900 Census asked no industry question, so this round covers the sampled
occupation texts observed for 1910 and 1920 fathers. Each case is one sampled
occupation text together with one industry string recorded alongside it.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
from zipfile import ZipFile

import pandas as pd
import yaml

from .io import config_from, write_json
from .jobs import execute_queue
from .raw import _field, _number, encrypted_archive, person_layout, raw_lines
from .recovery import PAIR_KEY
from .review_app import connect


YEARS = (1910, 1920)
FIELDS = ("histid", "age", "sex", "occstr", "indstr", "ind1950")

SCHEMA = """
CREATE TABLE codebook (code TEXT PRIMARY KEY, label TEXT NOT NULL);
CREATE TABLE cases (
    id INTEGER PRIMARY KEY, text_id INTEGER NOT NULL, occupation TEXT NOT NULL, industry TEXT NOT NULL,
    confidence REAL NOT NULL, codes TEXT NOT NULL, band INTEGER NOT NULL,
    population_n INTEGER NOT NULL, sample_n INTEGER NOT NULL,
    years TEXT NOT NULL, pair_count INTEGER NOT NULL, round1_case_id INTEGER NOT NULL,
    UNIQUE (text_id, industry)
);
CREATE TABLE decisions (
    case_id INTEGER PRIMARY KEY REFERENCES cases(id),
    decision TEXT NOT NULL CHECK (decision IN ('accept','reject','correct')),
    corrected_code TEXT REFERENCES codebook(code), note TEXT NOT NULL, reviewer TEXT NOT NULL,
    reviewed_utc TEXT NOT NULL, revision INTEGER NOT NULL,
    CHECK ((decision = 'correct') = (corrected_code IS NOT NULL))
);
"""


def _decode(value):
    try:
        return value.decode("utf-8"), False
    except UnicodeDecodeError:
        return value.decode("latin-1"), True


def _archive_dictionary(path, year):
    with ZipFile(path) as zip_file:
        names = [name for name in zip_file.namelist() if name.endswith((".yml", ".yaml"))]
    if len(names) != 1:
        raise ValueError(f"Expected one data dictionary in the {year} archive.")
    with encrypted_archive(path, year) as archive:
        for entry in archive:
            if entry.pathname == names[0]:
                return b"".join(entry.get_blocks())
    raise ValueError(f"Could not read the {year} data dictionary.")


def source_for(config, year):
    """Use an expanded raw file when configured, otherwise the encrypted delivery."""
    raw = config.get("raw_sources", {}).get(str(year), {})
    if "data" in raw:
        source, dictionary = {"data": raw["data"]}, Path(raw["layout"]).read_bytes()
    else:
        path = Path(config["recovery_archives"][str(year)])
        source, dictionary = {"archive": str(path)}, _archive_dictionary(path, year)
    layout = person_layout(yaml.safe_load(dictionary), FIELDS)
    return source, layout, hashlib.sha256(dictionary).hexdigest()


def scan_industry(source, year, layout, wanted):
    """Read industry text for the wanted HISTIDs, scanning to EOF to detect duplicates."""
    start = layout["histid"]["start_column"] - 1
    end = start + layout["histid"]["width"]
    people, records = 0, []
    with raw_lines(source, year) as stream:
        for source_row, line in enumerate(stream):
            if line.startswith(b"H") or not line.strip():
                continue
            if not line.startswith(b"P") or len(line) < end:
                raise ValueError(f"Invalid {year} record layout at row {source_row}.")
            people += 1
            identifier = line[start:end].strip()
            if identifier in wanted:
                occupation, occupation_fallback = _decode(_field(line, layout["occstr"]))
                industry, industry_fallback = _decode(_field(line, layout["indstr"]))
                records.append({
                    "repair_histid": identifier.decode("ascii"),
                    "raw_occstr": occupation,
                    "indstr": industry,
                    "raw_ind1950": _number(_field(line, layout["ind1950"]), layout["ind1950"]),
                    "raw_age": _number(_field(line, layout["age"]), layout["age"]),
                    "raw_sex": _number(_field(line, layout["sex"]), layout["sex"]),
                    "raw_source_row": source_row,
                    "encoding_fallback": occupation_fallback or industry_fallback,
                })
            if people % 5_000_000 == 0:
                print(json.dumps({"stage": "industry_scan", "year": year, "person_rows": people,
                                  "matched_records": len(records), "requested_ids": len(wanted)}), flush=True)
    return records, people


def harvest_year(config, classification, output, year):
    pairs = pd.read_parquet(classification / "candidate_predictions.parquet",
                            columns=["repair_year", "repair_histid", "repair_age", "occstr", "source_row"])
    pairs = pairs.loc[pairs.repair_year.eq(year)]
    if pairs.empty:
        raise ValueError(f"No classified candidate fathers for {year}.")
    if pairs.groupby("repair_histid")[["repair_age", "occstr", "source_row"]].nunique().gt(1).any(axis=None):
        raise ValueError("A father has inconsistent text or source rows across sons.")
    fathers = pairs.drop_duplicates("repair_histid")
    wanted = {identifier.encode("ascii") for identifier in fathers.repair_histid}
    source, layout, layout_sha256 = source_for(config, year)
    print(json.dumps({"stage": "dictionary_ready", "year": year, "requested_ids": len(wanted)}), flush=True)
    records, people = scan_industry(source, year, layout, wanted)
    raw = pd.DataFrame.from_records(records, columns=[
        "repair_histid", "raw_occstr", "indstr", "raw_ind1950", "raw_age", "raw_sex",
        "raw_source_row", "encoding_fallback"])
    duplicate = raw.repair_histid.duplicated(keep=False)
    merged = fathers.merge(raw.loc[~duplicate], on="repair_histid", how="left",
                           indicator="raw_match", validate="1:1")
    # The occupation text and row number tie each industry to the record already classified.
    same_record = (merged.raw_match.eq("both") & merged.raw_source_row.eq(merged.source_row)
                   & merged.raw_occstr.str.strip().eq(merged.occstr))
    consistent = merged.raw_age.eq(merged.repair_age) & merged.raw_sex.eq(1)
    merged["verified"] = same_record & consistent
    path = Path(source.get("data") or source["archive"])
    audit = {
        "year": year,
        "source": str(path),
        "source_bytes": path.stat().st_size,
        "source_modified_ns": path.stat().st_mtime_ns,
        "layout_sha256": layout_sha256,
        "person_rows_scanned": people,
        "requested_fathers": len(wanted),
        "matched_fathers": int(raw.repair_histid.nunique()),
        "duplicate_raw_ids": int(raw.loc[duplicate, "repair_histid"].nunique()),
        "row_or_text_mismatches": int((merged.raw_match.eq("both") & ~same_record).sum()),
        "age_sex_mismatches": int((merged.raw_match.eq("both") & ~consistent).sum()),
        "verified_fathers": int(merged.verified.sum()),
        "fathers_with_nonempty_industry": int((merged.verified & merged.indstr.fillna("").str.strip().ne("")).sum()),
        "encoding_fallbacks": int(merged.encoding_fallback.fillna(False).astype(bool).sum()),
        "unique_industry_strings": int(merged.loc[merged.verified, "indstr"].nunique()),
    }
    keep = ["repair_year", "repair_histid", "indstr", "raw_ind1950", "encoding_fallback", "verified"]
    temporary = output / f"industry-{year}.parquet.part"
    merged[keep].to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(output / f"industry-{year}.parquet")
    write_json(output / f"industry-{year}.json", audit)
    print(json.dumps(audit), flush=True)
    if audit["verified_fathers"] != len(wanted):
        raise ValueError(f"Only {audit['verified_fathers']} of {len(wanted)} {year} fathers verified.")


def industry_key(text):
    return " ".join(str(text).split()).casefold()


def build_cases(pairs, first_round):
    """Split each first-round text into one case per distinct industry string."""
    pairs = pairs.assign(display=pairs.indstr.fillna("").map(lambda value: " ".join(value.split())),
                         key=pairs.indstr.fillna("").map(industry_key))
    rows = []
    for (text_id, _), group in pairs.groupby(["text_id", "key"], sort=False):
        first = first_round[text_id]
        variants = Counter(group.display)
        rows.append({
            "text_id": int(text_id), "occupation": first["occupation"],
            # Show the most common spelling; ties resolve alphabetically.
            "industry": min(variants, key=lambda value: (-variants[value], value)),
            "confidence": first["confidence"], "codes": first["codes"], "band": first["band"],
            "population_n": first["population_n"], "sample_n": first["sample_n"],
            "years": ", ".join(map(str, sorted(set(group.repair_year.astype(int))))),
            "pair_count": len(group), "round1_case_id": first["id"],
        })
    cases = pd.DataFrame(rows).sort_values(["round1_case_id", "pair_count", "industry"],
                                           ascending=[True, False, True], kind="stable")
    cases.insert(0, "id", range(1, len(cases) + 1))
    return cases.reset_index(drop=True)


def prepare(first_workspace, classification, industry, workspace):
    status = json.loads((industry / "status.json").read_text())
    if status["state"] != "preparation_complete":
        raise ValueError("The industry harvest must finish before preparing the review.")
    with connect(first_workspace) as db:
        first_round = {row["text_id"]: dict(row) for row in db.execute("SELECT * FROM cases")}
        codebook = db.execute("SELECT code, label FROM codebook ORDER BY code").fetchall()
    pairs = pd.read_parquet(classification / "candidate_predictions.parquet",
                            columns=PAIR_KEY + ["text_id", "repair_year", "repair_histid"])
    pairs = pairs.loc[pairs.text_id.isin(list(first_round)) & pairs.repair_year.isin(YEARS)]
    harvested = pd.concat([pd.read_parquet(industry / f"industry-{year}.parquet") for year in YEARS],
                          ignore_index=True)
    pairs = pairs.merge(harvested, on=["repair_year", "repair_histid"], how="left",
                        validate="m:1", indicator=True)
    if not pairs._merge.eq("both").all() or not pairs.verified.astype(bool).all():
        raise ValueError("Every sampled 1910/1920 pair needs a verified industry record.")
    expected = {text_id for text_id, row in first_round.items()
                if {"1910", "1920"} & set(row["years"].split(", "))}
    cases = build_cases(pairs, first_round)
    if set(cases.text_id) != expected:
        raise ValueError("The industry cases do not cover the expected first-round texts.")

    workspace.mkdir(parents=True, exist_ok=False)
    columns = ["id", "text_id", "occupation", "industry", "confidence", "codes", "band",
               "population_n", "sample_n", "years", "pair_count", "round1_case_id"]
    with connect(workspace) as db:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO codebook VALUES (?,?)", [tuple(row) for row in codebook])
        db.executemany(f"INSERT INTO cases ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})",
                       [tuple(row[c] for c in columns) for row in cases[columns].to_dict("records")])
    (workspace / "access-code.txt").write_text(secrets.token_urlsafe(32) + "\n", encoding="utf-8")
    per_text = cases.groupby("text_id").size()
    audit = {
        "first_round_workspace": str(first_workspace), "classification": str(classification),
        "industry_harvest": str(industry), "created_utc": datetime.now(timezone.utc).isoformat(),
        "sampling_unit": "first-round occupation text by distinct industry string (1910 and 1920 fathers)",
        "review_design": "model-assisted, prediction and confidence displayed; model saw occupation text only",
        "first_round_texts": len(first_round), "texts_with_1910_or_1920_fathers": len(expected),
        "cases": len(cases), "pairs": int(cases.pair_count.sum()),
        "cases_with_blank_industry": int(cases.industry.eq("").sum()),
        "cases_per_text": {"max": int(per_text.max()), "mean": round(float(per_text.mean()), 3)},
        "cases_by_band": {int(k): int(v) for k, v in cases.groupby("band").size().items()},
    }
    (workspace / "sample_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="Tools/ward/server.json")
    commands = parser.add_subparsers(dest="command", required=True)
    harvest = commands.add_parser("harvest", help="Read 1910/1920 industry text for classified fathers.")
    harvest.add_argument("--classification", type=Path, required=True)
    harvest.add_argument("--output", type=Path, required=True)
    harvest.add_argument("--year", type=int, choices=YEARS, help="Worker for one year.")
    review = commands.add_parser("prepare", help="Build the industry review workspace.")
    review.add_argument("--first-round", type=Path, required=True)
    review.add_argument("--classification", type=Path, required=True)
    review.add_argument("--industry", type=Path, required=True)
    review.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "prepare":
        prepare(args.first_round, args.classification, args.industry, args.workspace)
        return

    config = config_from(args.config)
    classification, output = args.classification.resolve(), args.output.resolve()
    if args.year is not None:
        harvest_year(config, classification, output, args.year)
        return
    output.mkdir(parents=True, exist_ok=False)
    prefix = [sys.executable, "-u", "-m", "Tools.ward.industry", "--config", str(Path(args.config).resolve()),
              "harvest", "--classification", str(classification), "--output", str(output)]
    tasks = [(f"industry-{year}", prefix + ["--year", str(year)]) for year in YEARS]
    execute_queue(tasks, output / "logs", output / "status.json")


if __name__ == "__main__":
    main()
