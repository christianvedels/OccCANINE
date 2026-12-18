"""Find single-occupation recovery candidates and collect their raw Census text."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as pq
import yaml

from .io import config_from, database, load_lookup, write_json
from .jobs import execute_queue
from .raw import _field, _number, encrypted_archive, person_layout, raw_lines
from .selection import ADULT_YEARS, CHILD_YEARS, FIELDS, attach_song_scores, select_observations


PAIR_KEY = ["serial_son1", "pernum_son1", "serial_pop1", "pernum_pop1"]
RAW_FIELDS = ("histid", "age", "sex", "occ1950", "occstr")


def select_candidates(config):
    """Test one paternal 979 at a time using the unchanged Ward selection rules."""
    derived = config["workspace"] / "derived"
    wide = derived / "construction" / "wide_before_occupation_exclusion.parquet"
    columns = set(pq.ParquetFile(wide).schema_arrow.names)
    years = sorted(set(CHILD_YEARS) | set(ADULT_YEARS))
    possible = [year for year in years if f"occ1950{year}f" in columns]
    wanted = ["prime", *(f"age_son{year}f" for year in CHILD_YEARS)]
    wanted += [f"{field}{year}{role}" for year in years for role in ("f", "s") for field in FIELDS]
    wanted += [f"histid_{year}{role}" for year in years for role in ("f", "s")]
    projection = ",".join(column for column in wanted if column in columns)
    birth = ",".join(f"{year}-age_son{year}f" for year in CHILD_YEARS if f"age_son{year}f" in columns)
    near_prime = " OR ".join(
        f"(occ1950{year}f=979 AND prime IN ({year-10},{year},{year+10}))" for year in possible
    )
    with database(config) as db:
        wide_rows = db.execute(
            f"SELECT {projection} FROM read_parquet(?) "
            f"WHERE floor(coalesce({birth}) / 10 + 0.5) * 10 = ? AND ({near_prime})",
            [str(wide), config["cohort"]],
        ).df()
    baseline = pd.read_parquet(derived / f"baseline_cohort_{config['cohort']}.parquet",
                               columns=PAIR_KEY + ["occ1950_pop2", "weight2"])
    existing = baseline.loc[baseline.occ1950_pop2.notna(), PAIR_KEY].drop_duplicates()
    print(json.dumps({"stage": "candidate_screen", "linked_rows": len(wide_rows)}), flush=True)

    parts = []
    for year in possible:
        occupation = f"occ1950{year}f"
        rows = wide_rows.loc[wide_rows[occupation].eq(979) &
                             wide_rows.prime.isin([year - 10, year, year + 10])].copy()
        if rows.empty:
            continue
        # An in-memory valid code tests eligibility. Restore 979 before saving.
        rows[occupation] = 0
        trial = select_observations(rows)
        first = trial.year_pop1.eq(year) & trial.occ1950_pop1.eq(0)
        second = trial.year_pop2.eq(year) & trial.occ1950_pop2.eq(0)
        eligible = (first ^ second) & trial.cohort_son1.eq(config["cohort"]) \
            & trial.race_son1.le(2) & trial.age_pop2.between(20, 60) & trial.occ1950_pop2.notna()
        trial = trial.loc[eligible].copy()
        trial["repair_year"] = year
        for role, mask in (("pop1", first), ("pop2", second)):
            repair = mask.loc[trial.index]
            trial.loc[repair, f"occ1950_{role}"] = 979
            trial.loc[repair, "repair_role"] = role
            trial.loc[repair, "repair_histid"] = trial.loc[repair, f"histid_{role}"]
            trial.loc[repair, "repair_age"] = trial.loc[repair, f"age_{role}"]
        trial["needs_paternal_recovery"] = True
        trial = trial.merge(existing, on=PAIR_KEY, how="left", indicator=True, validate="m:1")
        parts.append(trial.loc[trial["_merge"].eq("left_only")].drop(columns="_merge"))

    if not parts:
        raise ValueError("No linked records with a paternal 979 to screen.")
    candidates = attach_song_scores(pd.concat(parts, ignore_index=True),
                                    load_lookup(config, "occ1950_mc_xwalk_70"),
                                    load_lookup(config, "region"),
                                    load_lookup(config, "songscore_recreate"), fallback=False)
    direct = (candidates.direct_score_son1
              & (candidates.repair_role.eq("pop1") | candidates.direct_score_pop1)
              & (candidates.repair_role.eq("pop2") | candidates.direct_score_pop2))
    result = candidates.loc[direct].copy()
    # Prefer Ward's +10 father observation. Keep alternatives for text coverage.
    result["gap"] = result.year_pop2 - result.year_pop1
    result = result.sort_values("gap", ascending=False, kind="stable")
    result["preferred_repair"] = ~result.duplicated(PAIR_KEY)
    counts = result.loc[result.preferred_repair].groupby("repair_year").size().to_dict()
    audit = {
        "cohort": config["cohort"],
        "baseline_pairs": int(baseline.weight2.notna().sum()),
        "structurally_eligible_pairs": len(candidates.drop_duplicates(PAIR_KEY)),
        "pairs_with_coded_scores": int(result.preferred_repair.sum()),
        "preferred_pairs_by_year": counts,
        "alternative_repairs": int((~result.preferred_repair).sum()),
    }
    return result, audit


def archive_layout(path, year):
    # The central directory check avoids accidentally choosing the wrong member.
    with ZipFile(path) as zip_file:
        names = [name for name in zip_file.namelist() if name.endswith((".yml", ".yaml"))]
        if len(names) != 1:
            raise ValueError(f"Expected one data dictionary in the {year} archive.")
    with encrypted_archive(path, year) as archive:
        for entry in archive:
            if entry.pathname == names[0]:
                data = b"".join(entry.get_blocks())
                return person_layout(yaml.safe_load(data), RAW_FIELDS), hashlib.sha256(data).hexdigest()
    raise ValueError(f"Could not read the {year} data dictionary.")


def scan_texts(path, year, layout, wanted):
    """Scan through EOF so duplicate source IDs are detectable."""
    start = layout["histid"]["start_column"] - 1
    end = start + layout["histid"]["width"]
    people = 0
    matches = []
    seen = set()
    with raw_lines({"archive": path}, year) as stream:
        for source_row, line in enumerate(stream):
            if line.startswith(b"H") or not line:
                continue
            if not line.startswith(b"P") or len(line) < end:
                raise ValueError(f"Invalid {year} record layout at row {source_row}.")
            people += 1
            identifier = line[start:end].strip()
            if identifier in wanted:
                text = _field(line, layout["occstr"])
                try:
                    occupation = text.decode("utf-8")
                    fallback = False
                except UnicodeDecodeError:
                    occupation = text.decode("latin-1")
                    fallback = True
                matches.append({
                    "repair_histid": identifier.decode("ascii"),
                    "occstr": occupation,
                    "raw_age": _number(_field(line, layout["age"]), layout["age"]),
                    "raw_sex": _number(_field(line, layout["sex"]), layout["sex"]),
                    "raw_occ1950": _number(_field(line, layout["occ1950"]), layout["occ1950"]),
                    "source_row": source_row,
                    "encoding_fallback": fallback,
                })
                seen.add(identifier)
            if people % 1_000_000 == 0:
                print(json.dumps({"stage": "raw_scan", "year": year, "person_rows": people,
                                  "matched_ids": len(seen), "requested_ids": len(wanted)}), flush=True)
    return matches, people


def harvest_year(config, output, year):
    candidates = pd.read_parquet(output / "candidates.parquet")
    candidates = candidates.loc[candidates.repair_year.eq(year)].copy()
    wanted = {identifier.encode("ascii") for identifier in candidates.repair_histid.dropna() if identifier}
    if not wanted:
        raise ValueError(f"No candidate identifiers for {year}.")
    path = Path(config["recovery_archives"][str(year)])
    layout, layout_sha256 = archive_layout(path, year)
    print(json.dumps({"stage": "dictionary_ready", "year": year, "requested_ids": len(wanted)}), flush=True)
    records, people = scan_texts(path, year, layout, wanted)
    raw = pd.DataFrame.from_records(records, columns=[
        "repair_histid", "occstr", "raw_age", "raw_sex", "raw_occ1950", "source_row", "encoding_fallback"
    ])
    duplicate = raw.repair_histid.duplicated(keep=False)
    merged = candidates.merge(raw.loc[~duplicate], on="repair_histid", how="left",
                              indicator="raw_match", validate="m:1")
    string_present = merged.occstr.fillna("").str.strip().ne("")
    consistent = merged.raw_age.eq(merged.repair_age) & merged.raw_sex.eq(1)
    merged["has_usable_source_text"] = string_present & consistent
    preferred = merged.loc[merged.preferred_repair]
    audit = {
        "year": year,
        "archive": str(path),
        "archive_bytes": path.stat().st_size,
        "archive_modified_ns": path.stat().st_mtime_ns,
        "layout_sha256": layout_sha256,
        "person_rows_scanned": people,
        "requested_ids": len(wanted),
        "matched_ids": int(raw.repair_histid.nunique()),
        "duplicate_raw_ids": int(raw.loc[duplicate, "repair_histid"].nunique()),
        "preferred_pairs": len(preferred),
        "preferred_pairs_with_unique_raw_id": int(preferred.raw_match.eq("both").sum()),
        "preferred_pairs_with_nonempty_text": int(string_present.loc[preferred.index].sum()),
        "preferred_pairs_with_text_and_consistent_age_sex": int(preferred.has_usable_source_text.sum()),
        "age_sex_mismatches": int((merged.raw_match.eq("both") & ~consistent).sum()),
        "alternative_repairs_with_text_and_consistent_age_sex": int(
            (~merged.preferred_repair & merged.has_usable_source_text).sum()),
        "unique_available_strings": int(merged.loc[merged.has_usable_source_text, "occstr"].nunique()),
    }
    temporary = output / f"texts-{year}.parquet.part"
    merged.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(output / f"texts-{year}.parquet")
    write_json(output / f"texts-{year}.json", audit)
    print(json.dumps(audit), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="Tools/ward/server.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--year", type=int, help="Worker for one archive after candidate selection.")
    args = parser.parse_args()
    config = config_from(args.config)
    output = args.output.resolve()
    os.umask(0o077)
    if args.year is not None:
        harvest_year(config, output, args.year)
        return

    output.mkdir(parents=True, exist_ok=False)
    status = output / "status.json"
    write_json(status, {"state": "selecting_candidates"})
    try:
        candidates, audit = select_candidates(config)
        candidates.to_parquet(output / "candidates.parquet", index=False, compression="zstd")
        write_json(output / "candidates.json", audit)
        print(json.dumps(audit), flush=True)
    except Exception:
        write_json(status, {"state": "candidate_selection_failed"})
        raise
    prefix = [sys.executable, "-u", "-m", "Tools.ward.recovery",
              "--config", str(Path(args.config).resolve()), "--output", str(output)]
    tasks = [(f"raw-text-{year}", prefix + ["--year", year]) for year in sorted(config["recovery_archives"])]
    execute_queue(tasks, output / "logs", status)


if __name__ == "__main__":
    main()
