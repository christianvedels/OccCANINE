"""Run with python -m Tools.ward --config Tools/ward/server.json COMMAND."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .estimators import age_residuals, estimate_cohort
from .io import config_from, preflight, prepare_census, prepare_links, source_fingerprint, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="Tools/ward/server.json")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="Audit source headers and missing weighting variables.")
    commands.add_parser("prepare-links", help="Cache Ward's supplied conservative CLP links.")
    commands.add_parser("assembly-recipe", help="Audit the ordered merges parsed from Ward's source.")
    commands.add_parser("build-wide", help="Construct linked records before occupation exclusions.")
    commands.add_parser("baseline", help="Run the complete baseline driver after source preflight passes.")
    commands.add_parser("run", help="Prepare with two workers, then run the baseline, recording job status.")
    commands.add_parser("status", help="Print the current server job status.")
    census = commands.add_parser("prepare-census", help="Stream selected Census columns to private Parquet files.")
    census.add_argument("--years", type=int, nargs="+")
    census.add_argument("--row-limit", type=int, help="Diagnostic only; produces a separately named sample cache.")
    raw = commands.add_parser("prepare-raw", help="Stream immigration year and occupation text from the raw delivery.")
    raw.add_argument("--years", type=int, nargs="+", required=True)
    raw.add_argument("--row-limit", type=int)
    estimate = commands.add_parser("estimate", help="Estimate from scored, weighted, selected records.")
    estimate.add_argument("--input", type=Path, required=True)
    estimate.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = config_from(args.config)
    try:
        if args.command == "preflight":
            report = preflight(config)
            print(json.dumps({"status": "passed", "years": list(report["census"])}))
        elif args.command == "prepare-links":
            prepare_links(config)
        elif args.command == "assembly-recipe":
            from zipfile import ZipFile
            from .construction import assembly_recipe
            with ZipFile(config["archive"]) as archive:
                recipe = assembly_recipe(archive.read("build/code/build_census.do").decode("utf-8-sig"))
            write_json(config["workspace"] / "results" / "assembly_recipe.json", recipe)
            print(json.dumps(recipe, indent=2))
        elif args.command == "build-wide":
            from .construction import build_wide
            build_wide(config)
        elif args.command == "baseline":
            from .pipeline import baseline
            result = baseline(config)
            print(json.dumps({k: result[k] for k in ("cohort", "OLS", "IV", "baseline_validation")}, indent=2))
        elif args.command == "run":
            from .jobs import run
            run(args.config)
        elif args.command == "status":
            print((config["workspace"] / "results" / "job_status.json").read_text())
        elif args.command == "prepare-census":
            for year in args.years or sorted(config["census"]):
                print(json.dumps(prepare_census(config, year, row_limit=args.row_limit), default=str))
        elif args.command == "prepare-raw":
            from .raw import prepare_raw
            for year in args.years:
                print(json.dumps(prepare_raw(config, year, row_limit=args.row_limit), default=str))
        elif args.command == "estimate":
            frame = pd.read_parquet(args.input)
            required = {"cohort_son1", "age_son1", "age_pop1", "serial_pop1", "age_pop2", "race_son1",
                        "rlit_song_adj", "frlit_song_adj", "frlit_song_adj2", "weight1", "weight2"}
            if required - set(frame):
                raise ValueError(f"Prepared input is missing {sorted(required - set(frame))}")
            # The second-father age exclusion occurs after fitting linkage weights.
            frame.loc[~frame.age_pop2.between(20, 60), "weight2"] = float("nan")
            frame = frame.loc[frame.race_son1.le(2)].copy()
            for outcome, weight in (("rlit_song_adj", "weight1"), ("frlit_song_adj", "weight1"),
                                    ("frlit_song_adj2", "weight2")):
                frame[outcome + "_r"] = age_residuals(frame, outcome, weight).astype("float32")
            result = estimate_cohort(frame, config["cohort"])
            result["baseline_validation"] = "not_yet_compared_to_published_estimates"
            result["source_code_sha256"] = source_fingerprint(config)
            write_json(args.output or config["workspace"] / "results" / "baseline.json", result)
            print(json.dumps(result, indent=2))
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
