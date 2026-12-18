"""Ward's 1900 cohort with OccCANINE HISCO codes and HISCO status scores.

Sons and fathers alike get OccCANINE's HISCO code in place of the IPUMS OCC1950
code, and a HISCO status score in place of Ward's adjusted Song score. The
main score is CCC-HISCO from Clark, Cummins and Curtis (2024, Historical
Methods 57:41-66), estimated from English marriage records 1837-1939. It has
one value per HISCO code, without cohort, race or region. HISCAM-U2 from the
same file is a second scale. A code without its own score gets the mean of the
table's codes in the same HISCO unit group (3 digits), else minor group (2),
else major group (1). Ward's pairs and linkage weights are kept.

    python -m Tools.ward.hisco --fathers RUN/harvest --sons RUN/harvest \
        --classification RUN/classification --scores ccc_indices.csv --output RUN/results
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .io import config_from, write_json
from .recode_fathers import now


ROLES = ("son1", "pop1", "pop2")
WARD = {"son1": "rlit_song_adj", "pop1": "frlit_song_adj", "pop2": "frlit_song_adj2"}
SCALES = {"ccc_hisco": "CCC-HISCO", "hiscam_u2": "Hiscam_U2"}
GROUP_LEVELS = (("unit_group", 3), ("minor_group", 2), ("major_group", 1))


def hisco_status(codes, vocabulary):
    """One occupational HISCO code, or the reason there is none."""
    if codes is None or isinstance(codes, float):  # No model input, so no prediction row.
        return "no_prediction", None
    codes = [str(code) for code in codes]
    if not codes:
        return "no_prediction", None
    if len(codes) > 1:
        return "several_codes", None
    if codes[0].startswith("-"):  # -1 no title, -2 does not work, -3 not a work title
        return "non_occupational", None
    if codes[0].isdecimal() and int(codes[0]) in vocabulary:
        return "single_code", int(codes[0])
    return "no_prediction", None


def score_table(path):
    """One row per HISCO code in the CCC file; a code listed under several occupations gets their mean."""
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype={"HISCO": str})
    raw["hisco"] = pd.to_numeric(raw.HISCO.str.strip(), errors="coerce")
    raw = raw.dropna(subset=["hisco"]).astype({"hisco": int})
    table = raw.groupby("hisco").agg(**{scale: (column, "mean") for scale, column in SCALES.items()})
    spread = raw.groupby("hisco")[list(SCALES.values())].nunique().max(axis=1)
    audit = {"sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "rows": len(raw),
             "codes": len(table), **{f"codes_with_{scale}": int(table[scale].notna().sum()) for scale in SCALES},
             "codes_with_several_values": [int(code) for code in spread.index[spread.gt(1)]]}
    return table, audit


def code_scores(codes, table, scale):
    """Each code's own score, else the mean over the table's codes sharing its unit, minor or major group."""
    known = table[scale].dropna()
    digits = pd.Series(known.index.map(lambda code: f"{code:05d}"), index=known.index)
    means = {level: known.groupby(digits.str[:width]).mean() for level, width in GROUP_LEVELS}
    rows = []
    for code in pd.unique(pd.Series(codes).dropna().astype(int)):
        if code in known.index:
            rows.append((code, known[code], "code"))
            continue
        for level, width in GROUP_LEVELS:
            prefix = f"{code:05d}"[:width]
            if prefix in means[level].index:
                rows.append((code, means[level][prefix], level))
                break
        else:
            rows.append((code, np.nan, "none"))
    return pd.DataFrame(rows, columns=["hisco", scale, f"{scale}_level"])


def record_codes(fathers_dir, sons_dir, classification):
    """Each harvested person record with its HISCO status, code and confidence."""
    texts = pd.concat([pd.read_parquet(path, columns=["year", "histid", "usable_text"])
                       for directory in (fathers_dir, sons_dir) for path in sorted(directory.glob("texts-*.parquet"))],
                      ignore_index=True)
    texts = texts.sort_values("usable_text", ascending=False).drop_duplicates(["year", "histid"])
    codes = pd.read_parquet(classification / "record_codes.parquet")
    vocabulary = {int(code) for code in json.loads((classification / "vocabulary.json").read_text())
                  if code.isdecimal()}
    records = texts.merge(codes, on=["year", "histid"], how="left", validate="1:1")
    results = records.predicted_codes.map(lambda codes: hisco_status(codes, vocabulary))
    records["status"] = results.map(lambda r: r[0])
    records["hisco"] = pd.array(results.map(lambda r: r[1]).tolist(), dtype="Int64")
    records.loc[~records.usable_text, "status"] = "no_text"
    records.loc[~records.usable_text, "hisco"] = pd.NA
    return records.drop(columns=["predicted_codes", "usable_text"])


def attach(cohort, records, sons, scores):
    """Per role: HISCO code, status and both scores. Sons are found by Census year, serial and person number."""
    out = cohort.copy()
    records = records.merge(scores, on="hisco", how="left", validate="m:1")
    son_ids = sons[["year", "serial", "pernum", "histid"]].astype({"year": "int64"})
    for role in ROLES:
        present = out[f"occ1950_{role}"].notna()
        year = out[f"year_{role}"].where(present).astype("Int64")
        if role == "son1":
            lookup = pd.DataFrame({"year": year, "serial": out.serial_son1.astype("Int64"),
                                   "pernum": out.pernum_son1.astype("Int64")})
            lookup = lookup.merge(son_ids.astype({"year": "Int64", "serial": "Int64", "pernum": "Int64"}),
                                  on=["year", "serial", "pernum"], how="left", validate="m:1")[["year", "histid"]]
        else:
            lookup = pd.DataFrame({"year": year, "histid": out[f"histid_{role}"].where(present)})
        joined = lookup.merge(records.assign(year=records.year.astype("Int64")), on=["year", "histid"],
                              how="left", validate="m:1")
        out[f"hisco_{role}"] = joined.hisco.array
        out[f"hisco_conf_{role}"] = joined.sequence_confidence.to_numpy()
        status = joined.status.fillna("no_text").to_numpy(dtype=object)
        for scale in SCALES:
            out[f"{scale}_{role}"] = joined[scale].to_numpy(dtype=float)
            out[f"{scale}_level_{role}"] = joined[f"{scale}_level"].to_numpy(dtype=object)
        scored = np.logical_and.reduce([np.isfinite(out[f"{scale}_{role}"].to_numpy()) for scale in SCALES])
        status = np.where((status == "single_code") & ~scored, "no_score", status)
        status = np.where(status == "single_code", "usable", status)
        out[f"hisco_status_{role}"] = np.where(present.to_numpy(), status, "absent")
    return out


def common_rows(cohort):
    """Pairs where the son and every father record have a HISCO code with both scores."""
    return (cohort.hisco_status_son1.eq("usable") & cohort.hisco_status_pop1.eq("usable")
            & cohort.hisco_status_pop2.isin(["usable", "absent"]))


def exact_rows(cohort, scale="ccc_hisco"):
    """Pairs whose records all have their own score in the table, no group mean."""
    keep = pd.Series(True, index=cohort.index)
    for role in ROLES:
        level = cohort[f"{scale}_level_{role}"]
        keep &= level.eq("code") | (cohort[f"hisco_status_{role}"].eq("absent") if role == "pop2" else False)
    return keep


def scored_frame(frame, scale=None):
    """Put one scale in Ward's score columns (None keeps Ward's) and residualize as Ward does."""
    from .estimators import age_residuals
    from .face_value import OUTCOMES

    frame = frame.copy()
    if scale is not None:
        for role, column in WARD.items():
            frame[column] = frame[f"{scale}_{role}"]
    for outcome, weight in OUTCOMES:
        frame[outcome + "_r"] = age_residuals(frame, outcome, weight).astype("float32")
    return frame


def standardized(rows, frame):
    """Add the weighted SDs of the age-adjusted son and father scores, so scales can be compared.

    coefficient * father_sd / son_sd puts each estimate in standard deviations.
    """
    from .face_value import GROUPS

    sample = frame.loc[frame.weight2.notna()]
    spread = {}
    for group, race in GROUPS.items():
        part = sample if race is None else sample.loc[sample.race_son1.eq(race)]
        sds = {}
        for name, column in (("son_sd", "rlit_song_adj_r"), ("father_sd", "frlit_song_adj_r")):
            values, weights = part[column].to_numpy(float), part.weight2.to_numpy(float)
            keep = np.isfinite(values)
            sds[name] = float(np.sqrt(np.cov(values[keep], aweights=weights[keep]))) if keep.sum() > 1 else np.nan
        spread[group] = sds
    out = []
    for row in rows:
        sds = spread[row["group"]]
        value = row.get("coefficient", np.nan) * sds["father_sd"] / sds["son_sd"]
        out.append({**row, **sds, "standardized": float(value) if np.isfinite(value) else None})
    return out


def describe(cohort, common):
    pairs = cohort.loc[cohort.weight2.notna()]
    sample = common.loc[common.weight2.notna()]
    result = {"pairs_by_status": {role: {k: int(v) for k, v in pairs[f"hisco_status_{role}"].value_counts().items()}
                                  for role in ROLES},
              "score_source": {}, "correlation_with_ward_song": {}, "mean_score": {}}
    for scale in SCALES:
        result["score_source"][scale] = {
            role: {k: int(v) for k, v in sample.loc[sample[f"hisco_status_{role}"].eq("usable"),
                                                    f"{scale}_level_{role}"].value_counts().items()}
            for role in ROLES}
        result["correlation_with_ward_song"][scale], result["mean_score"][scale] = {}, {}
        for role, column in WARD.items():
            both = sample[column].notna() & sample[f"{scale}_{role}"].notna()
            ward, new = sample.loc[both, column].astype(float), sample.loc[both, f"{scale}_{role}"].astype(float)
            result["correlation_with_ward_song"][scale][role] = float(np.corrcoef(ward, new)[0, 1])
            result["mean_score"][scale][role] = float(new.mean())
    result["mean_score"]["ward_song"] = {role: float(sample[column].mean()) for role, column in WARD.items()}
    return result


def top_codes(common, vocabulary, scores, n=30):
    """The most frequent HISCO codes among the sons and the first fathers of the regression pairs."""
    sample = common.loc[common.weight2.notna()]
    parts = []
    for role in ("son1", "pop1"):
        counts = sample[f"hisco_{role}"].value_counts().head(n)
        part = pd.DataFrame({"role": role, "hisco": counts.index.astype(int), "pairs": counts.to_numpy(),
                             "share": (counts / len(sample)).to_numpy()})
        part["description"] = part.hisco.map(lambda code: vocabulary.get(f"{code:05d}", ""))
        parts.append(part.merge(scores, on="hisco", how="left"))
    return pd.concat(parts, ignore_index=True)


def analyze(config, fathers_dir, sons_dir, classification, scores_path, output):
    from .face_value import estimates

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"state": "analyzing", "updated": now()})
    table, table_audit = score_table(scores_path)
    records = record_codes(fathers_dir, sons_dir, classification)
    usable_codes = records.loc[records.status.eq("single_code"), "hisco"]
    scores = code_scores(usable_codes, table, "ccc_hisco").merge(
        code_scores(usable_codes, table, "hiscam_u2"), on="hisco", how="outer")
    cohort = pd.read_parquet(config["workspace"] / "derived" / f"baseline_cohort_{config['cohort']}.parquet")
    cohort = attach(cohort, records, pd.read_parquet(sons_dir / "sons.parquet"), scores)
    common = cohort.loc[common_rows(cohort)].copy()
    exact = common.loc[exact_rows(common)].copy()
    results = {
        "cohort": config["cohort"], "status": "occcanine_hisco_codes_unreviewed",
        "score_table": {"path": str(scores_path), **table_audit},
        "regression_pairs": {"baseline": int(cohort.weight2.notna().sum()), "common": int(common.weight2.notna().sum()),
                             "common_with_own_ccc_hisco_scores": int(exact.weight2.notna().sum())},
        "records": {k: int(v) for k, v in records.status.value_counts().items()},
        **describe(cohort, common), "estimates": [],
    }
    for row in standardized(estimates(cohort), cohort):  # The saved baseline residuals: Ward's full sample.
        results["estimates"].append({"variant": "ward_song_full_sample", **row})
    for sample_name, frame in (("common", common), ("own_score", exact)):
        for name, scale in (("ward_song", None), ("ccc_hisco", "ccc_hisco"), ("hiscam_u2", "hiscam_u2")):
            scored = scored_frame(frame, scale)
            rows = standardized(estimates(scored), scored)
            results["estimates"] += [{"variant": f"{name}_{sample_name}", **row} for row in rows]
    write_json(output / "results.json", results)
    table_out = pd.DataFrame(results["estimates"])
    table_out.to_csv(output / "estimates.csv", index=False)
    vocabulary = json.loads((classification / "vocabulary.json").read_text())
    top_codes(common, vocabulary, scores).to_csv(output / "top_codes.csv", index=False)
    write_json(output / "status.json", {"state": "complete", "updated": now()})
    print(table_out.to_string(), flush=True)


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
