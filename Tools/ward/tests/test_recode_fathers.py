"""Recoding every father with OccCANINE, using only invented records."""

import json

import numpy as np
import pandas as pd
import pytest

from Tools.ward import recode_fathers as rf


def _cohort():
    # Pair 3 shares its first father with pair 1; pair 2 has no second father.
    return pd.DataFrame({
        "year_pop1": [1900.0, 1900.0, 1900.0], "histid_pop1": ["f1", "f2", "f1"], "age_pop1": [30.0, 41.0, 30.0],
        "occ1950_pop1": [100.0, 970.0, 100.0],
        "year_pop2": [1910.0, np.nan, 1910.0], "histid_pop2": ["f1-later", "", "f3"], "age_pop2": [40.0, np.nan, 52.0],
        "occ1950_pop2": [100.0, np.nan, 650.0],
    })


def test_father_records_are_listed_once_per_census_year():
    fathers = rf.observations(_cohort())
    assert fathers[["year", "histid", "occ1950"]].values.tolist() == [
        [1900, "f1", 100.0], [1900, "f2", 970.0], [1910, "f1-later", 100.0], [1910, "f3", 650.0]]
    inconsistent = _cohort()
    inconsistent.loc[2, "age_pop1"] = 31.0
    with pytest.raises(ValueError, match="one identifier"):
        rf.observations(inconsistent)


def test_son_records_use_the_son_role():
    cohort = _cohort().assign(year_son1=[1940.0, 1930.0, 1940.0], histid_son1=["s1", "s2", "s1"],
                              age_son1=[40.0, 33.0, 40.0], occ1950_son1=[100.0, 650.0, 100.0])
    sons = rf.observations(cohort, rf.RECORD_GROUPS["sons"])
    assert sons[["year", "histid", "occ1950"]].values.tolist() == [[1930, "s2", 650.0], [1940, "s1", 100.0]]


def test_missing_son_histids_come_from_a_unique_consistent_census_match(tmp_path):
    census = tmp_path / "workspace" / "derived" / "census"
    census.mkdir(parents=True)
    pd.DataFrame({"histid": ["s1", "s2", "s3", "s4", "s5a", "s5b"], "serial": [1, 2, 3, 4, 5, 5], "pernum": [1, 1, 1, 1, 2, 2],
                  "age": [40, 38, 50, 41, 39, 39], "occ1950": [100, 650, 100, 810, 100, 100]}
                 ).to_parquet(census / "1940.parquet")
    cohort = pd.DataFrame({  # Known ID; filled; wrong age; not in the census; ambiguous serial and person number.
        "year_son1": 1940.0, "histid_son1": pd.array(["s1", "", "", "", ""], dtype="string"),
        "serial_son1": [1.0, 2.0, 3.0, 9.0, 5.0], "pernum_son1": [1.0, 1.0, 1.0, 1.0, 2.0],
        "age_son1": [40.0, 38.0, 49.0, 41.0, 39.0], "occ1950_son1": [100.0, 650.0, 100.0, 810.0, 100.0]})
    config = {"workspace": tmp_path / "workspace", "threads": 1, "memory_limit": "1GB"}
    sons, audit = rf.son_records(config, pd.concat([cohort, cohort.iloc[[1]]], ignore_index=True))
    assert sons[["histid", "id_source"]].values.tolist() == [["s1", "cohort"], ["s2", "census_serial_pernum"]]
    assert audit == {1940: {"son_records": 5, "histid_in_cohort": 1, "census_lookup_returns_cohort_histid": 1.0,
                            "filled_from_census": 1, "unresolved": 3}}


def test_raw_text_must_be_unique_and_match_age_and_sex():
    fathers = pd.DataFrame({"year": 1900, "histid": ["a", "b", "c", "d", "e"], "age": [30.0] * 5,
                            "occ1950": [100.0] * 5})
    raw = pd.DataFrame({"histid": ["a", "b", "c", "c", "d"], "occstr": ["farmer", "farmer", "x", "y", "  "],
                        "raw_age": [30, 31, 30, 30, 30], "raw_sex": [1, 1, 1, 1, 1],
                        "raw_occ1950": [100, 100, 100, 100, 100]})
    merged, audit = rf.verify(fathers, raw)
    assert merged.usable_text.tolist() == [True, False, False, False, False]
    assert audit == {"records": 5, "matched": 3, "duplicate_raw_ids": 1, "age_or_sex_mismatches": 1,
                     "empty_text": 1, "usable_text": 1, "raw_code_equals_extract_code": 1.0}


def test_lookup_years_read_the_prepared_raw_file(tmp_path):
    raw = tmp_path / "workspace" / "derived" / "raw"
    raw.mkdir(parents=True)
    pd.DataFrame({"histid": ["a", "z"], "yrimmig": [0, 0], "raw_age": [50, 20], "raw_sex": [1, 1],
                  "raw_occ1950": [650, 100], "occstr": ["coal miner", "farmer"], "source_row": [1, 2]}
                 ).to_parquet(raw / "1920.parquet")
    (raw / "1920.json").write_text(json.dumps({"counts": {"non_utf8_occupation_text": 0}}))
    output = tmp_path / "harvest"
    output.mkdir()
    pd.DataFrame({"year": [1920], "histid": ["a"], "age": [50.0], "occ1950": [650.0]}).to_parquet(
        output / "fathers.parquet")
    config = {"workspace": tmp_path / "workspace", "threads": 1, "memory_limit": "1GB"}
    rf.harvest_year(config, output, 1920)
    texts = pd.read_parquet(output / "texts-1920.parquet")
    assert texts[["histid", "occstr", "usable_text"]].values.tolist() == [["a", "coal miner", True]]
    assert json.loads((output / "texts-1920.json").read_text())["usable_text"] == 1


def test_scan_years_read_the_archive_scan(tmp_path, monkeypatch):
    from Tools.ward import recovery
    monkeypatch.setattr(recovery, "archive_layout", lambda path, year: ({}, "layout-hash"))
    monkeypatch.setattr(recovery, "scan_texts", lambda path, year, layout, wanted: (
        [("s1", "farmer", 40, 1, 100, 7, False), ("zz", "clerk", 30, 1, 320, 8, False)], 99))
    output = tmp_path / "harvest"
    output.mkdir()
    pd.DataFrame({"year": [1940], "histid": ["s1"], "age": [40.0], "occ1950": [100.0]}).to_parquet(
        output / "sons.parquet")
    config = {"recovery_archives": {}, "text_archives": {"1940": str(tmp_path / "1940.zip")}}
    rf.harvest_year(config, output, 1940, "sons")
    texts = pd.read_parquet(output / "texts-1940.parquet")
    assert texts[["histid", "occstr", "usable_text"]].values.tolist() == [["s1", "farmer", True]]
    audit = json.loads((output / "texts-1940.json").read_text())
    assert audit["person_rows_scanned"] == 99 and audit["records"] == 1 and audit["usable_text"] == 1


@pytest.mark.parametrize("codes, expected", [
    (np.array(["100"]), ("single_code", 100)), (np.array(["100", "650"]), ("several_codes", None)),
    (np.array(["999"]), ("non_occupational", None)), (np.array([], dtype=str), ("no_prediction", None)),
    (np.nan, ("no_prediction", None))])
def test_code_status(codes, expected):
    assert rf.code_status(codes) == expected


def _lookups():
    crosswalk = pd.DataFrame({"occ1950": [100, 650, 970], "microocc": [1, 2, 3]})
    regions = pd.DataFrame({"statefip": [1], "region": [30]})
    scores = pd.DataFrame({"cohort": 1870.0, "race": 1, "region": 3.0, "microocc": [1, 2], "rlit_song_adj": [40.0, 60.0]})
    return crosswalk, regions, scores


def test_model_codes_are_scored_and_define_the_common_pairs():
    cohort = _cohort()
    for role in ("son1", "pop1", "pop2"):
        cohort[f"statefip_{role}"], cohort[f"race_{role}"], cohort[f"cohort_{role}"] = 1, 1, 1870.0
    cohort["occ1950_son1"], cohort["slave_desc"] = 100.0, 0
    fathers = pd.DataFrame({"year": [1900, 1900, 1910, 1910], "histid": ["f1", "f2", "f1-later", "f3"],
                            "model_code": pd.array([100, 970, 650, None], dtype="Int64"),
                            "sequence_confidence": [0.99, 0.6, 0.8, np.nan],
                            "status": ["single_code", "single_code", "single_code", "several_codes"]})
    scored = rf.model_scores(rf.attach_model_codes(cohort, fathers), _lookups())
    assert scored.model_status_pop1.tolist() == ["usable", "no_direct_score", "usable"]
    assert scored.model_status_pop2.tolist() == ["usable", "absent", "several_codes"]
    assert scored.model_frlit_song_adj2.tolist()[0] == 60.0
    assert rf.common_rows(scored).tolist() == [True, False, False]


def test_agreement_counts_exact_and_major_group_matches():
    fathers = pd.DataFrame({"year": [1900, 1900, 1910, 1910], "occ1950": [100.0, 650.0, 970.0, 100.0],
                            "model_code": pd.array([100, 680, 970, None], dtype="Int64"),
                            "sequence_confidence": [0.95, 0.4, 0.7, np.nan],
                            "status": ["single_code", "single_code", "single_code", "no_text"]})
    result = rf.agreement(fathers)
    assert result["all"] == {"father_records": 3, "exact": 2 / 3, "major_group": 1.0}
    assert result["status"] == {"single_code": 3, "no_text": 1}
    assert result["largest_disagreements"] == [{"ipums": 650, "occcanine": 680, "father_records": 1}]
    assert set(result["by_confidence"]) == {"below 0.5", "0.5 to 0.9", "0.9 or above"}
