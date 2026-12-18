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
    fathers = rf.father_observations(_cohort())
    assert fathers[["year", "histid", "occ1950"]].values.tolist() == [
        [1900, "f1", 100.0], [1900, "f2", 970.0], [1910, "f1-later", 100.0], [1910, "f3", 650.0]]
    inconsistent = _cohort()
    inconsistent.loc[2, "age_pop1"] = 31.0
    with pytest.raises(ValueError, match="one identifier"):
        rf.father_observations(inconsistent)


def test_raw_text_must_be_unique_and_match_age_and_sex():
    fathers = pd.DataFrame({"year": 1900, "histid": ["a", "b", "c", "d", "e"], "age": [30.0] * 5,
                            "occ1950": [100.0] * 5})
    raw = pd.DataFrame({"histid": ["a", "b", "c", "c", "d"], "occstr": ["farmer", "farmer", "x", "y", "  "],
                        "raw_age": [30, 31, 30, 30, 30], "raw_sex": [1, 1, 1, 1, 1],
                        "raw_occ1950": [100, 100, 100, 100, 100]})
    merged, audit = rf.verify(fathers, raw)
    assert merged.usable_text.tolist() == [True, False, False, False, False]
    assert audit == {"father_records": 5, "matched": 3, "duplicate_raw_ids": 1, "age_or_sex_mismatches": 1,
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
