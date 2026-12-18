"""HISCO codes and HISCO status scores in Ward's cohort, using only invented records."""

import json

import numpy as np
import pandas as pd
import pytest

from Tools.ward import hisco


VOCABULARY = {61110, 83110, 99910, 62105}


@pytest.mark.parametrize("codes, expected", [
    (np.array(["61110"]), ("single_code", 61110)), (np.array(["61110", "83110"]), ("several_codes", None)),
    (np.array(["-1"]), ("non_occupational", None)), (np.array(["12345"]), ("no_prediction", None)),
    (np.array([], dtype=str), ("no_prediction", None)), (np.nan, ("no_prediction", None))])
def test_hisco_status(codes, expected):
    assert hisco.hisco_status(codes, VOCABULARY) == expected


def _table(tmp_path):
    path = tmp_path / "ccc.csv"
    pd.DataFrame({"Occupations Standard": ["FARMER", "SMALL FARMER", "COWMAN", "SMITH", "PRINTER", "COMPOSITOR", "X"],
                  "HISCO": ["61110", "61115", "62510", "83110", "92110", "92110", " "],
                  "HISCO-DESCRIPTION": "", "CCC-HISCO": [50.0, 40.0, 30.0, 20.0, 60.0, 62.0, 99.0],
                  "Hiscam_U2": [51.0, np.nan, 31.0, 21.0, 61.0, 61.0, 99.0]}
                 ).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_scores_fall_back_to_the_unit_minor_and_major_group(tmp_path):
    table, audit = hisco.score_table(_table(tmp_path))
    assert audit["codes"] == 5 and audit["codes_with_hiscam_u2"] == 4 and audit["codes_with_several_values"] == [92110]
    scores = hisco.code_scores(pd.array([61110, 61120, 62105, 95410, 1110, 92110, 61110], dtype="Int64"),
                               table, "ccc_hisco").set_index("hisco")
    assert scores.loc[61110].tolist() == [50.0, "code"]
    assert scores.loc[61120].tolist() == [45.0, "unit_group"]
    assert scores.loc[62105].tolist() == [30.0, "minor_group"]
    assert scores.loc[95410].tolist() == [61.0, "major_group"]
    assert scores.loc[92110].tolist() == [61.0, "code"]
    assert scores.loc[1110, "ccc_hisco_level"] == "none" and np.isnan(scores.loc[1110, "ccc_hisco"])
    u2 = hisco.code_scores([61115], table, "hiscam_u2").iloc[0].tolist()
    assert u2 == [61115, 51.0, "unit_group"]


def test_records_take_their_status_from_the_text_and_the_prediction(tmp_path):
    fathers, sons, classification = (tmp_path / name for name in ("fathers", "sons", "classification"))
    for path in (fathers, sons, classification):
        path.mkdir()
    pd.DataFrame({"year": 1900, "histid": ["f1", "f2", "f3"], "usable_text": [True, True, False]}
                 ).to_parquet(fathers / "texts-1900.parquet")
    pd.DataFrame({"year": 1940, "histid": ["s1"], "usable_text": [True]}).to_parquet(sons / "texts-1940.parquet")
    pd.DataFrame({"year": [1900, 1900, 1940], "histid": ["f1", "f2", "s1"],
                  "predicted_codes": [["61110"], ["-3"], ["99910"]], "sequence_confidence": [0.99, 0.8, 0.95]}
                 ).to_parquet(classification / "record_codes.parquet")
    (classification / "vocabulary.json").write_text(json.dumps({"61110": "Farmer", "99910": "Labourer", "-0003": "x"}))
    records = hisco.record_codes(fathers, sons, classification).sort_values("histid")
    assert records[["histid", "status"]].values.tolist() == [
        ["f1", "single_code"], ["f2", "non_occupational"], ["f3", "no_text"], ["s1", "single_code"]]


def test_sons_are_matched_by_serial_and_person_number(tmp_path):
    cohort = pd.DataFrame({
        "year_son1": [1940.0, 1930.0, 1940.0], "serial_son1": [10.0, 20.0, 30.0], "pernum_son1": [1.0, 2.0, 1.0],
        "occ1950_son1": [100.0, 820.0, 650.0],
        "year_pop1": 1900.0, "histid_pop1": pd.array(["f1", "f2", "f3"], dtype="string"), "occ1950_pop1": 100.0,
        "year_pop2": [1910.0, np.nan, 1910.0], "histid_pop2": pd.array(["g1", "", "g3"], dtype="string"),
        "occ1950_pop2": [100.0, np.nan, 100.0]})
    sons = pd.DataFrame({"year": [1940, 1930, 1940], "serial": [10, 20, 30], "pernum": [1, 2, 1],
                         "histid": ["s1", "s2", "s3"]})
    records = pd.DataFrame({
        "year": [1940, 1930, 1940, 1900, 1900, 1900, 1910, 1910], "histid": ["s1", "s2", "s3", "f1", "f2", "f3", "g1", "g3"],
        "status": ["single_code", "single_code", "single_code", "single_code", "single_code", "several_codes",
                   "single_code", "single_code"],
        "hisco": pd.array([99910, 61110, 83110, 61110, 61110, None, 61110, 95410], dtype="Int64"),
        "sequence_confidence": 0.9})
    scores = pd.DataFrame({"hisco": [61110, 99910, 83110, 95410], "ccc_hisco": [50.0, 22.0, 30.0, np.nan],
                           "ccc_hisco_level": ["code", "code", "code", "none"],
                           "hiscam_u2": [51.0, 47.0, 52.0, 40.0], "hiscam_u2_level": "code"})
    out = hisco.attach(cohort, records, sons, scores)
    assert out.hisco_son1.tolist() == [99910, 61110, 83110]
    assert out.ccc_hisco_son1.tolist() == [22.0, 50.0, 30.0]
    assert out.hisco_status_pop1.tolist() == ["usable", "usable", "several_codes"]
    assert out.hisco_status_pop2.tolist() == ["usable", "absent", "no_score"]
    assert hisco.common_rows(out).tolist() == [True, True, False]
    assert hisco.exact_rows(out).tolist() == [True, True, False]


def test_a_scale_replaces_wards_scores_before_the_age_adjustment():
    rng = np.random.default_rng(7)
    n = 400
    father = rng.normal(50, 10, n)
    frame = pd.DataFrame({
        "cohort_son1": 1900.0, "age_son1": rng.integers(36, 46, n).astype(float),
        "age_pop1": rng.integers(30, 60, n).astype(float), "weight1": rng.uniform(1, 2, n),
        "weight2": rng.uniform(1, 2, n), "serial_pop1": np.arange(n), "race_son1": np.tile([1, 2], n // 2),
        "rlit_song_adj": rng.normal(size=n), "frlit_song_adj": rng.normal(size=n), "frlit_song_adj2": rng.normal(size=n),
        "ccc_hisco_pop1": father, "ccc_hisco_pop2": father + rng.normal(0, 5, n),
        "ccc_hisco_son1": 0.6 * father + rng.normal(0, 8, n)})
    scored = hisco.scored_frame(frame, "ccc_hisco")
    assert scored.rlit_song_adj.equals(frame.ccc_hisco_son1) and scored.frlit_song_adj2.equals(frame.ccc_hisco_pop2)
    assert frame.rlit_song_adj.equals(hisco.scored_frame(frame).rlit_song_adj)
    from Tools.ward.face_value import estimates
    rows = hisco.standardized(estimates(scored), scored)
    iv = [row for row in rows if row["group"] == "pooled" and row["method"] == "IV"][0]
    assert 0.4 < iv["coefficient"] < 0.8
    ols = [row for row in rows if row["group"] == "pooled" and row["method"] == "OLS"][0]
    son, father, w = scored.rlit_song_adj_r, scored.frlit_song_adj_r, scored.weight2
    correlation = np.cov(son, father, aweights=w)[0, 1] / np.sqrt(np.cov(son, aweights=w) * np.cov(father, aweights=w))
    assert ols["standardized"] == pytest.approx(correlation, rel=1e-4)
