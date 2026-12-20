"""Decomposing the gap between Ward's Song score and the HISCO scales, using only invented records."""

import numpy as np
import pandas as pd
import pytest

from Tools.ward import hisco_gap


def _lookups():
    crosswalk = pd.DataFrame({"occ1950": [100, 650], "microocc": [1, 2]})
    regions = pd.DataFrame({"statefip": [1, 2], "region": [31, 11]})
    table = pd.DataFrame({"microocc": [1, 1, 2, 2], "cohort": [1900.0, 1860.0, 1900.0, 1860.0], "race": 1,
                          "region": [3.0, 3.0, 3.0, 1.0], "rlit_song": [40.0, 45.0, 60.0, 65.0],
                          "rlit_song_adj": [38.0, 44.0, 61.0, 70.0]})
    return crosswalk, regions, table


def _cohort():
    # Pair 1's second father has no direct score; pair 2 has no second father.
    return pd.DataFrame({
        "slave_desc": 0,
        "occ1950_son1": [100.0, 650.0], "statefip_son1": 1.0, "race_son1": 1.0, "cohort_son1": 1900.0,
        "occ1950_pop1": [650.0, 100.0], "statefip_pop1": [2.0, 1.0], "race_pop1": 1.0, "cohort_pop1": 1860.0,
        "occ1950_pop2": [650.0, np.nan], "statefip_pop2": [1.0, np.nan], "race_pop2": [1.0, np.nan],
        "cohort_pop2": [1860.0, np.nan],
        "rlit_song_adj": [38.0, 61.0], "frlit_song_adj": [70.0, 44.0], "frlit_song_adj2": [99.0, np.nan],
        "direct_score_son1": True, "direct_score_pop1": True, "direct_score_pop2": False})


def test_both_song_scores_come_from_wards_table_and_reproduce_the_saved_one():
    out, check = hisco_gap.attach_ward_scores(_cohort(), *_lookups())
    assert out.ward_unadjusted_son1.tolist() == [40.0, 60.0]
    assert out.ward_unadjusted_pop1.tolist() == [65.0, 45.0]
    assert out.ward_adjusted_pop1.tolist() == [70.0, 44.0]
    assert out.ward_unadjusted_pop2.isna().all()
    assert check["son1"] == {"direct_records": 2, "max_abs_difference": 0.0} and check["pop2"]["direct_records"] == 0
    changed = _cohort()
    changed.loc[1, "rlit_song_adj"] = 61.5
    with pytest.raises(ValueError, match="differ from the saved"):
        hisco_gap.attach_ward_scores(changed, *_lookups())


def _scored():
    # Brothers in pairs 1 and 2 share their father f1; pair 3 has a Black son and father.
    frame = pd.DataFrame({
        "year_son1": 1940.0, "serial_son1": [1.0, 1.0, 2.0], "pernum_son1": [3.0, 4.0, 3.0],
        "hisco_son1": pd.array([61110, 61110, 99910], dtype="Int64"), "cohort_son1": 1900.0,
        "race_son1": [1.0, 1.0, 2.0], "region_son1": 3.0, "hisco_status_son1": "usable",
        "ward_adjusted_son1": [40.0, 50.0, 20.0], "ward_unadjusted_son1": [42.0, 52.0, 30.0],
        "year_pop1": 1900.0, "histid_pop1": ["f1", "f1", "f2"],
        "hisco_pop1": pd.array([61110, 61110, 61110], dtype="Int64"), "cohort_pop1": 1860.0,
        "race_pop1": [1.0, 1.0, 2.0], "region_pop1": 3.0, "hisco_status_pop1": "usable",
        "ward_adjusted_pop1": [44.0, 44.0, 30.0], "ward_unadjusted_pop1": 45.0,
        "year_pop2": np.nan, "histid_pop2": None, "hisco_pop2": pd.array([None] * 3, dtype="Int64"),
        "cohort_pop2": np.nan, "race_pop2": np.nan, "region_pop2": np.nan, "hisco_status_pop2": "absent",
        "ward_adjusted_pop2": np.nan, "ward_unadjusted_pop2": np.nan})
    return frame


def test_hisco_means_use_each_person_record_once():
    records = hisco_gap.person_records(_scored())
    assert len(records) == 5  # Three sons and two fathers.
    means = hisco_gap.hisco_means(records)
    out = hisco_gap.attach_hisco_means(_scored(), means)
    assert out.ward_unadjusted_by_hisco_son1.tolist() == [47.0, 47.0, 30.0]
    assert out.ward_unadjusted_by_hisco_records_son1.tolist() == [2.0, 2.0, 1.0]
    assert out.ward_unadjusted_by_hisco_pop1.tolist() == [45.0, 45.0, 45.0]
    assert out.ward_adjusted_by_hisco_son1.tolist() == [45.0, 45.0, 20.0]
    assert out.ward_adjusted_by_hisco_pop1.tolist() == [44.0, 44.0, 30.0]
    assert out.ward_adjusted_by_hisco_pop2.isna().all()
    inconsistent = _scored()
    inconsistent.loc[1, "ward_unadjusted_pop1"] = 46.0
    with pytest.raises(ValueError, match="different codes or scores"):
        hisco_gap.person_records(inconsistent)
    two_cohorts = _scored()  # Ward gives f1 another birth cohort in pair 2, and so another score.
    two_cohorts.loc[1, ["cohort_pop1", "ward_unadjusted_pop1"]] = [1870.0, 46.0]
    assert len(hisco_gap.person_records(two_cohorts)) == 6


def test_within_share():
    frame = pd.DataFrame({"v": [1.0, 3.0, 10.0, 12.0], "g": list("aabb"), "weight2": 1.0})
    assert hisco_gap.within_share(frame, "v", ["g"]) == pytest.approx(1 / 21.25)
