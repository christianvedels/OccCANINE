"""Face-value exercise, using only invented records."""

import numpy as np
import pandas as pd
import pytest

from Tools.ward import face_value
from Tools.ward.weights import fit_linkage_weights


def _population(n=4000, seed=2718):
    rng = np.random.default_rng(seed)
    population = pd.DataFrame({"age": rng.integers(25, 56, n), "statefip": rng.choice([1, 6, 36], n),
                               "occ1950": rng.choice([100, 200, 500, 820], n), "race": rng.choice([1, 2], n),
                               "urban": rng.choice([1, 2], n), "bpl": rng.choice([1, 6, 36, 400], n),
                               "relate": 1})
    population["yrimmig"] = 1930 - population.age + 5
    population["histid"] = [f"person-{i}" for i in range(n)]
    population["source_row"] = np.arange(n)
    return population


REGIONS = pd.DataFrame({"statefip": [1, 6, 36], "region": [30, 40, 10]})


@pytest.mark.parametrize("year", [1930, 1940])
def test_saved_reference_reproduces_the_original_weights(tmp_path, year):
    population = _population()
    linked = population.sample(n=500, random_state=25)
    original, _ = fit_linkage_weights(linked, population, REGIONS, year, reference_output=tmp_path / "ref.parquet")
    saved = pd.read_parquet(tmp_path / "ref.parquet")
    reference = population.merge(saved, on=["histid", "source_row"])
    if year == 1940:
        assert len(reference) < len(population)  # The draw dropped foreign-born people.
    refit, audit = fit_linkage_weights(linked, reference.drop(columns="yrimmig"), REGIONS, year,
                                       fixed_reference=True)
    pd.testing.assert_series_equal(refit, original)
    assert audit["reference_rows"] == len(saved)


def test_saved_reference_must_cover_the_linked_age_range():
    population = _population()
    linked = population.sample(n=500, random_state=25)
    with pytest.raises(ValueError, match="age range"):
        fit_linkage_weights(linked, population.loc[population.age.ge(30)], REGIONS, 1930, fixed_reference=True)


def _record(serial, **values):
    row = {"serial_son1": serial, "pernum_son1": 3, "serial_pop1": serial, "pernum_pop1": 1,
           "year_son1": 1940, "age_son1": 40, "race_son1": 1, "occ1950_son1": 500, "cohort_son1": 1900,
           "year_pop1": 1900, "age_pop1": 35, "occ1950_pop1": 100, "rlit_song_adj": 0.5,
           "frlit_song_adj": 0.4, "occ1950_pop2": np.nan, "frlit_song_adj2": np.nan, "numlinks": 1,
           "direct_score_pop1": True, "direct_score_pop2": False, "slave_desc": 0}
    return {**row, **values}


def _inputs():
    selected = pd.DataFrame([_record(1), _record(2), _record(3, occ1950_pop2=100, frlit_song_adj2=0.4, numlinks=2)])
    common = {"occstr": "invented", "predicted_codes": [["650"]], "repair_year": 1910}
    predictions = pd.DataFrame([
        # A second father for pair 1, which had none.
        _record(1, occ1950_pop2=979, numlinks=2, repair_role="pop2", proposed_occ1950=650,
                score_if_pop1_repaired=np.nan, score_if_pop2_repaired=0.3, single_code_with_score=True,
                sequence_confidence=0.95, **common),
        # A new pair whose first father was 979.
        _record(4, occ1950_pop1=979, frlit_song_adj=np.nan, occ1950_pop2=100, frlit_song_adj2=0.4, numlinks=2,
                repair_role="pop1", proposed_occ1950=650, score_if_pop1_repaired=0.3,
                score_if_pop2_repaired=np.nan, single_code_with_score=True, sequence_confidence=0.6, **common),
        # Several codes: left out.
        _record(5, occ1950_pop1=979, frlit_song_adj=np.nan, repair_role="pop1", proposed_occ1950=pd.NA,
                score_if_pop1_repaired=np.nan, score_if_pop2_repaired=np.nan, single_code_with_score=False,
                sequence_confidence=0.9, **{**common, "predicted_codes": [["100", "650"]]}),
    ])
    predictions["proposed_occ1950"] = predictions.proposed_occ1950.astype("Int64")
    return selected, predictions


def test_added_pairs_take_the_model_code_and_replace_records_without_a_second_father():
    selected, predictions = _inputs()
    pairs = face_value.recovered_pairs(predictions, selected.columns)
    assert "occstr" not in pairs and "predicted_codes" not in pairs
    assert pairs[["occ1950_pop1", "occ1950_pop2", "frlit_song_adj", "frlit_song_adj2"]].values.tolist() == [
        [100, 650, 0.4, 0.3], [650, 100, 0.3, 0.4]]
    combined = face_value.combine(selected, pairs)
    rows = {name: combined.loc[face_value.variant_rows(combined, threshold)]
            for name, threshold in face_value.VARIANTS.items()}
    assert rows["baseline"].serial_son1.tolist() == [1, 2, 3]
    assert rows["face_value"].serial_son1.tolist() == [2, 3, 1, 4]
    assert rows["face_value"].loc[rows["face_value"].serial_son1.eq(1), "occ1950_pop2"].tolist() == [650]
    assert rows["face_value_conf90"].serial_son1.tolist() == [2, 3, 1]


def test_a_second_father_may_not_change_the_existing_record():
    selected, predictions = _inputs()
    predictions.loc[0, "age_son1"] = 41
    with pytest.raises(ValueError, match="age_son1"):
        face_value.combine(selected, face_value.recovered_pairs(predictions, selected.columns))


def test_estimates_cover_each_race_and_the_added_pairs():
    rng = np.random.default_rng(5)
    n = 400
    father = rng.normal(size=n)
    cohort = pd.DataFrame({"frlit_song_adj_r": father, "frlit_song_adj2_r": father + rng.normal(size=n),
                           "rlit_song_adj_r": 0.5 * father + rng.normal(size=n), "weight2": rng.uniform(1, 2, n),
                           "serial_pop1": np.arange(n), "race_son1": np.tile([1, 2], n // 2),
                           "recovered": np.arange(n) < 100})
    rows = face_value.estimates(cohort) + face_value.estimates(cohort, "added")
    assert [(r["subset"], r["group"], r["method"]) for r in rows][:2] == [("all", "pooled", "OLS"), ("all", "pooled", "IV")]
    assert {r["observations"] for r in rows if r["subset"] == "added" and r["group"] == "pooled"} == {100}
    assert all("coefficient" in r for r in rows)
