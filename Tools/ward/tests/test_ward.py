import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Tools.ward.checks import synthetic_rows
from Tools.ward.estimators import age_residuals, weighted_regression
from Tools.ward.selection import select_observations
from Tools.ward.semantics import birth_cohort, ward_merge
from Tools.ward.weights import fit_linkage_weights
from Tools.ward.construction import _read_pair
from Tools.ward.raw import prepare_raw, lookup_path
from Tools.ward.io import CENSUS_COLUMNS


def test_stata_halfway_birth_cohorts():
    np.testing.assert_array_equal(birth_cohort(1910, [15, 5, 14, 6]), [1900, 1910, 1900, 1900])


def test_merge_update_rejects_conflicting_observations():
    master = pd.DataFrame({"id": [1, 2, 3], "age": [np.nan, 30, 40]})
    using = pd.DataFrame({"id": [1, 2, 4], "age": [20, 31, 50]})
    result, conflicts = ward_merge(master, using, "id", update=True)
    assert conflicts == 1
    assert result.id.tolist() == [1, 3]
    assert result.age.tolist() == [20, 40]


def test_default_merge_keeps_master_missing_values():
    master = pd.DataFrame({"id": [1], "age": [np.nan]})
    using = pd.DataFrame({"id": [1, 2], "age": [20, 30]})
    result, conflicts = ward_merge(master, using, "id", outer=True)
    assert conflicts == 0
    assert np.isnan(result.loc[result.id == 1, "age"].iloc[0])
    assert result.loc[result.id == 2, "age"].iloc[0] == 30


def _wide(primary=100, later=611):
    row = {"prime": 1910, "age_son1900f": 0, "age_son1910f": 10}
    for year, age, occupation, role in [(1900, 35, 611, "f"), (1910, 45, primary, "f"),
                                        (1920, 55, later, "f"), (1920, 20, 611, "s"),
                                        (1930, 30, 611, "s"), (1940, 40, 611, "s")]:
        for name, value in {"age": age, "occ1950": occupation, "statefip": 36,
                            "race": 1, "serial": year, "pernum": 1, "urban": 1,
                            "bpl": 36, "relate": 1}.items():
            row[f"{name}{year}{role}"] = value
        row[f"histid_{year}{role}"] = f"synthetic-{year}-{role}"
    return pd.DataFrame([row])


def test_father_selection_prefers_later_observation_and_preserves_ids():
    selected = select_observations(_wide())
    assert len(selected) == 1
    assert selected.year_son1.iloc[0] == 1940
    assert selected.year_pop1.iloc[0] == 1910
    assert selected.year_pop2.iloc[0] == 1920
    assert selected.histid_pop2.iloc[0] == "synthetic-1920-f"


def test_unclassified_primary_is_retained_only_in_explicit_recovery_pass():
    wide = _wide(primary=979)
    assert select_observations(wide).empty
    recovered = select_observations(wide, allow_unclassified_paternal=True)
    assert len(recovered) == 1
    assert recovered.needs_paternal_recovery.iloc[0]
    assert recovered.occ1950_pop1.iloc[0] == 979


def test_unclassified_second_father_falls_back_to_earlier_year_in_baseline():
    selected = select_observations(_wide(later=979))
    assert selected.year_pop2.iloc[0] == 1900


def test_stata_numerical_oracle():
    expected = json.loads((Path(__file__).parent / "stata_expected.json").read_text())
    frame = pd.DataFrame(synthetic_rows())
    for method, instrument in [("OLS", None), ("IV", frame.z)]:
        result = weighted_regression(frame.y, frame.x, frame.w, frame.cluster, instrument)
        for name in ("coefficient", "standard_error", "ci_lower", "ci_upper"):
            assert getattr(result, name) == pytest.approx(expected[method][name], rel=1e-9, abs=1e-11)
    frame["cohort_son1"] = 1900
    residual = age_residuals(frame, "y", "w")
    np.testing.assert_allclose(residual, expected["age_residuals"], rtol=1e-9, atol=1e-8)


def test_weight_scaling_does_not_change_estimates_or_clustered_errors():
    frame = pd.DataFrame(synthetic_rows())
    for instrument in (None, frame.z):
        a = weighted_regression(frame.y, frame.x, frame.w, frame.cluster, instrument)
        b = weighted_regression(frame.y, frame.x, 10 * frame.w, frame.cluster, instrument)
        assert a.coefficient == pytest.approx(b.coefficient)
        assert a.standard_error == pytest.approx(b.standard_error)


def test_weights_reject_missing_immigration_year_before_estimation():
    linked = pd.DataFrame({"age": [40], "bpl": [36]})
    population = linked.copy()
    with pytest.raises(ValueError, match="YRIMMIG"):
        fit_linkage_weights(linked, population, pd.DataFrame(), 1930)


def test_grouped_probit_fit_returns_finite_weights_on_original_row_ids():
    rng = np.random.default_rng(2718)
    n = 4000
    population = pd.DataFrame({"age": rng.integers(25, 56, n),
                               "statefip": rng.choice([1, 6, 36], n),
                               "occ1950": rng.choice([100, 200, 500, 820], n),
                               "race": rng.choice([1, 2], n), "urban": rng.choice([1, 2], n),
                               "bpl": rng.choice([1, 6, 36, 400], n)})
    population["yrimmig"] = 1930 - population.age + 5
    linked = population.sample(n=500, random_state=25).copy()
    regions = pd.DataFrame({"statefip": [1, 6, 36], "region": [30, 40, 10]})
    weights, audit = fit_linkage_weights(linked, population, regions, 1930)
    assert weights.index.equals(linked.index)
    assert np.isfinite(weights).all() and weights.gt(0).all()
    assert weights.dtype == "float32"
    assert audit["converged"]
    assert audit["linked_rows"] == len(linked)


def test_link_construction_uses_household_father_and_removes_ambiguous_links(tmp_path):
    directory = tmp_path / "derived" / "census"
    directory.mkdir(parents=True)
    links = tmp_path / "derived" / "links"
    links.mkdir()
    def person(identifier, serial, pernum, age, father):
        row = dict.fromkeys(CENSUS_COLUMNS, 0.)
        row.update(histid=identifier, serial=float(serial), pernum=float(pernum), age=float(age),
                   poploc=float(father), sex=1., race=1., bpl=36., statefip=36., occ1950=611.)
        return row
    first = pd.DataFrame([person("father", 10, 1, 40, 0), person("child", 10, 2, 10, 1)])
    second = pd.DataFrame([person("adult", 20, 1, 30, 0), person("ambiguous-a", 30, 1, 30, 0),
                           person("ambiguous-b", 40, 1, 30, 0)])
    for year, frame in [(1850, first), (1870, second)]:
        frame["source_row"] = np.arange(len(frame))
        frame.to_parquet(directory / f"{year}.parquet", index=False)
    pd.DataFrame({"histid_1850": ["child", "unknown", "unknown"],
                  "histid_1870": ["adult", "ambiguous-a", "ambiguous-b"]}).to_parquet(
                      links / "crosswalk_1850_1870.parquet", index=False)
    config = {"workspace": tmp_path, "threads": 1, "memory_limit": "128MB"}
    result = _read_pair(config, 1850, 1870, inter=True)
    assert len(result) == 1
    assert result.histid_1850.iloc[0] == "father"
    assert result.histid_son_1850.iloc[0] == "child"
    assert result.age1850f.iloc[0] == 40
    assert result.age1870s.iloc[0] == 30


def test_hierarchical_raw_reader_uses_dictionary_and_separates_pilots(tmp_path):
    import yaml
    specs = [("RECTYPE", 1, 1, "H"), ("HISTID", 2, 8, "P"), ("YRIMMIG", 10, 4, "P"),
             ("AGE", 14, 3, "P"), ("SEX", 17, 1, "P"), ("OCC1950", 18, 3, "P"),
             ("OCCSTR", 21, 12, "P")]
    layout = {"data_structure": "hier", "variables": [
        {"name": n, "start_column": start, "width": width, "record_type": role, "implied_decimals": 0}
        for n, start, width, role in specs]}
    metadata = tmp_path / "layout.yml"
    metadata.write_text(yaml.safe_dump(layout))
    data = tmp_path / "raw.dat"
    data.write_bytes(b"H\n" + b"Pperson-119000401611" + b"blacksmith".ljust(12) + b"\n"
                     + b"Pperson-200000351979" + b"caf\xe9".ljust(12) + b"\n")
    config = {"workspace": tmp_path, "threads": 1, "memory_limit": "128MB", "chunk_size": 2,
              "raw_sources": {"1920": {"layout": str(metadata), "data": str(data)}}}
    pilot = prepare_raw(config, 1920, row_limit=1)
    assert not pilot["complete"]
    assert not lookup_path(config, 1920).exists()
    audit = prepare_raw(config, 1920)
    assert audit["complete"]
    assert audit["counts"]["person_rows"] == 2
    assert audit["counts"]["household_rows"] == 1
    assert audit["counts"]["non_utf8_occupation_text"] == 1
    frame = pd.read_parquet(lookup_path(config, 1920))
    assert frame.yrimmig.tolist() == [1900, 0]
    assert frame.occstr.tolist() == ["blacksmith", "caf\u00e9"]


def test_preparation_failure_prevents_baseline_execution(tmp_path):
    import sys
    from Tools.ward.jobs import execute_queue
    status = tmp_path / "status.json"
    marker = tmp_path / "baseline-started"
    command = [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"]
    with pytest.raises(RuntimeError, match="baseline was not run"):
        execute_queue([("bad-input", [sys.executable, "-c", "raise SystemExit(2)"])],
                      tmp_path / "logs", status, final=("baseline", command))
    assert not marker.exists()
    assert json.loads(status.read_text())["state"] == "preparation_failed"


def test_preparation_success_records_completion(tmp_path):
    import sys
    from Tools.ward.jobs import execute_queue
    status_path = tmp_path / "status.json"
    status = execute_queue([("input-a", [sys.executable, "-c", "print('synthetic input ready')"])],
                           tmp_path / "logs", status_path)
    assert status["state"] == "preparation_complete"
    assert status["completed"][0]["return_code"] == 0
