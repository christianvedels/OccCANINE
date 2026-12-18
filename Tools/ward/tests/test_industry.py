"""Industry review round, using only invented records."""

import base64
import hashlib
import json
import re

import pandas as pd
import pytest
import yaml

from Tools.ward import industry, offline_review
from Tools.ward.recovery import PAIR_KEY
from Tools.ward.review_app import SCHEMA as FIRST_ROUND_SCHEMA, connect


def _raw_source(tmp_path):
    specs = [("RECTYPE", 1, 1, "H"), ("HISTID", 2, 8, "P"), ("AGE", 10, 3, "P"), ("SEX", 13, 1, "P"),
             ("IND1950", 14, 3, "P"), ("OCCSTR", 17, 12, "P"), ("INDSTR", 29, 12, "P")]
    layout = {"data_structure": "hier", "variables": [
        {"name": n, "start_column": start, "width": width, "record_type": role, "implied_decimals": 0}
        for n, start, width, role in specs]}
    (tmp_path / "layout.yml").write_text(yaml.safe_dump(layout))
    rows = [b"H",
            b"Pfather-10401246" + b"laborer".ljust(12) + b"Railroad".ljust(12),
            b"Pbystand10401246" + b"laborer".ljust(12) + b"Farm".ljust(12),
            b"Pfather-20511105" + b"laborer".ljust(12) + b"".ljust(12)]
    (tmp_path / "raw.dat").write_bytes(b"\n".join(rows) + b"\n")
    return {"raw_sources": {"1920": {"layout": str(tmp_path / "layout.yml"), "data": str(tmp_path / "raw.dat")}}}


def _classified(directory, source_rows=(1, 1, 3)):
    directory.mkdir()
    pd.DataFrame({
        "serial_son1": [1, 2, 3], "pernum_son1": [3, 3, 3], "serial_pop1": [1, 2, 3], "pernum_pop1": [1, 1, 1],
        "repair_year": [1920, 1920, 1920], "repair_histid": ["father-1", "father-1", "father-2"],
        "repair_age": [40.0, 40.0, 51.0], "occstr": ["laborer"] * 3, "source_row": list(source_rows),
        "text_id": [7, 7, 7],
    }).to_parquet(directory / "candidate_predictions.parquet")
    return directory


def test_harvest_reads_industry_and_verifies_the_classified_record(tmp_path):
    config = _raw_source(tmp_path)
    classification = _classified(tmp_path / "classification")
    output = tmp_path / "industry"
    output.mkdir()
    industry.harvest_year(config, classification, output, 1920)
    result = pd.read_parquet(output / "industry-1920.parquet").set_index("repair_histid")
    assert result.indstr.to_dict() == {"father-1": "Railroad", "father-2": ""}
    assert result.verified.all()
    audit = json.loads((output / "industry-1920.json").read_text())
    assert audit["requested_fathers"] == 2 and audit["verified_fathers"] == 2
    assert audit["fathers_with_nonempty_industry"] == 1


def test_harvest_rejects_a_father_found_on_a_different_row(tmp_path):
    config = _raw_source(tmp_path)
    classification = _classified(tmp_path / "classification", source_rows=(2, 2, 3))
    output = tmp_path / "industry"
    output.mkdir()
    with pytest.raises(ValueError, match="1 of 2 1920 fathers verified"):
        industry.harvest_year(config, classification, output, 1920)
    assert json.loads((output / "industry-1920.json").read_text())["row_or_text_mismatches"] == 1


def test_cases_split_each_text_by_industry_ignoring_case_and_spacing():
    first_round = {7: {"id": 4, "occupation": "laborer", "confidence": 0.5, "codes": '["970"]', "band": 2,
                       "population_n": 600, "sample_n": 200},
                   9: {"id": 1, "occupation": "clerk", "confidence": 0.9, "codes": '["340"]', "band": 4,
                       "population_n": 600, "sample_n": 200}}
    pairs = pd.DataFrame({
        "text_id": [7, 7, 7, 7, 9],
        "repair_year": [1910, 1920, 1920, 1910, 1910],
        "repair_histid": ["a", "b", "c", "d", "e"],
        "indstr": ["RAILROAD", "Railroad ", "railroad", "Farm", None],
    })
    cases = industry.build_cases(pairs, first_round)
    assert cases[["id", "text_id", "industry", "pair_count", "years", "round1_case_id"]].values.tolist() == [
        [1, 9, "", 1, "1910", 1],
        [2, 7, "RAILROAD", 3, "1910, 1920", 4],
        [3, 7, "Farm", 1, "1910", 4],
    ]


def _first_round(workspace):
    workspace.mkdir()
    with connect(workspace) as db:
        db.executescript(FIRST_ROUND_SCHEMA)
        db.executemany("INSERT INTO codebook VALUES (?,?)", [("970", "Laborers (n.e.c.)"), ("820", "Farm laborers")])
        db.executemany("INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?)", [
            (1, 7, "laborer", 0.5, '["970"]', 2, 600, 200, "1900, 1920", 4),
            (2, 8, "farmer's son", 0.7, '["820"]', 3, 600, 200, "1900", 2),
        ])
    return workspace


def _sealed(html):
    packet = json.loads(re.search(r'id="sealed">(.*?)</script>', html, re.S)[1])
    return packet, json.loads(base64.b64decode(packet["payload"]))


def test_industry_round_packages_context_and_exports_without_text(tmp_path):
    first = _first_round(tmp_path / "round1")
    classification = _classified(tmp_path / "classification")
    harvest = tmp_path / "harvest"
    harvest.mkdir()
    (harvest / "status.json").write_text(json.dumps({"state": "preparation_complete"}))
    pd.DataFrame({"repair_year": [1920, 1920], "repair_histid": ["father-1", "father-2"],
                  "indstr": ["Railroad", ""], "raw_ind1950": [246, 105], "encoding_fallback": [False, False],
                  "verified": [True, True]}).to_parquet(harvest / "industry-1920.parquet")
    pd.DataFrame(columns=["repair_year", "repair_histid", "indstr", "raw_ind1950", "encoding_fallback",
                          "verified"]).astype({"repair_year": "int64"}).to_parquet(harvest / "industry-1910.parquet")

    second = tmp_path / "round2"
    industry.prepare(first, classification, harvest, second)
    audit = json.loads((second / "sample_audit.json").read_text())
    assert audit["texts_with_1910_or_1920_fathers"] == 1 and audit["cases"] == 2

    output = tmp_path / "industry-review.html"
    assert offline_review.package(second, output) == 2
    packet, sample = _sealed(output.read_text(encoding="utf-8"))
    assert packet["package"] == "industry"
    assert [(c["occupation"], c["industry"], c["pairs"]) for c in sample["cases"]] == [
        ("laborer", "Railroad", 2), ("laborer", "", 1)]

    with connect(first) as db:
        first_rows = db.execute("SELECT * FROM cases ORDER BY id").fetchall()
    legacy = [[r["id"], r["text_id"], r["confidence"], r["codes"]] for r in first_rows]
    assert offline_review.sample_id(first_rows) == hashlib.sha256(
        json.dumps(legacy, separators=(",", ":")).encode()).hexdigest()
    assert sample["sample_id"] != offline_review.sample_id(first_rows)

    returned = tmp_path / "returned.json"
    returned.write_text(json.dumps({"schema": 1, "sample_id": sample["sample_id"], "reviewer": "Test reviewer",
                                    "decisions": [{"case_id": 1, "decision": "correct", "corrected_code": "970",
                                                   "note": "", "reviewed_at": "2026-12-04T10:00:00.000Z"}]}))
    exported = tmp_path / "decisions.csv"
    offline_review.export_decisions(second, returned, exported)
    table = pd.read_csv(exported)
    assert table.round1_case_id.tolist() == [1, 1]
    assert table.decision.tolist()[0] == "correct"
    assert "Railroad" not in exported.read_text() and "laborer" not in exported.read_text()


@pytest.mark.parametrize("code, valid", [("970", True), ("970,820", True), ("820,970", True),
                                         ("970,970", False), ("970,999", False), ("970, 820", False),
                                         ("", False), (["970"], False)])
def test_corrections_accept_several_distinct_codebook_codes(code, valid):
    assert offline_review.valid_correction(code, {"970", "820"}) is valid
