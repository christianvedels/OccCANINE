"""Port of Ward's linked-person construction with recorded stage counts.

The vintage-specific assembly recipe is parsed from the supplied Stata source.
No Stata code is executed: only its literal Census years and ordered merge
steps are read. The final wide table retains occupation-excluded records.
"""

import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .io import CENSUS_COLUMNS, database, parquet_path, write_json
from .selection import CHILD_YEARS, ADULT_YEARS
from .semantics import ward_merge


def assembly_recipe(source):
    pattern = r'(?m)^\s*use "build/output/census/_[^"\n]*_s_(\d{4})(\d{4})\.dta", clear'
    result = []
    for match in re.finditer(pattern, source):
        child, adult = map(int, match.groups())
        tail = source[match.end():]
        end = re.search(r'save "build/output/census/intergen_to_(\d{4})_[^"\n]+", replace', tail)
        if end is None or int(end.group(1)) != adult:
            raise ValueError("Unrecognized Ward assembly block.")
        block = tail[:end.start()]
        children = [child] + [int(m.group(1)) for m in re.finditer(
            r'merge 1:1 histid_\d{4} using "build/output/census/_[^"\n]*_s_(\d{4})\d{4}\.dta"', block)]
        merges = [tuple(map(int, m.groups())) for m in re.finditer(
            r'merge m:1 histid_(\d{4}) using "build/output/census/_[^"\n]*_(\d{4})(\d{4})(?:\.dta)?", update', block)]
        father_match = re.search(r'foreach y in ([\d\s]+)\{', block)
        father_years = [int(y) for y in father_match.group(1).split()] if father_match else []
        check_match = re.search(r'foreach i in ([\d\s]+)\{', block)
        check_years = [int(y) for y in check_match.group(1).split()] if check_match else []
        result.append({"adult": adult, "children": children, "merges": merges,
                       "father_years": father_years, "check_years": check_years})
    if [r["adult"] for r in result] != [1940, 1930, 1920, 1910, 1900, 1880, 1870]:
        raise ValueError("Expected the seven assembly blocks in Ward's V1 package.")
    return result


def _sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def _census_sql(config, year, *, enrich=False):
    path = parquet_path(config, year)
    if not path.exists():
        raise FileNotFoundError(path)
    audit_path = path.with_suffix(".json")
    unique = audit_path.exists() and json.loads(audit_path.read_text()).get("duplicate_histids") == 0
    census = (f"(SELECT * FROM read_parquet({_sql_path(path)}))" if unique else
              (f"(SELECT * EXCLUDE(rn) FROM (SELECT *, row_number() OVER "
               f"(PARTITION BY histid ORDER BY source_row) rn FROM read_parquet({_sql_path(path)})) WHERE rn=1)"))
    if enrich and str(year) in config.get("raw_sources", {}):
        from .raw import lookup_path
        raw = lookup_path(config, year)
        if not raw.exists():
            raise FileNotFoundError(raw)
        raw_audit = raw.with_suffix(".json")
        raw_unique = raw_audit.exists() and json.loads(raw_audit.read_text()).get("duplicate_histids") == 0
        lookup = (f"(SELECT * FROM read_parquet({_sql_path(raw)}))" if raw_unique else
                  (f"(SELECT * FROM read_parquet({_sql_path(raw)}) QUALIFY "
                   "row_number() OVER(PARTITION BY histid ORDER BY source_row)=1)"))
        return (f"(SELECT c.* EXCLUDE(yrimmig), coalesce(c.yrimmig,r.yrimmig) AS yrimmig, "
                f"r.histid IS NOT NULL AS yrimmig_match FROM {census} c LEFT JOIN {lookup} r ON c.histid=r.histid)")
    return census


def _links_sql(config, i, j):
    path = config["workspace"] / "derived" / "links" / f"crosswalk_{i}_{j}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return (f"(SELECT * FROM read_parquet({_sql_path(path)}) QUALIFY "
            f"count(*) OVER(PARTITION BY histid_{i})=1 AND count(*) OVER(PARTITION BY histid_{j})=1)")


def _records_sql(alias, year, role):
    fields = [c for c in CENSUS_COLUMNS if c != "histid"]
    return ", ".join(f'{alias}.{c} AS "{c}{year}{role}"' for c in fields)


def _read_pair(config, i, j, *, inter):
    with database(config) as db:
        links, first, second = _links_sql(config, i, j), _census_sql(config, i), _census_sql(config, j)
        if inter:
            sql = (f'SELECT c.histid AS histid_son_{i}, c.age AS age_son{i}f, {i} AS prime, '
                   f'p.histid AS histid_{i}, a.histid AS histid_{j}, '
                   f'{_records_sql("p", i, "f")}, {_records_sql("a", j, "s")} '
                   f'FROM {links} l JOIN {first} c ON c.histid=l.histid_{i} '
                   f'JOIN {first} p ON p.serial=c.serial AND p.pernum=c.poploc '
                   f'JOIN {second} a ON a.histid=l.histid_{j} '
                   f'WHERE c.age BETWEEN 0 AND 14 AND abs(a.age-c.age-({j}-{i}))<=2')
        else:
            sql = (f'SELECT p.histid AS histid_{i}, a.histid AS histid_{j}, '
                   f'{_records_sql("p", i, "f")}, {_records_sql("a", j, "f")} '
                   f'FROM {links} l JOIN {first} p ON p.histid=l.histid_{i} '
                   f'JOIN {second} a ON a.histid=l.histid_{j} '
                   f'WHERE abs(a.age-p.age-({j}-{i}))<=2')
        frame = db.execute(sql).df()
    if frame.duplicated(f"histid_{j}").any():
        raise ValueError(f"Unexpected non-unique persons in {i}-{j}; inspect household identifiers.")
    for c in frame:
        if c.startswith("histid"):
            frame[c] = frame[c].astype("string[pyarrow]").fillna("")
    return frame.sort_values(f"histid_{i}" if not inter else f"histid_son_{i}", kind="stable")


def build_wide(config):
    root = config["workspace"] / "derived" / "construction"
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(config["archive"]) as archive:
        source = archive.read("build/code/build_census.do").decode("utf-8-sig")
    recipe = assembly_recipe(source)
    audit = {"recipe": recipe, "pairs": {}, "vintages": {}, "conflicting_updates": {},
             "sort_tie_policy": "stable source order; Stata sort ties require baseline validation"}

    def pair(i, j, inter=False):
        name = ("inter" if inter else "intra") + f"_{i}_{j}"
        path = root / (name + ".parquet")
        if path.exists():
            f = pd.read_parquet(path)
        else:
            f = _read_pair(config, i, j, inter=inter)
            f.to_parquet(path, index=False, compression="zstd")
        audit["pairs"][name] = len(f)
        return f

    vintages = []
    for block in recipe:
        adult = block["adult"]
        path = root / f"vintage_{adult}.parquet"
        if path.exists():
            f = pd.read_parquet(path)
        else:
            f = pair(block["children"][0], adult, True)
            for child in block["children"][1:]:
                f, _ = ward_merge(f, pair(child, adult, True), f"histid_{adult}", outer=True)
            f = f.rename(columns={f"histid_{adult}": f"histid_{adult}s"})
            for key, i, j in block["merges"]:
                f, conflicts = ward_merge(f, pair(i, j), f"histid_{key}", update=True)
                audit["conflicting_updates"][f"{adult}:{key}:{i}-{j}"] = conflicts
            f = f.rename(columns={f"histid_{y}": f"histid_{y}f" for y in block["father_years"]})
            for year in block["check_years"]:
                previous = year - 10
                gap = f[f"age{year}f"] - f[f"age{previous}f"]
                bpl_gap = f[f"bpl{year}f"] - f[f"bpl{previous}f"]
                keep = (gap.isna() | gap.between(5, 15)) & (bpl_gap.isna() | bpl_gap.eq(0))
                f = f.loc[keep].copy()
            f.to_parquet(path, index=False, compression="zstd")
        audit["vintages"][adult] = len(f)
        vintages.append((adult, f))
        print(json.dumps({"stage": "construction", "adult": adult, "rows": len(f)}), flush=True)
    f = pd.concat([v for _, v in sorted(vintages, key=lambda item: item[0])], ignore_index=True, sort=False)
    del vintages
    for c in f:
        if c.startswith("histid"):
            f[c] = f[c].astype("string[pyarrow]").fillna("")
    # Port the forward-only propagation in the original source. Adult person
    # identifiers themselves are deliberately not filled, matching Ward's code.
    propagation = {1850: [1870, 1880], 1860: [1880, 1900], 1880: [1900, 1910, 1920],
                   1900: [1920, 1930, 1940], 1910: [1930, 1940]}
    for child, adults in propagation.items():
        key = f"histid_son_{child}"
        for adult in adults:
            extra = [f"histid_{y}s" for y in adults] if child in (1880, 1900, 1910) else []
            sort = [key, *extra, f"serial{adult}s", f"pernum{adult}s"]
            f = f.sort_values(sort, kind="stable", na_position="last")
            columns = [f"{c}{adult}s" for c in CENSUS_COLUMNS if c != "histid"]
            valid = f[key].ne("")
            f.loc[valid, columns] = f.loc[valid].groupby(key, sort=False)[columns].ffill().to_numpy()
    dedup_sorts = {
        1850: ["histid_son_1850", "histid_son_1860", "histid_son_1870", "serial1870s", "pernum1870s", "serial1880s", "pernum1880s"],
        1860: ["histid_son_1860", "histid_son_1850", "histid_son_1870", "histid_son_1880", "serial1880s", "pernum1880s", "serial1900s", "pernum1900s"],
        1870: ["histid_son_1870", "histid_son_1860", "histid_son_1850", "histid_son_1880", "serial1900s", "pernum1900s", "serial1910s", "pernum1910s"],
        1880: ["histid_son_1880", "histid_son_1870", "histid_son_1860", "histid_son_1900", "serial1900s", "pernum1900s", "serial1910s", "pernum1910s", "serial1920s", "pernum1920s"],
        1900: ["histid_son_1900", "histid_son_1910", "histid_son_1920", "serial1920s", "pernum1920s", "serial1930s", "pernum1930s", "serial1940s", "pernum1940s"],
        1910: ["histid_son_1910", "histid_son_1920", "serial1930s", "pernum1930s", "serial1940s", "pernum1940s"],
        1920: ["histid_son_1920", "serial1940s", "pernum1940s"],
    }
    audit["deduplication"] = {}
    for child in CHILD_YEARS:
        key = f"histid_son_{child}"
        f = f.sort_values(dedup_sorts[child], kind="stable", na_position="last")
        group = f.groupby(key, sort=False)
        sizes = group[key].transform("size")
        ordinal = group.cumcount() + 1
        drop = ((ordinal == 2) & (sizes == 2)) | ((ordinal >= 2) & (sizes == 3))
        audit["deduplication"][child] = {"dropped": int(drop.sum()),
                                         "nonempty_groups_above_three": int(((sizes > 3) & f[key].ne("")).sum())}
        f = f.loc[~drop].copy()
    f = f.reset_index(drop=True)
    f.to_parquet(root / "wide_before_occupation_exclusion.parquet", index=False, compression="zstd")
    audit["wide_rows"] = len(f)
    write_json(config["workspace"] / "results" / "construction_audit.json", audit)
    return f
