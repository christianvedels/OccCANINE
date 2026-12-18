"""Bounded-memory Census and replication-package readers.

Restricted source files are never copied to the repository. Derived Parquet
files, inventories and logs live in the configured private server workspace.
"""

import hashlib
import json
from pathlib import Path
import time
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


CENSUS_COLUMNS = ["histid", "serial", "pernum", "poploc", "age", "sex", "race",
                  "statefip", "urban", "bpl", "relate", "occ1950", "occscore", "yrimmig"]
REQUIRED_COLUMNS = set(CENSUS_COLUMNS) - {"yrimmig"}


def config_from(path):
    config = json.loads(Path(path).read_text())
    config["census"] = {int(k): Path(v) for k, v in config["census"].items()}
    for name in ("workspace", "archive"):
        config[name] = Path(config[name])
    return config


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    temporary.replace(path)


def database(config):
    db = duckdb.connect()
    db.execute(f"SET threads={int(config['threads'])}")
    db.execute("SET memory_limit=?", [config["memory_limit"]])
    temp = config["workspace"] / "derived" / "duckdb_tmp"
    temp.mkdir(parents=True, exist_ok=True)
    db.execute("SET temp_directory=?", [str(temp)])
    return db


def parquet_path(config, year):
    return config["workspace"] / "derived" / "census" / f"{year}.parquet"


def preflight(config):
    inventory = {"cohort": config["cohort"], "link_method": config["link_method"], "census": {}}
    for year, path in sorted(config["census"].items()):
        if not path.is_file():
            inventory["census"][year] = {"path": str(path), "exists": False}
            continue
        with pd.io.stata.StataReader(path, convert_categoricals=False) as reader:
            columns = list(reader.variable_labels())
            reference = config.get("reference_years", [1920, 1930, 1940])
            raw_source = config.get("raw_sources", {}).get(str(year))
            supplemental = False
            if raw_source and year in reference:
                from .raw import raw_layout
                raw_layout(raw_source)
                supplemental = Path(raw_source.get("data", raw_source.get("archive", ""))).is_file()
            needs_immigration = year in reference and year in (1900, 1910, 1920, 1930)
            required = REQUIRED_COLUMNS | ({"yrimmig"} if needs_immigration and not supplemental else set())
            missing = sorted(required - set(columns))
            inventory["census"][year] = {
                "path": str(path), "exists": True, "bytes": path.stat().st_size,
                "modified_ns": path.stat().st_mtime_ns,
                "rows": int(reader._nobs), "columns": columns, "missing_required": missing,
                "has_occupation_text": any("occstr" in c.lower() for c in columns),
                "immigration_year_supplement": raw_source if supplemental else None,
            }
    with ZipFile(config["archive"]) as archive:
        names = archive.namelist()
        inventory["archive"] = {
            "path": str(config["archive"]), "bytes": config["archive"].stat().st_size,
            "files": len([n for n in names if not n.endswith("/")]),
            "links": [n for n in names if n.startswith("build/input/CLP/") and n.endswith(".dta")],
            "supplies_estimation_file": any("mobility_trend" in n for n in names),
        }
    write_json(config["workspace"] / "results" / "preflight.json", inventory)
    invalid = [y for y, v in inventory["census"].items()
               if not v.get("exists") or v.get("missing_required")]
    if invalid:
        raise ValueError(f"Census inputs fail preflight for {invalid}; see results/preflight.json")
    return inventory


def _part_writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_suffix(".parquet.part")


def prepare_census(config, year, *, row_limit=None):
    """Read selected columns sequentially; retain Ward's male age<=65 sample.

    A limited import gets a distinct filename and can never satisfy the cache
    check for a complete census. Histid duplicates are reported, not silently
    discarded: Ward used duplicates drop, force and we need to inspect ties.
    """
    source = config["census"][year]
    target = parquet_path(config, year)
    if row_limit is not None:
        target = target.with_name(f"{year}.sample-{row_limit}.parquet")
    stamp = {"path": str(source), "bytes": source.stat().st_size,
             "modified_ns": source.stat().st_mtime_ns, "row_limit": row_limit,
             "columns": CENSUS_COLUMNS}
    audit_path = target.with_suffix(".json")
    if target.exists() and audit_path.exists():
        audit = json.loads(audit_path.read_text())
        if audit.get("source") != stamp:
            raise ValueError(f"Stale cache: {target}; preserve it and choose a fresh workspace.")
        return audit
    if target.exists():
        raise FileExistsError(f"Unverified cache exists: {target}")
    start = time.monotonic()
    part = _part_writer(target)
    if part.exists():
        raise FileExistsError(f"Incomplete prior import exists: {part}")
    writer = None
    rows_read = rows_kept = 0
    try:
        with pd.io.stata.StataReader(source, convert_categoricals=False) as reader:
            available = set(reader.variable_labels())
            missing = REQUIRED_COLUMNS - available
            if missing:
                raise ValueError(f"Missing columns in {source}: {sorted(missing)}")
            selected = [c for c in CENSUS_COLUMNS if c in available]
            while row_limit is None or rows_read < row_limit:
                size = int(config["chunk_size"])
                if row_limit is not None:
                    size = min(size, row_limit - rows_read)
                try:
                    chunk = reader.read(nrows=size, columns=selected, convert_categoricals=False)
                except StopIteration:
                    break
                if chunk.empty:
                    break
                chunk["source_row"] = np.arange(rows_read, rows_read + len(chunk), dtype="int64")
                rows_read += len(chunk)
                chunk = chunk.loc[(chunk.sex == 1) & (chunk.age <= 65)].copy()
                # Keep the physical source order for Ward's duplicate/tie rules.
                if "yrimmig" not in chunk:
                    chunk["yrimmig"] = float("nan")
                chunk["histid"] = chunk.histid.astype("string[pyarrow]").fillna("")
                for column in CENSUS_COLUMNS:
                    if column != "histid":
                        chunk[column] = chunk[column].astype("float64")
                chunk = chunk[CENSUS_COLUMNS + ["source_row"]]
                table = pa.Table.from_pandas(chunk, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(part, table.schema, compression="zstd")
                writer.write_table(table)
                rows_kept += len(chunk)
                print(json.dumps({"stage": "census", "year": year,
                                  "read": rows_read, "kept": rows_kept}), flush=True)
        if writer is None:
            raise ValueError(f"No source records read: {source}")
        writer.close()
        writer = None
        part.replace(target)
    finally:
        if writer is not None:
            writer.close()
    with database(config) as db:
        duplicates = db.execute("SELECT count(*)-count(DISTINCT histid) FROM read_parquet(?)",
                                [str(target)]).fetchone()[0]
        empty_ids = db.execute("SELECT count(*) FROM read_parquet(?) WHERE histid=''",
                              [str(target)]).fetchone()[0]
    audit = {"source": stamp, "path": str(target), "rows_read": rows_read,
             "rows_kept": rows_kept, "duplicate_histids": duplicates,
             "empty_histids": empty_ids, "seconds": time.monotonic() - start}
    write_json(audit_path, audit)
    return audit


def prepare_links(config):
    """Import the supplied vintage of CLP links, never replace it with new links."""
    root = config["workspace"] / "derived" / "links"
    root.mkdir(parents=True, exist_ok=True)
    reports = {}
    with ZipFile(config["archive"]) as archive:
        names = sorted(n for n in archive.namelist()
                       if n.startswith("build/input/CLP/") and n.endswith(".dta"))
        for name in names:
            target = root / (Path(name).stem + ".parquet")
            audit_path = target.with_suffix(".json")
            checksum = f"{archive.getinfo(name).CRC:08x}"
            if target.exists() and audit_path.exists():
                report = json.loads(audit_path.read_text())
                if report.get("crc32") != checksum or report.get("method") != config["link_method"]:
                    raise ValueError(f"Stale link cache: {target}")
                reports[Path(name).stem] = report
                continue
            if target.exists():
                raise FileExistsError(target)
            part = _part_writer(target)
            if part.exists():
                raise FileExistsError(part)
            writer = None
            source_rows = selected_rows = 0
            try:
                with archive.open(name) as source:
                    with pd.io.stata.StataReader(source, convert_categoricals=False) as reader:
                        columns = [c for c in reader.variable_labels() if c.startswith("histid_")]
                        if len(columns) != 2:
                            raise ValueError(f"Unexpected CLP identifier columns: {name}: {columns}")
                        while True:
                            try:
                                chunk = reader.read(nrows=config["chunk_size"],
                                                    columns=columns+[config["link_method"]],
                                                    convert_categoricals=False)
                            except StopIteration:
                                break
                            if chunk.empty:
                                break
                            source_rows += len(chunk)
                            chunk = chunk.loc[chunk[config["link_method"]] == 1, columns].copy()
                            for c in columns:
                                chunk[c] = chunk[c].astype("string[pyarrow]").fillna("")
                            table = pa.Table.from_pandas(chunk, preserve_index=False)
                            if writer is None:
                                writer = pq.ParquetWriter(part, table.schema, compression="zstd")
                            writer.write_table(table)
                            selected_rows += len(chunk)
                if writer is None:
                    raise ValueError(f"Empty CLP source: {name}")
                writer.close()
                writer = None
                part.replace(target)
            finally:
                if writer is not None:
                    writer.close()
            report = {"entry": name, "crc32": checksum, "method": config["link_method"],
                      "source_rows": source_rows, "selected_rows": selected_rows}
            write_json(audit_path, report)
            reports[Path(name).stem] = report
            print(json.dumps({"stage": "links", **report}), flush=True)
    return reports


def load_lookup(config, name):
    with ZipFile(config["archive"]) as archive:
        with archive.open(f"build/input/auxiliary/{name}.dta") as source:
            return pd.read_stata(source, convert_categoricals=False)


def source_fingerprint(config):
    with ZipFile(config["archive"]) as archive:
        return {name: hashlib.sha256(archive.read(name)).hexdigest()
                for name in archive.namelist()
                if name.startswith(("build/code/", "analysis/code/")) and name.endswith(".do")}
