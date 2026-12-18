"""Read narrow raw-data lookups without expanding the full restricted archive."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .io import database, write_json


def lookup_path(config, year):
    return config["workspace"] / "derived" / "raw" / f"{year}.parquet"


def raw_layout(source):
    metadata = yaml.safe_load(Path(source["layout"]).read_text())
    return person_layout(metadata, ("histid", "yrimmig", "age", "sex", "occ1950", "occstr"))


def person_layout(metadata, wanted):
    variables = {v["name"].lower(): v for v in metadata["variables"]}
    absent = set(wanted) - set(variables)
    if absent:
        raise ValueError(f"Raw layout lacks {sorted(absent)}")
    if metadata["data_structure"] != "hier" or variables["rectype"]["start_column"] != 1:
        raise ValueError("Unsupported IPUMS raw record structure.")
    if any(variables[c]["record_type"] != "P" for c in wanted):
        raise ValueError("Expected person-level raw fields.")
    return {c: variables[c] for c in wanted}


def _block_lines(blocks):
    tail = b""
    for block in blocks:
        pieces = (tail + block).split(b"\n")
        tail = pieces.pop()
        yield from pieces
    if tail:
        yield tail


@contextmanager
def encrypted_archive(path, year):
    import libarchive

    credentials = Path.home() / ".config" / "occcan-ward" / "archive-passwords.json"
    if credentials.stat().st_mode & 0o077:
        raise PermissionError("Archive credential file must have mode 600.")
    passwords = json.loads(credentials.read_text())
    key = "1940" if year == 1940 else "general"
    with libarchive.file_reader(str(path), passphrase=passwords[key], block_size=16 * 1024 * 1024) as archive:
        yield archive


@contextmanager
def raw_lines(source, year):
    if "data" in source:
        with Path(source["data"]).open("rb", buffering=16 * 1024 * 1024) as stream:
            yield stream
    else:
        with encrypted_archive(source["archive"], year) as archive:
            for entry in archive:
                if entry.pathname.endswith(".dat"):
                    yield _block_lines(entry.get_blocks())
                    return
        raise ValueError("No raw .dat entry found in the restricted archive.")


def _field(line, spec):
    start = spec["start_column"] - 1
    end = start + spec["width"]
    if len(line) < end:
        raise ValueError("Raw person record is shorter than its data dictionary.")
    return line[start:end].strip()


def _number(value, spec):
    if value in (b"", b"."):
        return None
    return int(value) / (10 ** spec.get("implied_decimals", 0))


def prepare_raw(config, year, *, row_limit=None):
    source = config["raw_sources"][str(year)]
    layout = raw_layout(source)
    path = lookup_path(config, year)
    if row_limit is not None:
        path = path.with_name(f"{year}.sample-{row_limit}.parquet")
    stamp = {"layout_sha256": hashlib.sha256(Path(source["layout"]).read_bytes()).hexdigest()}
    for name in ("data", "archive"):
        if name in source:
            p = Path(source[name])
            stamp[name] = {"path": str(p), "bytes": p.stat().st_size, "modified_ns": p.stat().st_mtime_ns}
    audit_path = path.with_suffix(".json")
    if path.exists() and audit_path.exists():
        audit = json.loads(audit_path.read_text())
        if audit["source"] != stamp or audit["row_limit"] != row_limit:
            raise ValueError(f"Stale raw lookup: {path}")
        return audit
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".parquet.part")
    if part.exists():
        raise FileExistsError(f"Prior incomplete raw extraction: {part}")
    schema = pa.schema([("histid", pa.string()), ("yrimmig", pa.float64()),
                        ("raw_age", pa.float64()), ("raw_sex", pa.float64()),
                        ("raw_occ1950", pa.float64()), ("occstr", pa.string()),
                        ("source_row", pa.int64())])
    buffers = {name: [] for name in schema.names}
    counts = {"person_rows": 0, "household_rows": 0, "nonempty_occupation_text": 0,
              "non_utf8_occupation_text": 0, "missing_histids": 0}
    start = time.monotonic()
    with pq.ParquetWriter(part, schema, compression="zstd") as writer:
        with raw_lines(source, year) as lines:
            for ordinal, line in enumerate(lines):
                if line.startswith(b"H"):
                    counts["household_rows"] += 1
                    continue
                if not line.strip():
                    continue
                if not line.startswith(b"P"):
                    raise ValueError(f"Unexpected record type at raw row {ordinal}; no content logged.")
                identifier = _field(line, layout["histid"]).decode("ascii")
                occupation = _field(line, layout["occstr"])
                try:
                    text = occupation.decode("utf-8")
                except UnicodeDecodeError:
                    counts["non_utf8_occupation_text"] += 1
                    text = occupation.decode("latin-1")
                buffers["histid"].append(identifier)
                buffers["occstr"].append(text)
                for raw, target in [("yrimmig", "yrimmig"), ("age", "raw_age"), ("sex", "raw_sex"), ("occ1950", "raw_occ1950")]:
                    buffers[target].append(_number(_field(line, layout[raw]), layout[raw]))
                buffers["source_row"].append(ordinal)
                counts["person_rows"] += 1
                counts["nonempty_occupation_text"] += bool(text)
                counts["missing_histids"] += not bool(identifier)
                if len(buffers["histid"]) >= config["chunk_size"]:
                    writer.write_table(pa.Table.from_pydict(buffers, schema=schema))
                    buffers = {name: [] for name in schema.names}
                    print(json.dumps({"stage": "raw_lookup", "year": year, **counts}), flush=True)
                if row_limit is not None and counts["person_rows"] >= row_limit:
                    break
        if buffers["histid"]:
            writer.write_table(pa.Table.from_pydict(buffers, schema=schema))
    part.replace(path)
    with database(config) as db:
        duplicate_ids = db.execute("SELECT count(*)-count(DISTINCT histid) FROM read_parquet(?)",
                                   [str(path)]).fetchone()[0]
    audit = {"source": stamp, "row_limit": row_limit, "complete": row_limit is None,
             "counts": counts, "duplicate_histids": duplicate_ids,
             "seconds": time.monotonic() - start, "encoding": "UTF-8, Latin-1 fallback counted"}
    write_json(audit_path, audit)
    return audit
