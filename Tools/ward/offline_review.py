"""Package the Ward review queue as a standalone HTML file."""

import argparse
import base64
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import secrets

from .review_app import ACTIONS, CSS, connect


AAD = b"ward-offline-review-v1"
TEMPLATE = Path(__file__).with_name("offline_review.html")


def has_industry(rows):
    return bool(rows) and "industry" in rows[0].keys()


def sample_id(rows):
    # Industry rounds bind each decision to its industry; first-round IDs are unchanged.
    extra = (lambda r: [r["industry"]]) if has_industry(rows) else (lambda r: [])
    identity = [[r["id"], r["text_id"], r["confidence"], r["codes"], *extra(r)] for r in rows]
    return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()


def package(workspace, output, access_code=None):
    with connect(workspace) as db:
        rows = db.execute("SELECT * FROM cases ORDER BY id").fetchall()
        labels = dict(db.execute("SELECT code,label FROM codebook").fetchall())
    if not rows:
        raise ValueError("The review sample is empty.")
    industry = has_industry(rows)
    cases = [
        {"id": r["id"], "occupation": r["occupation"], "confidence": r["confidence"],
         "codes": json.loads(r["codes"]), "band": r["band"], "years": r["years"],
         **({"industry": r["industry"], "pairs": r["pair_count"]} if industry else {})}
        for r in rows
    ]
    data = json.dumps({"schema": 1, "sample_id": sample_id(rows), "cases": cases, "labels": labels},
                      ensure_ascii=False, allow_nan=False).encode("utf-8")
    label = {"package": "industry"} if industry else {}
    if access_code is None:
        packet = {"mode": "plain", **label, "payload": base64.b64encode(data).decode("ascii")}
    else:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if not access_code.strip():
            raise ValueError("The access code is empty.")
        iv = secrets.token_bytes(12)
        key = hashlib.sha256(access_code.strip().encode("utf-8")).digest()
        encrypted = AESGCM(key).encrypt(iv, data, AAD)
        packet = {"mode": "encrypted", **label, "iv": base64.b64encode(iv).decode("ascii"),
                  "payload": base64.b64encode(encrypted).decode("ascii")}
    html = (TEMPLATE.read_text(encoding="utf-8")
            .replace("/*__REVIEW_STYLES__*/", CSS.read_text(encoding="utf-8"))
            .replace("__SEALED_SAMPLE__", json.dumps(packet)))
    with output.open("x", encoding="utf-8") as stream:
        stream.write(html)
    return len(cases)


def valid_correction(code, valid_codes):
    """One or more distinct codebook codes, as written by the review file: "100" or "100,650"."""
    if not isinstance(code, str):
        return False
    codes = code.split(",")
    return len(set(codes)) == len(codes) and all(c in valid_codes for c in codes)


def export_decisions(workspace, returned, output):
    """Validate returned decisions and join sampling information without exporting text."""
    with connect(workspace) as db:
        cases = db.execute("SELECT * FROM cases ORDER BY id").fetchall()
        valid_codes = {row["code"] for row in db.execute("SELECT code FROM codebook")}
    payload = json.loads(returned.read_text(encoding="utf-8-sig"))
    if payload.get("schema") != 1 or payload.get("sample_id") != sample_id(cases):
        raise ValueError("The decisions file belongs to a different review sample.")
    reviewer = payload.get("reviewer")
    if not isinstance(reviewer, str) or not 1 <= len(reviewer.strip()) <= 80:
        raise ValueError("The decisions file needs a reviewer name.")
    by_id = {c["id"]: c for c in cases}
    reviews = {}
    for item in payload["decisions"]:
        case_id = item["case_id"]
        action, code, note, stamp = (item.get(k) for k in
                                     ("decision", "corrected_code", "note", "reviewed_at"))
        if (type(case_id) is not int or case_id not in by_id or case_id in reviews
                or action not in ACTIONS or not isinstance(note, str) or len(note) > 2000
                or not isinstance(stamp, str) or not stamp.endswith("Z")):
            raise ValueError("A returned decision is malformed or duplicated.")
        datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        if (action == "correct" and not valid_correction(code, valid_codes)) or (action != "correct" and code is not None):
            raise ValueError("A returned correction is invalid.")
        reviews[case_id] = (action, code, note, reviewer, stamp)
    # Industry text stays out of the export, like the occupation text; round1_case_id links rounds.
    industry = has_industry(cases)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "text_id", *(["round1_case_id"] if industry else []), "band", "confidence",
                         "predicted_codes", "census_years", "pair_count", "inclusion_probability", "decision",
                         "corrected_code", "note", "reviewer", "reviewed_utc"])
        for r in cases:
            writer.writerow([r["id"], r["text_id"], *([r["round1_case_id"]] if industry else []), r["band"],
                             r["confidence"], r["codes"], r["years"], r["pair_count"],
                             r["sample_n"] / r["population_n"], *reviews.get(r["id"], ("",) * 5)])
    print(f"Validated {len(reviews)} of {len(cases)} decisions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    build = subcommands.add_parser("build")
    access = build.add_mutually_exclusive_group(required=True)
    access.add_argument("--access-code-file", type=Path)
    access.add_argument("--no-password", action="store_true")
    returned = subcommands.add_parser("export")
    returned.add_argument("--returned", type=Path, required=True)
    for command in (build, returned):
        command.add_argument("--workspace", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "build":
        key_file = args.access_code_file
        if args.output.exists() or (key_file is not None and key_file.exists()):
            raise FileExistsError("Choose new paths for the offline review files.")
        code = secrets.token_urlsafe(32) if key_file is not None else None
        count = package(args.workspace, args.output, code)
        if key_file is not None:
            with key_file.open("x", encoding="utf-8") as stream:
                stream.write(code + "\n")
        print(f"Packaged {count} cases.")
    else:
        export_decisions(args.workspace, args.returned, args.output)


if __name__ == "__main__":
    main()
