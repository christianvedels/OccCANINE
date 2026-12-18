"""Prepare and serve the private Ward occupation review queue."""

import argparse
import base64
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
from html import escape
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import sqlite3
from urllib.parse import parse_qs


SEED = 20261118
BANDS = 5
PER_BAND = 200
COOKIE = "ward_review"
ACTIONS = {"accept": "Accept", "reject": "Reject", "correct": "Correct"}
CASE_PATH = re.compile(r"/case/([1-9][0-9]{0,5})")
CSS = Path(__file__).with_name("review_app.css")

SCHEMA = """
CREATE TABLE codebook (code TEXT PRIMARY KEY, label TEXT NOT NULL);
CREATE TABLE cases (
    id INTEGER PRIMARY KEY, text_id INTEGER UNIQUE NOT NULL, occupation TEXT NOT NULL,
    confidence REAL NOT NULL, codes TEXT NOT NULL, band INTEGER NOT NULL,
    population_n INTEGER NOT NULL, sample_n INTEGER NOT NULL,
    years TEXT NOT NULL, pair_count INTEGER NOT NULL
);
CREATE TABLE decisions (
    case_id INTEGER PRIMARY KEY REFERENCES cases(id),
    decision TEXT NOT NULL CHECK (decision IN ('accept','reject','correct')),
    corrected_code TEXT REFERENCES codebook(code), note TEXT NOT NULL, reviewer TEXT NOT NULL,
    reviewed_utc TEXT NOT NULL, revision INTEGER NOT NULL,
    CHECK ((decision = 'correct') = (corrected_code IS NOT NULL))
);
"""


@contextmanager
def connect(workspace):
    db = sqlite3.connect(workspace / "review.sqlite3", timeout=10)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            yield db
    finally:
        db.close()


def draw_sample(predictions, seed):
    rng = random.Random(seed)
    eligible = sorted(
        [r for r in predictions if r["sequence_confidence"] is not None
         and math.isfinite(r["sequence_confidence"])], key=lambda r: r["text_id"]
    )
    # Randomize tied scores before sorting by confidence rank.
    rng.shuffle(eligible)
    eligible.sort(key=lambda r: r["sequence_confidence"])
    selected, audit = [], []
    for index in range(BANDS):
        low, high = len(eligible) * index // BANDS, len(eligible) * (index + 1) // BANDS
        band = eligible[low:high]
        if len(band) < PER_BAND:
            raise ValueError("Each confidence band needs at least 200 texts.")
        selected.extend((index + 1, len(band), r) for r in rng.sample(band, PER_BAND))
        audit.append({
            "band": index + 1, "population": len(band), "sample": PER_BAND,
            "confidence_min": band[0]["sequence_confidence"],
            "confidence_max": band[-1]["sequence_confidence"],
        })
    rng.shuffle(selected)
    return selected, audit


def prepare(classification, codebook, workspace, seed):
    import pyarrow.parquet as pq

    status = json.loads((classification / "status.json").read_text())
    if status["state"] != "complete":
        raise ValueError("Classification must be complete before drawing the review sample.")
    predictions = pq.read_table(classification / "predictions.parquet",
                                columns=["text_id", "sequence_confidence", "predicted_codes"]).to_pylist()
    texts = {row["text_id"]: row["occstr"] for row in pq.read_table(
        classification / "unique_inputs.parquet", columns=["text_id", "occstr"]).to_pylist()}
    if len(predictions) != len(texts) or {r["text_id"] for r in predictions} != set(texts):
        raise ValueError("Prediction IDs do not match the distinct source texts.")
    pairs = pq.read_table(classification / "candidate_predictions.parquet",
                          columns=["text_id", "repair_year"]).to_pylist()
    counts = Counter(r["text_id"] for r in pairs)
    years = defaultdict(set)
    for row in pairs:
        years[row["text_id"]].add(int(row["repair_year"]))
    selected, bands = draw_sample(predictions, seed)
    with codebook.open(encoding="utf-8-sig", newline="") as stream:
        labels = {row["system_code"].strip().zfill(3): row["desc"].strip()
                  for row in csv.DictReader(stream) if row["system_code"].strip().isdigit()}
    if len(labels) < 200:
        raise ValueError("Expected a complete OCC1950 codebook.")

    workspace.mkdir(parents=True, exist_ok=False)
    with connect(workspace) as db:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO codebook VALUES (?,?)", sorted(labels.items()))
        db.executemany(
            "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(number, row["text_id"], texts[row["text_id"]], row["sequence_confidence"],
              json.dumps(row["predicted_codes"]), band, population, PER_BAND,
              ", ".join(map(str, sorted(years[row["text_id"]]))), counts[row["text_id"]])
             for number, (band, population, row) in enumerate(selected, start=1)],
        )
    (workspace / "access-code.txt").write_text(secrets.token_urlsafe(32) + "\n", encoding="utf-8")
    audit = {
        "classification": str(classification), "sampling_unit": "distinct model input",
        "review_design": "model-assisted, prediction and confidence displayed",
        "seed": seed, "population": len(predictions), "sample": len(selected),
        "excluded_missing_or_nonfinite_confidence": len(predictions) - sum(b["population"] for b in bands),
        "bands": bands,
    }
    (workspace / "sample_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


def save_decision(db, case_id, revision, action, code, note, reviewer):
    if action not in ACTIONS:
        raise ValueError("Choose Accept, Reject, or Correct.")
    if len(note) > 2000:
        raise ValueError("Keep the note under 2,000 characters.")
    code = code.strip()
    if action == "correct":
        if not re.fullmatch(r"[0-9]{1,3}", code):
            raise ValueError("Enter a valid OCC1950 code from the codebook.")
        code = code.zfill(3)
        if db.execute("SELECT 1 FROM codebook WHERE code=?", (code,)).fetchone() is None:
            raise ValueError("Enter a valid OCC1950 code from the codebook.")
    else:
        code = None
    db.execute("BEGIN IMMEDIATE")
    previous = db.execute("SELECT revision FROM decisions WHERE case_id=?", (case_id,)).fetchone()
    if revision != (previous["revision"] if previous else 0):
        raise ValueError("This case changed in another session. Review the saved decision and try again.")
    db.execute(
        """INSERT INTO decisions VALUES (?,?,?,?,?,?,?)
           ON CONFLICT(case_id) DO UPDATE SET decision=excluded.decision,
           corrected_code=excluded.corrected_code, note=excluded.note, reviewer=excluded.reviewer,
           reviewed_utc=excluded.reviewed_utc, revision=excluded.revision""",
        (case_id, action, code, note, reviewer, datetime.now(timezone.utc).isoformat(), revision + 1),
    )


def export(workspace, output):
    with connect(workspace) as db, output.open("x", encoding="utf-8", newline="") as stream:
        rows = db.execute("""
            SELECT c.id AS case_id, c.text_id, c.band, c.confidence, c.codes AS predicted_codes,
                   c.years AS census_years, c.pair_count, c.population_n, c.sample_n,
                   1.0*c.sample_n/c.population_n AS inclusion_probability,
                   d.decision, d.corrected_code, d.note, d.reviewer, d.reviewed_utc, d.revision
            FROM cases c LEFT JOIN decisions d ON c.id=d.case_id ORDER BY c.id
        """)
        writer = csv.writer(stream)
        writer.writerow([column[0] for column in rows.description])
        writer.writerows(rows)


def page(title, body, reviewer=None):
    account = (f'<form action="/logout" method="post"><span>{escape(reviewer)}</span>'
               '<button class="link">Sign out</button></form>') if reviewer else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Ward review</title><link rel="stylesheet" href="/style.css"></head>
<body><header><div class="bar"><a href="/" class="brand">Ward <span>Occupation review</span></a>
{account}</div></header><main>{body}</main></body></html>"""


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        # Census strings, access codes, and decisions never enter access logs.
        pass

    def write(self, status, content, content_type="text/html; charset=utf-8", cookie=None):
        data = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'self'; form-action 'self'; "
                         "base-uri 'none'; frame-ancestors 'none'")
        if cookie is not None:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(data)

    def redirect(self, target, cookie=None):
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", target)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        if cookie is not None:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()

    def sign(self, content):
        return hmac.new(self.server.key, content.encode("ascii"), hashlib.sha256).hexdigest()

    def reviewer(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
            value = cookie[COOKIE].value
            content, signature = value.split(".", 1)
            if len(content) > 800 or not hmac.compare_digest(self.sign(content), signature):
                return None
            info = json.loads(base64.urlsafe_b64decode(content))
            if info["expiry"] > datetime.now(timezone.utc).timestamp():
                return info["reviewer"]
        except (CookieError, KeyError, TypeError, ValueError):
            pass
        return None

    def login(self, error=""):
        message = f'<p class="alert" role="alert">{escape(error)}</p>' if error else ""
        body = f"""<section class="panel login"><h1>Sign in to review</h1>{message}
<form method="post" action="/login">
<label>Reviewer name<input name="reviewer" maxlength="80" required autocomplete="name"></label>
<label>Access code<input type="password" name="key" maxlength="100" required></label>
<button class="primary">Open review queue</button></form></section>"""
        self.write(400 if error else 200, page("Sign in", body))

    def do_GET(self):
        if not self.local_host():
            self.write(403, "Use a localhost address.")
            return
        if self.path == "/style.css":
            self.write(200, CSS.read_text(encoding="utf-8"), "text/css; charset=utf-8")
            return
        reviewer = self.reviewer()
        if reviewer is None:
            self.login()
            return
        if self.path == "/":
            with connect(self.server.workspace) as db:
                next_case = db.execute(
                    "SELECT min(id) FROM cases WHERE id NOT IN (SELECT case_id FROM decisions)"
                ).fetchone()[0]
                total = db.execute("SELECT count(*) FROM cases").fetchone()[0]
            if next_case is not None:
                self.redirect(f"/case/{next_case}")
            else:
                self.write(200, page("Review complete", f'<section class="panel"><h1>Review complete</h1>'
                                     f'<p>All {total:,} decisions are saved.</p>'
                                     '<a href="/case/1">Browse saved decisions</a></section>', reviewer))
            return
        match = CASE_PATH.fullmatch(self.path)
        if match:
            self.show_case(int(match[1]), reviewer)
        else:
            self.write(404, page("Page not found", '<p><a href="/">Return to queue</a></p>', reviewer))

    def local_host(self):
        return bool(re.fullmatch(r"(localhost|127\.0\.0\.1):[0-9]{1,5}", self.headers.get("Host", "")))

    def do_POST(self):
        if not self.local_host() or self.headers.get("Origin") != "http://" + self.headers.get("Host", ""):
            self.write(403, "Use the form in the localhost review app.")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 16_384:
                raise ValueError("Invalid form length.")
            form = parse_qs(self.rfile.read(length).decode("utf-8"), max_num_fields=12,
                            keep_blank_values=True)
        except ValueError:
            self.write(400, "Invalid form data.")
            return

        if self.path == "/login":
            name = form.get("reviewer", [""])[0].strip()
            key = form.get("key", [""])[0].strip().encode("utf-8")
            if not 1 <= len(name) <= 80 or not hmac.compare_digest(self.server.key, key):
                self.login("Check your reviewer name and access code.")
                return
            expiry = datetime.now(timezone.utc) + timedelta(days=14)
            content = base64.urlsafe_b64encode(json.dumps(
                {"reviewer": name, "expiry": expiry.timestamp()}).encode("utf-8")).decode("ascii")
            self.redirect("/", f"{COOKIE}={content}.{self.sign(content)}; Path=/; HttpOnly; SameSite=Strict")
            return
        if self.path == "/logout":
            self.redirect("/", f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict")
            return
        reviewer = self.reviewer()
        if reviewer is None:
            self.redirect("/")
            return
        match = CASE_PATH.fullmatch(self.path)
        if not match:
            self.write(404, "Case not found.")
            return
        case_id = int(match[1])
        try:
            with connect(self.server.workspace) as db:
                if db.execute("SELECT 1 FROM cases WHERE id=?", (case_id,)).fetchone() is None:
                    self.write(404, "Case not found.")
                    return
                save_decision(db, case_id, int(form.get("revision", ["0"])[0]), form.get("decision", [""])[0],
                              form.get("code", [""])[0], form.get("note", [""])[0], reviewer)
        except ValueError as exc:
            self.show_case(case_id, reviewer, str(exc), draft=form)
            return
        self.redirect("/")

    def show_case(self, case_id, reviewer, error="", draft=None):
        with connect(self.server.workspace) as db:
            row = db.execute("""
                SELECT c.*, d.decision, d.corrected_code, d.note, d.reviewer, d.revision
                FROM cases c LEFT JOIN decisions d ON c.id=d.case_id WHERE c.id=?
            """, (case_id,)).fetchone()
            complete = db.execute("SELECT count(*) FROM decisions").fetchone()[0]
            total = db.execute("SELECT count(*) FROM cases").fetchone()[0]
            labels = dict(db.execute("SELECT code,label FROM codebook ORDER BY code").fetchall())
        if row is None:
            self.write(404, page("Case not found", '<p><a href="/">Return to queue</a></p>', reviewer))
            return
        codes = json.loads(row["codes"])
        proposals = "".join(f'<li><span class="code">{escape(code)}</span> '
                            f'{escape(labels.get(code, "Unrecognized code"))}</li>' for code in codes)
        options = "".join(f'<option value="{code}">{escape(label)}</option>' for code, label in labels.items())
        decision = row["decision"] or ""
        corrected_code = row["corrected_code"] or ""
        note = row["note"] or ""
        if draft:
            decision = draft.get("decision", [decision])[0]
            corrected_code = draft.get("code", [corrected_code])[0]
            note = draft.get("note", [note])[0]
        actions = "".join(
            f'<label class="action"><input type="radio" name="decision" value="{value}" required '
            f'{"checked" if decision == value else ""}><span>{label}</span></label>'
            for value, label in ACTIONS.items()
        )
        message = f'<p class="alert" role="alert">{escape(error)}</p>' if error else ""
        saved = (f'<span class="pill">{ACTIONS[row["decision"]]} · {escape(row["reviewer"])}</span>' if row["decision"]
                 else '<span class="pill pending">Unreviewed</span>')
        industry = ""
        if "industry" in row.keys():
            industry = (f'<h2>Recorded industry</h2><div class="occupation">'
                        f'{escape(row["industry"] or "No industry recorded")}</div>')
        previous = f'<a href="/case/{case_id-1}">← Previous</a>' if case_id > 1 else ""
        following = f'<a href="/case/{case_id+1}">Next →</a>' if case_id < total else ""
        body = f"""
<div class="progress-line"><span><strong>{complete:,} of {total:,}</strong> reviewed</span>
<progress aria-label="Review progress" value="{complete}" max="{total}"></progress></div>
<div class="case-line"><h1>Case {case_id:04}</h1>{saved}</div>
<div class="case-grid"><section class="panel"><h2>Original occupation</h2>
<div class="occupation">{escape(row["occupation"])}</div>{industry}
<p class="meta">Census {escape(row["years"])} · {row["pair_count"]} linked pairs</p></section>
<section class="panel"><h2>OccCANINE prediction</h2>
<ul class="codes">{proposals or "<li>No code proposed</li>"}</ul>
<p class="meta">Model confidence <strong>{row["confidence"]:.3f}</strong> · Band {row["band"]} of {BANDS}</p></section></div>
<section class="panel"><h2>Your decision</h2>{message}
<form method="post" action="/case/{case_id}">
<input type="hidden" name="revision" value="{row["revision"] or 0}">
<fieldset aria-label="Decision">{actions}</fieldset>
<div class="form-grid"><label>Corrected OCC1950 code <span class="meta">For Correct only</span>
<input name="code" list="codebook" autocomplete="off" maxlength="80"
placeholder="Find a code or occupation" value="{escape(corrected_code)}">
<datalist id="codebook">{options}</datalist></label>
<label>Review note <span class="meta">Optional</span>
<textarea name="note" rows="2" maxlength="2000">{escape(note)}</textarea></label></div>
<button class="primary">Save and continue</button></form></section>
<nav aria-label="Cases">{previous}<a href="/">Next unreviewed</a>{following}</nav>"""
        self.write(400 if error else 200, page(f"Case {case_id:04}", body, reviewer))


def serve(workspace, port):
    key = (workspace / "access-code.txt").read_bytes().strip()
    with ThreadingHTTPServer(("127.0.0.1", port), ReviewHandler) as server:
        server.key = key
        server.workspace = workspace
        print(f"Review app listening on 127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "serve", "export"):
        sub = commands.add_parser(name)
        sub.add_argument("--workspace", type=Path, required=True)
        if name == "prepare":
            sub.add_argument("--classification", type=Path, required=True)
            sub.add_argument("--codebook", type=Path, required=True)
            sub.add_argument("--seed", type=int, default=SEED)
        elif name == "serve":
            sub.add_argument("--port", type=int, default=8765)
        else:
            sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "prepare":
        prepare(args.classification, args.codebook, args.workspace, args.seed)
    elif args.command == "serve":
        serve(args.workspace, args.port)
    else:
        export(args.workspace, args.output)


if __name__ == "__main__":
    main()
