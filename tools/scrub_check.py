#!/usr/bin/env python3
"""Fail if the release tree contains private identifiers.

Scans every file under the repository root (except .git/): text files line by
line, binary files as raw bytes, and PDFs through their extracted text
(pdftotext, or pypdf as a fallback). Also rejects file types that must never be
committed (raw game records, per-move caches, env/credential files).

Two kinds of rules:
  * plain patterns (institution / cluster names, personal paths, key formats);
  * hashed tokens, so that this script does not itself publish what it looks
    for (account and user names, the personal e-mail handle, a cloud profile,
    account handles that must stay out of the release). A token matches when
    sha256("matilda-scrub:" + token) is in the set, for single alphanumeric
    words and for adjacent word pairs joined with "_".

The one exception is the author's affiliation: the exact strings in
AUTHOR_AFFILIATION are permitted only inside the \author/\affiliations block
(before \begin{document}) of the paper wrapper sources, and only in the
title-page author lines (first AUTHOR_PDF_LINES lines of extracted text) of the
built PDFs. Any other institution / cluster match anywhere still fails.

Usage:  python3 tools/scrub_check.py [root]       (exit 0 = clean, 1 = findings)
Only the standard library is needed.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SALT = "matilda-scrub:"

PLAIN = [
    ("institution", re.compile(r"\bNYU\b|nyu\.edu|New York University", re.I)),
    ("cluster name", re.compile(r"\bTorch\b")),  # the cluster; PyTorch/`import torch` do not match
    ("cluster path", re.compile(r"/scratch/|/archive/")),
    ("personal path", re.compile(r"/Users/[A-Za-z]|/home/[a-z]")),
    ("personal e-mail", re.compile(r"@gmail\.com", re.I)),
    ("cloud key", re.compile(r"AKIA[0-9A-Z]{16}|aws_secret_access_key|-----BEGIN [A-Z ]*PRIVATE KEY")),
    ("api token", re.compile(r"\blip_[A-Za-z0-9]{12,}")),
]

# sha256(SALT + lowercase token) for single words ...
HASHED_WORDS = {
    "8c19ea661d47d769ad89871483b56a8a8d632c82a532874c1adfae321152bd66": "cluster user name",
    "d6a3c260f8cf369e9a8e5c6645d00060b137079808c99fe00cc2dd168d69ea46": "scheduler account name",
    "cad8e0a9768648a33267e65ae57bee95349f21f42e39bfab7bb524a10af5470a": "personal e-mail handle",
    "68e9567c3cae2e16a264f577bd34445118ba1e64a1f1f801def54d032a649e92": "withheld account handle",
}
# ... and for adjacent word pairs joined with "_"
HASHED_PAIRS = {
    "94df240e3e539163c6b7a36875e16a4dbc6fcf0ead208d83b50825b2e460394a": "scheduler partition name",
    "8d71bdc05ae12db02a95d65fe1e6fe3527e77d6df66e499dd88b54707c5509b7": "scheduler account prefix",
    "e2b0e5fa4ecd44fbc7dcb32542243c85180d052c9e15fcf29293b83d330dcb81": "cloud profile name",
    "80d05ec2fb21b52ec59617a047b0437da4054b255646528513fd6be6ea711489": "withheld account handle",
}

FORBIDDEN_NAMES = [
    (re.compile(r"\.(pgn|sgf|npz|parquet|zst|ndjson)$", re.I), "game records / per-move data"),
    (re.compile(r"(^|/)\.env($|\.)|credentials|(^|/)id_(rsa|ed25519)|\.pem$|\.key$", re.I), "credentials"),
    (re.compile(r"(^|/)\.claudenotes(/|$)|top3k_profiles|top3k_withhold|_profiles?\.json$", re.I), "private notes / profile dumps"),
    (re.compile(r"(^|/)logs?/|\.log$|nohup\.out$", re.I), "logs"),
]

# Author affiliation: allowed only in the author block (see module docstring).
AUTHOR_AFFILIATION = ("New York University", "j.carlson@nyu.edu")
AUTHOR_TEX = {"paper/aaai/camera_ready.tex", "paper/aaai/supplement.tex", "paper/arxiv/main.tex"}
AUTHOR_PDF = {"paper/aaai/camera_ready.pdf", "paper/aaai/supplement.pdf", "paper/arxiv/main.pdf"}
AUTHOR_PDF_LINES = 8

SELF = Path(__file__).resolve()
WORD = re.compile(r"[A-Za-z0-9]+")


def h(s: str) -> str:
    return hashlib.sha256((SALT + s.lower()).encode()).hexdigest()


def author_lines_tex(text: str) -> set[int]:
    """Line numbers of the \\author ... \\begin{document} block of a wrapper .tex."""
    lines, out, inside = text.splitlines(), set(), False
    for i, line in enumerate(lines, 1):
        if "\\begin{document}" in line:
            break
        if "\\author" in line:
            inside = True
        if inside:
            out.add(i)
    return out


def scan_text(text: str, allowed: set[int] = frozenset()):
    """Yield (line_no, category, shown) for each finding in text.

    On lines in `allowed`, the exact author-affiliation strings are removed
    before matching (nothing else is relaxed)."""
    for i, line in enumerate(text.splitlines(), 1):
        if i in allowed:
            for a in AUTHOR_AFFILIATION:
                line = line.replace(a, "")
        for cat, rx in PLAIN:
            m = rx.search(line)
            if m:
                yield i, cat, m.group(0)
        words = WORD.findall(line.replace("\\", ""))
        for w in words:
            cat = HASHED_WORDS.get(h(w))
            if cat:
                yield i, cat, "<hashed>"
        for a, b in zip(words, words[1:]):
            cat = HASHED_PAIRS.get(h(f"{a}_{b}"))
            if cat:
                yield i, cat, "<hashed>"


def pdf_text(p: Path) -> str | None:
    if shutil.which("pdftotext"):
        r = subprocess.run(["pdftotext", "-q", str(p), "-"], capture_output=True)
        if r.returncode == 0:
            return r.stdout.decode("utf-8", "replace")
    try:
        from pypdf import PdfReader  # type: ignore
        return "\n".join(pg.extract_text() or "" for pg in PdfReader(str(p)).pages)
    except Exception:
        return None


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent)
    findings, unscanned, n = [], [], 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for fn in filenames:
            p = Path(dirpath) / fn
            rel = p.relative_to(root).as_posix()
            if p.resolve() == SELF or p.is_symlink():
                continue
            n += 1
            for rx, cat in FORBIDDEN_NAMES:
                if rx.search(rel):
                    findings.append((rel, 0, f"forbidden file ({cat})", ""))
            raw = p.read_bytes()
            raw_text = raw.decode("latin-1")  # raw bytes: catches identifiers in any file type
            texts = [(raw_text, author_lines_tex(raw_text) if rel in AUTHOR_TEX else frozenset())]
            if p.suffix.lower() == ".pdf":
                t = pdf_text(p)
                if t is None:
                    unscanned.append(rel)
                else:
                    texts.append((t, set(range(1, AUTHOR_PDF_LINES + 1)) if rel in AUTHOR_PDF else frozenset()))
            for text, allowed in texts:
                for line, cat, shown in scan_text(text, allowed):
                    findings.append((rel, line, cat, shown))
    for rel, line, cat, shown in findings:
        loc = f"{rel}:{line}" if line else rel
        print(f"FAIL {loc}: {cat}" + (f" [{shown}]" if shown and shown != "<hashed>" else ""))
    for rel in unscanned:
        print(f"WARN {rel}: PDF text not scanned (install poppler's pdftotext or pypdf)")
    print(f"scrub_check: {n} files scanned, {len(findings)} finding(s)"
          + (f", {len(unscanned)} PDF(s) unscanned" if unscanned else ""))
    return 1 if findings or unscanned else 0


if __name__ == "__main__":
    sys.exit(main())
